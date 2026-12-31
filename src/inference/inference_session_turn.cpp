// InferenceSession::run_turn: un turno entero. Valida la petición, reaprovecha el
// prefijo, hace el prefill (con adjuntos, de marcador en marcador) y genera hasta
// una parada, con el presupuesto de pensamiento y el cierre del turno.

#include "inference_session_internal.hpp"
#include "think_close_text.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>

#include <cuda_fp16.h>

namespace helios {
namespace {

// Un fragmento solo se emite cuando es UTF-8 completo. El protocolo lo mete
// en una cadena JSON, y un multibyte partido la invalida — ya nos mordió una
// vez en la UI con "cr??ticas".
size_t utf8_complete_prefix(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    // Retrocede hasta el inicio del último carácter.
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) i--;
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t len = (lead < 0x80) ? 1
               : ((lead & 0xE0) == 0xC0) ? 2
               : ((lead & 0xF0) == 0xE0) ? 3
               : ((lead & 0xF8) == 0xF0) ? 4 : 1;
    return (i - 1 + len <= n) ? n : i - 1;
}

}  // namespace

bool InferenceSession::run_turn(const std::vector<ChatMessage>& messages,
                                const std::vector<ImageAttachment>& attachments,
                                const GenConfig& gen,
                                const TextCallback& on_text,
                                const ThinkingCallback& on_thinking,
                                const PrefillCallback& on_prefill,
                                const std::atomic<bool>& cancel_flag,
                                TurnStats* stats,
                                FinishReason* reason,
                                std::string* error_code,
                                std::string* error,
                                const PrefillProgressCallback& on_prefill_progress) {
    // Las sesiones comparten los buffers de trabajo del grafo: dos turnos a la
    // vez se pisarian los activaciones. Se serializan. Es una espera, no una
    // corrupcion — y cuando el scratch sea por sesion, esta linea se cae sola.
    using clock = std::chrono::steady_clock;
    const auto started = clock::now();
    *stats = TurnStats{};
    *reason = FinishReason::Eos;
    error_code->clear();
    error->clear();
    std::unique_lock<std::timed_mutex> en_serie(impl_->M.en_uso, std::defer_lock);
    for (;;) {
        if (cancel_flag.load(std::memory_order_relaxed)) {
            *reason = FinishReason::Cancelled;
            stats->cache_position_before = stats->cache_position = cache_position();
            stats->queue_ms = std::chrono::duration<double, std::milli>(clock::now() - started).count();
            return true;
        }
        if (en_serie.try_lock_for(std::chrono::milliseconds(5))) break;
    }
    stats->queue_ms = std::chrono::duration<double, std::milli>(clock::now() - started).count();
    auto& s = *impl_;
    const uint32_t antes = s.position();
    stats->cache_position_before = stats->cache_position = antes;
    if (cancel_flag.load(std::memory_order_relaxed)) {
        *reason = FinishReason::Cancelled;
        return true;
    }
    // Engine owns a single executable graph. Rebind it at every turn so no
    // session can replay another session's KV pointers or stale scratch shapes.
    s.invalidate_graphs();
    s.state->retry_graphs();
    struct GraphStatsGuard {
        Impl& session;
        TurnStats& stats;
        ~GraphStatsGuard() {
            stats.decode_graph_captures = session.state->graph_stats().captures;
            stats.decode_graph_replays = session.state->graph_stats().replays;
            stats.decode_graph_fallbacks = session.state->graph_stats().fallbacks;
            stats.draft_rounds = session.state->graph_stats().rounds;
            stats.draft_ahead = session.state->graph_stats().ahead;
            if (stats.draft_rounds) std::cerr << "[turno] borrador: " << stats.draft_rounds + stats.draft_ahead << " tokens en "
                                              << stats.draft_rounds << " pasos" << std::endl;
        }
    } graph_stats{s, *stats};
    stats->cache_position_before = antes;
    stats->cache_position = antes;
    stats->stopped_on_token = false;

    std::vector<int32_t> stops;
    for (const auto& token : gen.stop_tokens) {
        auto id = s.tokenizer->token_to_id(token);
        if (!id) {
            *error_code = "invalid_stop_token"; *error = "token de parada inexistente";
            return false;
        }
        stops.push_back(*id);
    }
    std::vector<int32_t> greedy_after;
    for (const auto& token : gen.greedy_after_tokens) {
        auto id = s.tokenizer->token_to_id(token);
        if (!id) {
            *error_code = "invalid_greedy_token"; *error = "token de greedy inexistente";
            return false;
        }
        greedy_after.push_back(*id);
    }
    if (gen.preformatted && messages.size() != 1) {
        *error_code = "invalid_preformatted";
        *error = "prompt preformateado requiere exactamente un mensaje";
        return false;
    }
    // Un turno lleva adjuntos de una sola clase: imagen o audio.
    const bool audio = !attachments.empty() && attachments.front().audio;
    for (const auto& a : attachments) {
        if (a.audio != audio) {
            *error_code = "mixed_attachments";
            *error = "un turno no puede mezclar imagen y audio";
            return false;
        }
    }
    const AttachmentKind kind = audio ? AttachmentKind::AudioPcmF32 : AttachmentKind::ImageRgb8;
    // Sin preformatear, el último mensaje de la persona lleva un marcador por adjunto.
    std::string marcadores;
    for (size_t i = 0; i < attachments.size(); ++i) {
        if (i) marcadores += "\n";
        marcadores += audio ? s.M.chat.audio : s.M.chat.image;
    }
    std::vector<int32_t> ids = gen.preformatted
        ? s.tokenizer->encode(messages[0].content, false, false)
        : s.encode(messages, attachments.empty() ? nullptr : marcadores.c_str(),
                   gen.max_thinking_tokens <= 0, error_code, error);
    if (ids.empty()) {
        if (error_code->empty()) {
            *error_code = "empty_turn";
            *error = "los mensajes no produjeron tokens";
        }
        return false;   // nada tocado: el KV sigue donde estaba
    }
    // Los mensajes con destinatario de Glimmer (message_channels.hpp). Se mira el prompt entero, antes de quitarle el
    // prefijo reaprovechado: puede acabar a mitad de una cabecera.
    MessageChannels channels(s.M.channels, ids);
    bool delivered = !channels.in_header() && !gen.thinking_open;   // ya hay un mensaje entregado: otro va aparte
    if (!attachments.empty() && !s.multimodal) {
        *error_code = "unsupported_attachment";
        *error = "este modelo no declara adaptador multimodal";
        return false;
    }
    if (gen.preformatted && !attachments.empty() && s.multimodal->marker_token(kind) < 0) {
        *error_code = "unsupported_attachment";
        *error = audio ? "el modelo no admite audio" : "el modelo no declara configuracion visual";
        return false;
    }
    // Reaprovechar lo ya procesado. Se compara en TOKENS y no en texto: partir la
    // cadena y tokenizar cada trozo aparte puede dar tokens distintos en la
    // costura, y ese error no se ve, se nota semanas después. Aquí se tokeniza el
    // prompt entero igual que siempre y solo se deja de alimentar el prefijo que
    // ya coincide, retrocediendo el KV a donde dejan de parecerse.
    if (cancel_flag.load(std::memory_order_relaxed)) {
        *reason = FinishReason::Cancelled;
        return true;
    }
    uint32_t reutilizados = 0;
    if (gen.preformatted && gen.reuse_prefix && s.prefix_usable()) reutilizados = s.reuse_prefix(ids, &stats->prompt_change);
    // Con prompt preformateado el marcador lo coloca quien renderiza la plantilla,
    // y aquí ya no hay mensajes que anotar. Se comprueba en vez de suponerlo: sin
    // marcador el prefill visual falla en silencio aunque los pixeles esten bien, y
    // un marcador sin adjunto entraría como un token cualquiera. Los marcadores del
    // prefijo que se reaprovecha no cuentan: sus adjuntos ya están en el KV.
    if (gen.preformatted && s.multimodal) {
        for (const AttachmentKind k : {AttachmentKind::ImageRgb8, AttachmentKind::AudioPcmF32}) {
            const int32_t marker = s.multimodal->marker_token(k);
            if (marker < 0) continue;
            const size_t marcadores = static_cast<size_t>(std::count(ids.begin(), ids.end(), marker));
            const size_t esperados = (!attachments.empty() && k == kind) ? attachments.size() : 0;
            if (marcadores != esperados) {
                *error_code = "image_marker_mismatch";
                *error = "el prompt preformateado trae " + std::to_string(marcadores) +
                         (k == AttachmentKind::AudioPcmF32 ? " marcadores de audio" : " marcadores de imagen") +
                         " que no están ya en el contexto y el turno " +
                         std::to_string(esperados) + " adjuntos";
                stats->cache_position = s.position();
                return false;
            }
        }
    }
    stats->prefill_reused = reutilizados;
    const uint32_t base = s.position();
    // El principio del turno es a donde se vuelve si se cancela o falla.
    s.snapshot(true);
    stats->cache_position_before = base;
    stats->cache_position = base;
    if (base + ids.size() + 8 >= s.max_seq_len) {
        *error_code = "context_full";
        *error = "el turno no cabe en el contexto restante";
        return false;
    }

    // Config MECÁNICA COMPLETA por turno: reconstruirla evita que un turno
    // greedy deje al siguiente creativo corriendo en greedy.
    s.turn_thinks = gen.max_thinking_tokens > 0 || gen.thinking_open;
    s.turn_topk = gen.top_k;
    s.turn_topp = gen.top_p <= 1.0f ? gen.top_p : 1.0f;
    s.turn_rep = gen.repetition_penalty;
    s.sample_config = s.build_sampling(gen.temperature);

    cudaStream_t stream = s.M.engine_config.stream;
    std::string visible, pending;
    uint32_t visible_tokens = 0, thinking = 0, generated = 0;
    // Con el formato propio, el prompt puede dejar abierto el pensamiento (con presupuesto,
    // `<think>` en el Qwen4 y `<think>\n` en un Qwen3.5 convertido con sus marcas): el
    // modelo ya no escribe la marca y el turno empieza pensando.
    const std::string& start = gen.max_thinking_tokens <= 0 ? s.M.chat.assistant_no_thinking
                                                            : s.M.chat.assistant_thinking;
    bool in_think = !gen.preformatted && !s.is_gemma4 && s.think_open && s.think_close &&
                    start.find(s.M.chat.think_open) != std::string::npos &&
                    start.find(s.M.chat.think_close) == std::string::npos;
    bool think_cut = false;
    // Pensamiento que venía abierto en el prompt: visible, pero con presupuesto.
    bool inline_think = gen.thinking_open && s.think_close.has_value();
    *reason = FinishReason::Eos;

    // Volcar la cola pendiente sin dejar UTF-8 a medias: lo incompleto se
    // sustituye por U+FFFD porque emitirlo crudo invalidaría la cadena JSON.
    auto flush_pending = [&]() {
        if (pending.empty()) return;
        size_t cut = utf8_complete_prefix(pending);
        std::string chunk = pending.substr(0, cut);
        if (cut < pending.size()) chunk += "\xEF\xBF\xBD";
        pending.clear();
        if (!chunk.empty()) {
            visible += chunk;
            if (stats->first_token_ms < 0) stats->first_token_ms =
                std::chrono::duration<double, std::milli>(clock::now() - started).count();
            if (on_text) on_text(chunk);
        }
    };

    try {
        auto t0 = clock::now();
        int32_t next = 0;
        bool prefill_cancelled = cancel_flag.load(std::memory_order_relaxed);
        // Donde el turno siguiente puede apartarse de este: inicios de turno y, si su
        // plantilla quita el pensamiento, la marca de pensamiento.
        if (base == 0) s.instructions_end = static_cast<uint32_t>(s.leading_system_end(ids));
        const std::vector<size_t> anchors = s.prefill_anchors(ids);
        if (!prefill_cancelled && !attachments.empty()) {
            // Los adaptadores admiten un adjunto por llamada, así que el prompt se
            // recorre de marcador en marcador: el texto que hay antes de cada uno y
            // después el adjunto. La sesión solo avanza su posición lógica cuando la
            // llamada tuvo éxito.
            //
            // Si lo que rodea al marcador es texto causal (Gemma 4 12B, Qwen 3.5),
            // solo el marcador pasa por el adaptador y todo el texto va por el prefill
            // normal. Si no, el adaptador se lleva también el texto cercano a su
            // marcador (y, con el último, el que queda detrás), pero no el lejano: su
            // scratch no da para una conversación entera reenviada.
            constexpr size_t kNear = 512;
            const int32_t marker = s.multimodal->marker_token(kind);
            const bool text_apart = s.multimodal->prefix_is_text();
            size_t from = 0;
            uint32_t fed = 0;
            // El control de antes del turno cuenta cada adjunto como un token, y un adjunto
            // ocupa cientos de puestos: lo que queda por alimentar se vuelve a medir antes de
            // cada trozo de texto, con la posición ya avanzada por los adjuntos.
            const auto no_room = [&](size_t tokens) {
                if (s.position() + tokens + 8 < s.max_seq_len) return false;
                *error_code = "context_full";
                *error = "el turno no cabe en el contexto restante";
                if (s.position() != base) s.rewind(base);
                stats->cache_position = s.position();
                return true;
            };
            for (size_t k = 0; k < attachments.size() && !prefill_cancelled; ++k) {
                const bool last = k + 1 == attachments.size();
                const auto at = marker < 0 ? ids.end()
                    : std::find(ids.begin() + static_cast<long>(from), ids.end(), marker);
                if (at == ids.end()) {
                    *error_code = "image_marker_mismatch";
                    *error = "el turno trae " + std::to_string(attachments.size()) +
                             " adjuntos y solo " + std::to_string(k) + " marcadores para ellos";
                    if (s.position() != base) s.rewind(base);
                    stats->cache_position = s.position();
                    return false;
                }
                const size_t pos = static_cast<size_t>(at - ids.begin());
                const size_t head_end = text_apart ? pos : (pos - from > kNear ? pos - kNear : from);
                const size_t marked_end = (!text_apart && last) ? ids.size() : pos + 1;
                const std::vector<int32_t> head(ids.begin() + static_cast<long>(from),
                                                ids.begin() + static_cast<long>(head_end));
                const std::vector<int32_t> marked(ids.begin() + static_cast<long>(head_end),
                                                  ids.begin() + static_cast<long>(marked_end));
                if (no_room(ids.size() - from)) return false;
                uint32_t head_tokens = 0;
                if (!head.empty() &&
                    !s.forward_batch(head, stream, cancel_flag, head_tokens, on_prefill_progress,
                                     Impl::anchors_in(anchors, from, head_end))) {
                    prefill_cancelled = true;
                    break;
                }
                fed += head_tokens;
                const auto& a = attachments[k];
                MultimodalTurnInput turn;
                turn.formatted_token_ids = marked;
                turn.attachments.push_back({kind, a.data, a.byte_size,
                                            a.audio ? "audio/pcm-f32" : "image/rgb8",
                                            a.width, a.height, a.row_stride_bytes,
                                            a.sample_rate, a.channels});
                std::string verr;
                if (!validate_multimodal_turn(turn, s.multimodal->limits(), &verr)) {
                    *error_code = "invalid_attachment";
                    *error = verr;
                    if (s.position() != base) s.rewind(base);
                    stats->cache_position = s.position();
                    return false;
                }
                MultimodalPrefillResult pr;
                // El prefill visual reescribe las vistas de scratch igual que
                // forward_batch: el próximo decode tiene que reconstruir las suyas.
                s.invalidate_graphs();
                turn.position_delta = s.rope_delta;
                if (cancel_flag.load(std::memory_order_relaxed)) {
                    prefill_cancelled = true;
                    break;
                }
                if (!s.multimodal->prefill(turn, {s.kv_prefix, s.position(),
                                                  s.max_seq_len},
                                           pr, &verr)) {
                    *error_code = "attachment_prefill_failed";
                    *error = verr;
                    s.clear(); // partial visual writes may have overwritten the ring
                    stats->cache_position = s.position();
                    return false;
                }
                s.advance(pr.sequence_tokens);
                if (pr.position_delta_change) {
                    // A partir de aquí el texto ya no está en la posición de su puesto.
                    s.rope_steps.emplace_back(s.position(), s.rope_delta);
                    s.rope_delta += pr.position_delta_change;
                }
                // Los puestos del adjunto no son tokens del tokenizador: se anotan
                // como su marcador y relleno. El adjunto ocupa lo que sobra tras
                // descontar el texto que el adaptador se llevó con él, y está donde
                // estaba su marcador.
                {
                    const auto mark = std::find(marked.begin(), marked.end(), marker);
                    const size_t texto = marked.size() - 1;
                    if (mark == marked.end() || pr.sequence_tokens <= texto ||
                        std::count(marked.begin(), marked.end(), marker) != 1) {
                        s.untrack();
                    } else if (s.kv_tracked) {
                        s.kv_tokens.insert(s.kv_tokens.end(), marked.begin(), mark);
                        s.track_attachment(marker, pr.sequence_tokens - static_cast<uint32_t>(texto));
                        s.kv_tokens.insert(s.kv_tokens.end(), mark + 1, marked.end());
                    }
                }
                fed += pr.sequence_tokens;
                from = marked_end;
            }
            if (!prefill_cancelled) {
                const std::vector<int32_t> after(ids.begin() + static_cast<long>(from), ids.end());
                if (no_room(after.size())) return false;
                uint32_t after_tokens = 0;
                if (!after.empty()) {
                    // El texto tras el último adjunto: ahí está el final del prompt.
                    auto result = s.forward_batch(after, stream, cancel_flag,
                                                  after_tokens, on_prefill_progress,
                                                  Impl::anchors_in(anchors, from, ids.size()));
                    prefill_cancelled = !result.has_value();
                    if (result) next = *result;
                } else {
                    auto* logits = s.state->logits();
                    next = s.sampler.sample(static_cast<const half*>(logits->ptr),
                                            s.model_config.vocab_size(),
                                            s.sample_config, stream);
                }
                stats->prefill_tokens = fed + after_tokens;
            }
        } else if (!prefill_cancelled) {
            auto result = s.forward_batch(ids, stream, cancel_flag,
                                         stats->prefill_tokens, on_prefill_progress, anchors);
            prefill_cancelled = !result.has_value();
            if (result) next = *result;
            // El final del prompt: a donde vuelve el turno siguiente si la respuesta que
            // viene ahora no se reenvía igual (pensamiento recortado, otra generación).
            if (result) s.snapshot(true);
        }
        auto t1 = clock::now();
        stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (on_prefill) on_prefill(stats->prefill_tokens, stats->prefill_ms);
        if (prefill_cancelled || cancel_flag.load(std::memory_order_relaxed)) {
            *reason = FinishReason::Cancelled;
            // No cerrar una entrada incompleta. El anillo decide si puede
            // recuperar base; si no, rewind vacía el KV para el reintento.
            s.rewind(base);
            stats->cache_position = s.position();
            return true;
        }

        const int hard_cap = gen.max_visible_tokens + gen.max_thinking_tokens + 64;
        // Cierra el razonamiento por presupuesto: la marca de cierre y, en los modelos que la
        // tienen, la cabecera de la respuesta (Inkling 2: sin ella vuelve a abrir el razonamiento).
        // En esos, si el token que tocaba era la propia apertura, entra antes: razonamiento vacío.
        // Antes del cierre, una frase que le dice al modelo que se acabó el tiempo de
        // pensar: con el cierre a secas, MiniCPM5 seguía razonando fuera del
        // razonamiento, a media frase y en inglés, y eso salía como respuesta
        // (2026-12-12). Es lo que recomienda Qwen para el presupuesto de razonamiento.
        static const std::string kWrapUp =
            "\n\nI have reached my thinking limit, so I will act now with what I have.\n";
        const std::vector<int32_t> wrap_up = s.tokenizer->encode(kWrapUp, false, false);
        const auto cut_thinking = [&](int32_t sampled) {
            const std::vector<int32_t>& tail = s.M.think_cut_tail;
            const bool opening = s.M.channels.active() ? sampled == s.M.channels.message : s.think_open && sampled == *s.think_open;
            if (!tail.empty() && opening) (void)s.forward_one(sampled, stream);
            for (int32_t t : wrap_up) (void)s.forward_one(t, stream);
            int32_t out = s.forward_one(*s.think_close, stream);
            for (int32_t t : tail) out = s.forward_one(t, stream);
            if (s.M.channels.active()) {
                // La primera vez elige a quién le habla; si vuelve a razonar, la siguiente va a la persona.
                if (think_cut) for (int32_t t : s.tokenizer->encode(s.M.chat.assistant_no_thinking, false, false)) out = s.forward_one(t, stream);
                channels = MessageChannels(s.M.channels, think_cut ? std::vector<int32_t>{} : tail);
            }
            return out;
        };
        // El cierre escrito con trozos corrientes en vez de con su token cuenta igual (think_close_text.hpp).
        ThinkCloseText close_text(s.think_close ? s.tokenizer->decode({*s.think_close}) : std::string());
        const auto closed_by_text = [&](int32_t token) {
            if (!close_text.feed(s.tokenizer->decode({token}))) return false;
            std::cerr << "[turno] razonamiento cerrado por el texto de la marca, sin su token" << std::endl;
            return true;
        };
        // Para el registro: los últimos tokens antes de cortar el razonamiento por presupuesto. Si el
        // modelo ya estaba contestando, se ve aquí con qué había cerrado (o que no cerró).
        int32_t recent[12] = {};
        const auto log_cut = [&](const char* branch) {
            std::string ids, text;
            const uint32_t count = std::min<uint32_t>(generated, 12);
            for (uint32_t i = generated - count; i < generated; ++i) {
                ids += (ids.empty() ? "" : " ") + std::to_string(recent[i % 12]);
                text += s.tokenizer->decode({recent[i % 12]});
            }
            for (char& c : text) if (c == '\n' || c == '\r') c = ' ';
            std::cerr << "[turno] razonamiento cortado por presupuesto (" << branch << "): " << thinking
                      << " tokens, tope " << gen.max_thinking_tokens << "; antes: [" << ids << "] «" << text << "»"
                      << std::endl;
        };
        bool natural_stop = false;
        while (generated < static_cast<uint32_t>(hard_cap)) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                *reason = FinishReason::Cancelled;
                break;
            }
            if (next == s.eos_id || next == s.turn_end) {
                natural_stop = true;
                *reason = FinishReason::Eos;
                break;
            }
            if (std::find(stops.begin(), stops.end(), next) != stops.end()) {
                stats->stopped_on_token = true;
                *reason = FinishReason::Stop;
                break;
            }
            // Mientras piensa hay que guardar sitio para cortarle el pensamiento: la frase de
            // cierre, la marca y la cola entran de golpe en el KV cuando se agota el presupuesto.
            const bool may_cut = s.think_close && (in_think || inline_think || s.M.channels.active() ||
                                                   (s.think_open && next == *s.think_open));
            const size_t cut_room = may_cut ? wrap_up.size() + s.M.think_cut_tail.size() + 2 : 0;
            if (s.position() + 4 + cut_room >= s.max_seq_len) {
                *reason = FinishReason::ContextFull;
                break;
            }
            // Desde aquí el turno es una llamada: lo que sigue (nombre y argumentos)
            // se elige sin azar. La config se reconstruye entera en el turno siguiente.
            if (!greedy_after.empty() && s.sample_config.temperature >= 0.01f &&
                std::find(greedy_after.begin(), greedy_after.end(), next) != greedy_after.end()) {
                s.sample_config = s.build_sampling(0.0f);
            }

            using Part = MessageChannels::Kind;
            const Part part = s.M.channels.active() ? channels.feed(next, s.tokenizer->decode({next})) : Part::Body;
            const bool closes_inline = inline_think && s.think_close && next == *s.think_close;
            if (inline_think) {
                if (next == *s.think_close || closed_by_text(next)) {
                    inline_think = false;
                } else if (static_cast<int>(++thinking) > gen.max_thinking_tokens) {
                    // Presupuesto agotado: el token muestreado se descarta y en su lugar
                    // entra «</think>», en el KV y en el texto. Si el adaptador pidió
                    // greedy a partir del cierre, vale igual cuando lo cierra el motor.
                    log_cut("abierto en el prompt, a la vista");
                    pending += kWrapUp + s.tokenizer->decode({*s.think_close});
                    if (std::find(greedy_after.begin(), greedy_after.end(), *s.think_close) != greedy_after.end())
                        s.sample_config = s.build_sampling(0.0f);
                    next = cut_thinking(next);
                    inline_think = false;
                    think_cut = true;
                    generated++;
                    continue;
                }
            }

            recent[generated % 12] = next;
            if (s.think_open && next == *s.think_open) {
                // Gemma 4 abre el razonamiento ella misma y sus marcas van en el texto, que es donde
                // el cliente lo separa: sigue a la vista, pero ya con presupuesto. Sin presupuesto
                // (razonamiento apagado) no se toca: el canal vacío que escribe no es razonar.
                if (!s.is_gemma4) in_think = true;
                else if (s.think_close && gen.max_thinking_tokens > 0) inline_think = true;
                close_text.reset();
            }
            if (part == Part::ToSelf) {
                // Con la plantilla del cliente el razonamiento va en el texto entre sus marcas, como en Gemma 4: su
                // plantilla lo conserva en los turnos siguientes y el cliente tiene que poder devolverlo.
                if (gen.preformatted) pending += s.M.chat.think_open;
                (gen.preformatted ? inline_think : in_think) = true;
                close_text.reset();
            } else if (part == Part::ToOthers) {
                if (delivered) pending += "\n\n";
                delivered = true;
            }

            if (in_think) {
                thinking++;
                if ((thinking % 16) == 0 && on_thinking) on_thinking(thinking);
                if (s.think_close && (next == *s.think_close || closed_by_text(next))) in_think = false;
                if (static_cast<int>(thinking) >= gen.max_thinking_tokens &&
                    s.think_close && in_think) {
                    log_cut("oculto");
                    next = cut_thinking(next);
                    in_think = false;
                    think_cut = true;
                    generated++;
                    continue;
                }
            } else if (s.M.silent(next) || (part != Part::Body && !closes_inline)) {
                // Una marca de control (Inkling 2) o una cabecera (Glimmer): entra al KV, pero no es texto.
            } else {
                pending += s.tokenizer->decode({next});
                size_t cut = utf8_complete_prefix(pending);
                if (cut > 0) {
                    std::string chunk = pending.substr(0, cut);
                    pending.erase(0, cut);
                    visible += chunk;
                    if (stats->first_token_ms < 0) stats->first_token_ms =
                        std::chrono::duration<double, std::milli>(clock::now() - started).count();
                    if (on_text) on_text(chunk);
                }
                visible_tokens++;
            }

            // El penalty ve el token ACTUAL antes de muestrear el siguiente:
            // registrarlo después desplaza la ventana una posición y el
            // sampler no ve lo que acaba de emitir. Sin esto, repetition y
            // frequency penalty están desconectados y no hay paridad posible.
            if (!in_think && s.penalizable(next)) s.sampler.add_context(next);
            generated++;

            const bool tope_visible =
                static_cast<int>(visible_tokens) >= gen.max_visible_tokens;
            // Aunque se corte por presupuesto, el token DEBE entrar al KV:
            // si no, el usuario lo ve y la siguiente generación no.
            // Quien siga esta respuesta reenvía el prompt con todo lo dicho, y el motor
            // vuelve un token atrás para tener de qué muestrear: con capas lineales eso
            // solo cuesta un token si hay copia del estado justo antes del último.
            if (tope_visible || generated >= static_cast<uint32_t>(hard_cap)) s.snapshot(true);
            next = s.forward_one(next, stream);
            if (tope_visible) { *reason = FinishReason::MaxTokens; break; }
        }
        if (generated >= static_cast<uint32_t>(hard_cap)) {
            *reason = FinishReason::MaxTokens;
        }
        flush_pending();
        if (*reason == FinishReason::Cancelled && generated == 0) {
            s.rewind(base);
            stats->cache_position = s.position();
            return true;
        }

        // CERRAR EL TURNO, igual que el oráculo: el terminal muestreado aún no
        // está en KV. Sin esto la continuidad se rompe en el turno 2 aunque el
        // primero parezca perfecto. También cuando el modelo termina por sí mismo:
        // la plantilla escribe la respuesta anterior acabada en «<|im_end|>\n» (o
        // «<turn|>\n»), y sin ese cierre el turno siguiente del formato propio
        // empezaba con dos tokens menos que la plantilla (Qwen4 contra
        // encoding_qwen4.py, 2026-12-05). Quien reenvía su prompt (close_turn=false)
        // pone él el cierre.
        const bool forzado = (*reason != FinishReason::Eos) || think_cut;
        if (gen.close_turn && (natural_stop || forzado)) {
            if (s.position() + 2 < s.max_seq_len) {
                (void)s.forward_one(s.turn_end, stream);
                for (int32_t t : s.tokenizer->encode(s.M.chat.turn_separator, false, false)) {
                    if (s.position() + 2 >= s.max_seq_len) break;
                    (void)s.forward_one(t, stream);
                }
            }
        }
        auto t2 = clock::now();
        stats->decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    } catch (const std::exception& e) {
        flush_pending();
        *error_code = "engine_failure";
        *error = e.what();
        stats->generated_tokens = generated;
        stats->thinking_tokens = thinking;
        // Sin texto visible, volver al inicio si sigue residente; si se perdió
        // la ventana, vaciar el KV. Con texto visible, conservar lo procesado.
        // Al suelo REAL de este prefill, que con reaprovechamiento ya no es
        // `antes`: retroceder más arriba dejaría en el KV tokens que se quitaron.
        if (!attachments.empty()) s.clear();
        else if (visible.empty()) s.rewind(base);
        stats->cache_position = s.position();
        return false;
    }

    stats->generated_tokens = generated;
    stats->thinking_tokens = thinking;
    stats->cache_position = s.position();
    return true;
}

}  // namespace helios
