#include "turno.hpp"

#include <deque>
#include <mutex>
#include <vector>

#include "registro.hpp"
#include "salida.hpp"

namespace helios::runtime {

void atender_turno(const Peticion& p, const std::string& sid, InferenceSession& session,
                   Sesiones& sesiones, float temp, uint32_t antes,
                   std::chrono::steady_clock::time_point sacada) {
    const uint32_t session_capacity = session.info().max_seq_len;
    std::vector<ChatMessage> messages;
    if (const auto* arr = p.doc.get("messages"); arr && arr->is_array()) {
        for (const auto& m : *arr->array) {
            ChatMessage cm;
            if (const auto* r = m.get("role")) cm.role = r->str();
            if (const auto* c = m.get("content")) cm.content = c->str();
            if (!cm.role.empty()) messages.push_back(cm);
        }
    }
    if (messages.empty()) {
        emit_error(p.id, "empty_turn", "el turno no trae mensajes",
                   antes, antes, session_capacity);
        return;
    }

    // Por ÁMBITO: una "temperature" escrita dentro del texto del usuario
    // no puede cambiar el muestreo.
    std::vector<InferenceSession::ImageAttachment> adjuntos;
    std::vector<std::string> ids_usados;
    // Los RGBA8 pasan a RGB8 sobre blanco: los adaptadores de visión leen tres bytes por píxel.
    std::deque<std::vector<uint8_t>> aplanados;
    bool adjunto_malo = false;
    if (const auto* arr = p.doc.get("attachment_ids");
        arr && arr->is_array()) {
        std::lock_guard<std::mutex> l(g_cola_mtx);
        for (const auto& v : *arr->array) {
            auto it = g_adjuntos.find(v.str());
            if (it == g_adjuntos.end()) { adjunto_malo = true; break; }
            if (it->second.alfa) {
                const std::vector<uint8_t>& rgb = aplanados.emplace_back(rgb_sobre_blanco(it->second));
                adjuntos.push_back({rgb.data(), rgb.size(), it->second.width, it->second.height,
                                    size_t(it->second.width) * 3, false, 0, 0});
                ids_usados.push_back(v.str());
                continue;
            }
            adjuntos.push_back({it->second.pixels.data(),
                                it->second.pixels.size(),
                                it->second.width, it->second.height,
                                it->second.stride, it->second.audio,
                                it->second.sample_rate, it->second.channels});
            ids_usados.push_back(v.str());
        }
    }
    if (adjunto_malo) {
        emit_error(p.id, "unknown_attachment",
                   "adjunto inexistente o ya consumido",
                   antes, antes, session_capacity);
        return;
    }

    InferenceSession::GenConfig gen;
    gen.temperature = temp;
    bool progress_requested = false;
    if (const auto* g = p.doc.get("generation")) {
        if (const auto* v = g->get("temperature"))
            gen.temperature = (float)v->num(gen.temperature);
        if (const auto* v = g->get("top_k"))
            gen.top_k = (int)v->num(gen.top_k);
        if (const auto* v = g->get("top_p"))
            gen.top_p = (float)v->num(gen.top_p);
        if (const auto* v = g->get("repetition_penalty"))
            gen.repetition_penalty = (float)v->num(gen.repetition_penalty);
        if (const auto* v = g->get("max_visible_tokens"))
            gen.max_visible_tokens = (int)v->num(gen.max_visible_tokens);
        if (const auto* v = g->get("max_thinking_tokens"))
            gen.max_thinking_tokens = (int)v->num(gen.max_thinking_tokens);
        if (const auto* v = g->get("prefill_progress"))
            progress_requested = v->boo(false);
        if (const auto* v = g->get("preformatted"))
            gen.preformatted = v->boo(false);
        if (const auto* v = g->get("reuse_prefix"))
            gen.reuse_prefix = v->boo(false);
        if (const auto* v = g->get("close_turn"))
            gen.close_turn = v->boo(true);
        if (const auto* v = g->get("thinking_open"))
            gen.thinking_open = v->boo(false);
        if (const auto* arr = g->get("stop_tokens"); arr && arr->is_array())
            for (const auto& v : *arr->array) gen.stop_tokens.push_back(v.str());
        if (const auto* arr = g->get("greedy_after_tokens"); arr && arr->is_array())
            for (const auto& v : *arr->array) gen.greedy_after_tokens.push_back(v.str());
    }

    {
        std::lock_guard<std::mutex> l(g_cola_mtx);
        g_cancelar.store(g_apagar_ya.load());   // apagando: el turno nace cancelado
        g_turno_activo = p.id;
        g_sesion_generando = sid;
    }
    if (progress_requested) emit("{\"type\":\"turn_started\",\"request_id\":\"" +
                                 json_escape(p.id) + "\"}");

    std::string acumulado;
    InferenceSession::TurnStats st;
    InferenceSession::FinishReason reason;
    std::string code;

    auto on_text = [&](const std::string& chunk) {
        acumulado += chunk;
        emit("{\"type\":\"text_delta\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"text\":\"" + json_escape(chunk) + "\"}");
    };
    auto on_think = [&](uint32_t n) {
        emit("{\"type\":\"thinking\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"tokens\":" + std::to_string(n) + "}");
    };

    auto on_prefill = [&](uint32_t tokens, double ms) {
        emit("{\"type\":\"prefill\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"tokens\":" + std::to_string(tokens) +
             ",\"ms\":" + std::to_string(ms) + "}");
    };

    std::string msg;
    InferenceSession::PrefillProgressCallback on_progress;
    if (progress_requested) on_progress = [&](uint32_t done, uint32_t total, double ms) {
        emit("{\"type\":\"prefill_progress\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"processed_tokens\":" + std::to_string(done) +
             ",\"total_tokens\":" + std::to_string(total) +
             ",\"ms\":" + std::to_string(ms) + "}");
    };
    const uint64_t expertos_antes = session.expert_ram_reads();
    double anillos_ms = 0.0;
    const bool ok = sesiones.turno_con_anillos(session, [&] {
        return session.run_turn(messages, adjuntos, gen, on_text,
                                on_think, on_prefill, g_cancelar,
                                &st, &reason, &code, &msg, on_progress);
    }, &anillos_ms, &code, &msg);
    apuntar_peticion(sid, p.id, ok ? InferenceSession::finish_reason_name(reason) : "error",
                     std::chrono::duration<double, std::milli>(sacada - p.llegada).count(),
                     anillos_ms, ms_desde(sacada), st,
                     session.expert_ram_reads() - expertos_antes);
    if (ok && !(reason == InferenceSession::FinishReason::Cancelled &&
                st.generated_tokens == 0)) {
        // Fallo/cancelación sin generación permiten reintentar el adjunto
        // sin volver a subir los píxeles.
        std::lock_guard<std::mutex> l(g_cola_mtx);
        for (const auto& id : ids_usados) g_adjuntos.erase(id);
    }
    // Las cancelaciones se confirman AQUÍ, con el estado real y ya sin
    // carrera: el turno ha terminado y sabemos si de verdad se canceló.
    std::deque<CancelPend> pendientes;
    std::string pausar;
    {
        std::lock_guard<std::mutex> l(g_cola_mtx);
        pendientes.swap(g_cancel_pend);
        g_turno_activo.clear();
        g_sesion_generando.clear();
        pausar.swap(g_pausa_pendiente);
    }
    for (const auto& c : pendientes) {
        const bool aplico = (c.objetivo == p.id) &&
                            reason == InferenceSession::FinishReason::Cancelled;
        emit_result(c.id, aplico, st.cache_position_before,
                    st.cache_position, session_capacity);
    }

    if (!ok) {
        // Si ya emitió, el error debe traer texto, uso y tiempos: el
        // cliente ya pintó ese texto y su propia prueba lo exige.
        const std::string extra = acumulado.empty() ? "" :
            ",\"visible_text\":\"" + json_escape(acumulado) +
            "\",\"usage\":{\"prefill_tokens\":" + std::to_string(st.prefill_tokens) +
            ",\"generated_tokens\":" + std::to_string(st.generated_tokens) +
            ",\"thinking_tokens\":" + std::to_string(st.thinking_tokens) +
            "},\"timings\":{\"prefill_ms\":" + std::to_string(st.prefill_ms) +
            ",\"decode_ms\":" + std::to_string(st.decode_ms) +
            ",\"tokens_per_second\":0.0}";
        emit("{\"type\":\"error\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"code\":\"" + json_escape(code) +
             "\",\"message\":\"" + json_escape(msg) + "\"," +
             state_json(st.cache_position_before, st.cache_position,
                        session_capacity) + extra + "}");
        anunciar_pausa(pausar);
        return;
    }

    emit("{\"type\":\"completed\",\"request_id\":\"" + json_escape(p.id) +
         "\",\"visible_text\":\"" + json_escape(acumulado) +
         "\",\"finish_reason\":\"" +
         InferenceSession::finish_reason_name(reason) +
         "\",\"usage\":{\"prefill_tokens\":" + std::to_string(st.prefill_tokens) +
         ",\"prefill_reused\":" + std::to_string(st.prefill_reused) +
         ",\"generated_tokens\":" + std::to_string(st.generated_tokens) +
         ",\"thinking_tokens\":" + std::to_string(st.thinking_tokens) +
         "},\"timings\":{\"prefill_ms\":" + std::to_string(st.prefill_ms) +
         ",\"queue_ms\":" + std::to_string(st.queue_ms) +
         ",\"first_token_ms\":" + std::to_string(st.first_token_ms) +
         ",\"decode_ms\":" + std::to_string(st.decode_ms) +
         ",\"tokens_per_second\":" +
         std::to_string(st.decode_ms > 0
             ? st.generated_tokens * 1000.0 / st.decode_ms : 0.0) +
         "}" + (st.draft_rounds ? ",\"draft\":{\"steps\":" + std::to_string(st.draft_rounds) +
                                      ",\"ahead\":" + std::to_string(st.draft_ahead) + "}" : std::string()) +
         "," + state_json(st.cache_position_before, st.cache_position,
                           session_capacity) + "," + vram_json() + "}");

    // AHORA sí está pausada: run_turn ha vuelto y su terminal ya salió.
    // El orden que ve quien lee la traza es el orden de lo que pasó:
    //   ... text_delta A · completed A: cancelled · session_paused A ...
    anunciar_pausa(pausar);
}

}  // namespace helios::runtime
