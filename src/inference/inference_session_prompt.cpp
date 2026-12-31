// Lo que la sesión hace con el prompt antes de procesarlo: codificar los mensajes,
// decidir dónde dejar anclas del estado lineal y reaprovechar el prefijo que ya está
// en el KV.

#include "inference_session_internal.hpp"

#include <algorithm>
#include <string_view>

namespace helios {

std::vector<int32_t> InferenceSession::Impl::encode(
        const std::vector<ChatMessage>& messages,
        const char* marcador, bool no_thinking,
        std::string* error_code, std::string* error) {
    // El adaptador busca su marcador dentro del turno ya formateado para
    // expandirlo a los soft tokens de la imagen. Sin él, el prefill visual
    // falla aunque los píxeles estén perfectos.
    const auto count_images = [&] {
        size_t images = 0;
        for (std::string_view rest(marcador && !M.chat.image.empty() ? marcador : ""); rest.find(M.chat.image) != std::string_view::npos; ++images)
            rest.remove_prefix(rest.find(M.chat.image) + M.chat.image.size());
        return images;
    };
    if (M.inkling) {
        // Inkling 2 lleva cada imagen en su propio mensaje: aquí solo cuenta cuántas hay.
        const size_t images = count_images();
        const std::string& effort = no_thinking ? M.chat.system_no_thinking : M.chat.system_thinking;
        auto ids = encode_inkling2_chat(*tokenizer, messages, position() == 0, effort, error, images, M.chat.image);
        if (ids.empty() && error_code->empty()) *error_code = images ? "invalid_attachment" : "unsupported_role";
        return ids;
    }
    if (M.glimmer) {
        std::string images;   // seguidas y sin separar, como en su plantilla
        for (size_t left = count_images(); left; --left) images += M.chat.image;
        auto ids = encode_glimmer_chat(*tokenizer, messages, position() == 0, no_thinking, images, error);
        if (ids.empty()) *error_code = images.empty() ? "unsupported_role" : "invalid_attachment";
        return ids;
    }
    std::vector<ChatMessage> msgs = messages;
    if (marcador) {
        for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
            if (it->role == "user") { it->content = marcador + ("\n" + it->content); break; }
        }
    }
    const std::vector<ChatMessage>& messages_ref = msgs;
    if (is_gemma4) {
        // Gemma 4 no admite un `system` nuevo entre turnos: su plantilla lo
        // fusiona con el primer user. En vez de inventarnos un encaje, se
        // rechaza y que E2 decida cómo entregar lo efímero.
        if (position() > 0) {
            for (const auto& m : messages_ref) {
                if (m.role == "system") {
                    *error_code = "unsupported_role_sequence";
                    *error = "Gemma 4 no admite un mensaje 'system' entre "
                             "turnos; solo al inicio de la sesión";
                    return {};
                }
            }
        }
        Gemma4ChatOptions options;
        options.add_generation_prompt = true;
        options.turn_open = M.chat.turn_open;
        options.turn_close = M.chat.turn_close;
        options.model_role = M.chat.assistant_role;
        // Lo que su plantilla pone al empezar la respuesta: sin él, el 12B escribe el
        // pensamiento vacío él mismo y llega al texto visible.
        options.assistant_start = no_thinking ? M.chat.assistant_no_thinking : M.chat.assistant_thinking;
        if (const auto id = tokenizer->bos_token_id()) options.bos = tokenizer->id_to_token(*id);
        auto ids = tokenizer->encode(format_gemma4_chat(messages_ref, options),
                                     false, false);
        const int32_t bos = tokenizer->bos_token_id().value_or(2);
        if (position() > 0 && !ids.empty() && ids.front() == bos) {
            ids.erase(ids.begin());   // el BOS ya está en el KV
        }
        return ids;
    }

    std::vector<int32_t> ids;
    auto push = [&](const std::string& s) {
        auto seg = tokenizer->encode(s, false, false);
        ids.insert(ids.end(), seg.begin(), seg.end());
    };
    const auto turn = [&](const std::string& role, const std::string& content) {
        ids.push_back(turn_start);
        push(role + "\n" + content);
        ids.push_back(turn_end);
        push("\n");
    };
    // El Qwen4 empieza toda conversación con un `system` que dice cuánto razonar, antes de
    // cualquier otro: es lo que hace su codificador de referencia. Va en el primer turno de
    // la sesión; los siguientes llegan con la historia ya en el KV.
    const auto& chat = M.chat;
    if (position() == 0 && !chat.begin.empty()) push(chat.begin);
    const std::string& effort = no_thinking ? chat.system_no_thinking : chat.system_thinking;
    if (position() == 0 && !effort.empty()) turn("system", effort);
    for (const auto& m : messages_ref) turn(m.role, m.content);
    ids.push_back(turn_start);
    push(chat.assistant_role + "\n");
    // Lo que la plantilla pone al empezar la respuesta. Sin pensar, cierra el pensamiento
    // (Qwen3.5/3.6: `<think>\n\n</think>\n\n`, Qwen4: `<think></think>`): sin ese bloque
    // el modelo lo abre él, el motor se lo cierra por presupuesto y la respuesta llega
    // precedida de saltos de línea. Con presupuesto, la del Qwen4 lo deja abierto.
    const std::string& start = no_thinking ? chat.assistant_no_thinking : chat.assistant_thinking;
    if (think_open && think_close && !start.empty()) push(start);
    return ids;
}

std::vector<size_t> InferenceSession::Impl::prefill_anchors(const std::vector<int32_t>& ids) const {
    std::vector<size_t> out;
    if (!state->keeps_snapshots()) return out;
    for (size_t i = ids.size(); i-- > 1 && out.size() < kTurnAnchors;) {
        if (ids[i] == turn_start) out.push_back(i);
    }
    if (position() == 0 && instructions_end > 0 && instructions_end < ids.size()) {
        out.push_back(instructions_end);
    }
    const size_t think_at = thinking_anchor(ids);
    if (think_at != SIZE_MAX) out.push_back(think_at);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

size_t InferenceSession::Impl::leading_system_end(const std::vector<int32_t>& ids) const {
    bool system = false;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        if (ids[i] != turn_start) continue;
        if (tokenizer->decode({ids[i + 1]}) != "system") return system ? i : 0;
        system = true;
    }
    return 0;
}

size_t InferenceSession::Impl::thinking_anchor(const std::vector<int32_t>& ids) const {
    if (!state->keeps_snapshots() || !think_open) return SIZE_MAX;
    const auto it = std::find(ids.rbegin(), ids.rend(), *think_open);
    if (it == ids.rend()) return SIZE_MAX;
    const size_t at = static_cast<size_t>(ids.rend() - it) - 1;
    constexpr size_t kMaxTail = 8;   // `<think>\n\n</think>\n\n` son 4 tokens
    if (ids.size() - at - 1 > kMaxTail) return SIZE_MAX;
    for (size_t i = at + 1; i < ids.size(); ++i) {
        if (think_close && ids[i] == *think_close) continue;
        const std::string piece = tokenizer->decode({ids[i]});
        if (piece.empty() || piece.find_first_not_of(" \t\r\n") != std::string::npos) return SIZE_MAX;
    }
    return at;
}

std::string InferenceSession::Impl::log_text(const std::vector<int32_t>& tokens, size_t from, size_t to) const {
    std::vector<int32_t> part;
    for (size_t i = from; i < std::min(to, tokens.size()); ++i) if (tokens[i] != kKvFill) part.push_back(tokens[i]);
    if (part.empty()) return "(fin)";
    const std::string text = tokenizer->decode(part);
    std::string out;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        const size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
        bool whole = n > 0 && i + n <= text.size();
        for (size_t k = 1; whole && k < n; ++k) whole = (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
        if (!whole) { ++i; continue; }   // un carácter partido por el corte entre tokens
        if (c == '\n') out += "\\n";
        else if (c < 0x20 || c == 0x7F) out += ' ';
        else out.append(text, i, n);
        i += n;
    }
    return out;
}

uint32_t InferenceSession::Impl::reuse_prefix(std::vector<int32_t>& ids, std::string* change) {
    const size_t had = kv_tokens.size();
    std::string where;   // antes de rebobinar, que borra los tokens de antes
    const auto done = [&](uint32_t reused) {
        constexpr size_t kWorthLogging = 64;   // menos que eso se relee en un momento
        if (had - reused >= kWorthLogging) *change = where + ", reaprovecha " + std::to_string(reused);
        return reused;
    };
    // `puesto[i]` es el puesto del KV donde empieza el token i del prompt. Coincide
    // con i hasta el primer adjunto ya procesado, que ocupa muchos puestos para un
    // solo marcador del prompt (ver `kKvFill`).
    std::vector<uint32_t> puesto;
    size_t en_kv = 0;
    while (puesto.size() < ids.size() && en_kv < kv_tokens.size() &&
           kv_tokens[en_kv] == ids[puesto.size()]) {
        puesto.push_back(static_cast<uint32_t>(en_kv));
        ++en_kv;
        while (en_kv < kv_tokens.size() && kv_tokens[en_kv] == Impl::kKvFill) ++en_kv;
    }
    size_t comun = puesto.size();
    if (had >= 64) {
        constexpr size_t kBefore = 12, kAfter = 24;
        where = "coincide hasta " + std::to_string(en_kv) + " de " + std::to_string(had) + " tras «" +
                (comun ? log_text(ids, comun - std::min(comun, kBefore), comun) : std::string("(principio)")) +
                "»: antes «" + log_text(kv_tokens, en_kv, en_kv + kAfter) + "», ahora «" + log_text(ids, comun, comun + kAfter) + "»";
    }
    // Keep the final token for forward when the entire prompt matches.
    // Validate the actual target before discarding any input IDs.
    if (comun == ids.size() && comun > 0) --comun;
    // Dejar el KV vacío no aporta nada y complica el resto; con cero comunes
    // se reinicia como siempre.
    const uint32_t destino = comun < puesto.size() ? puesto[comun] : static_cast<uint32_t>(en_kv);
    if (comun > 0 && can_rewind(destino)) {
        rewind(destino);
        // Con capas lineales el rebobinado cae en la copia del estado más cercana, que
        // puede quedar antes del destino: solo se da por procesado lo que hay de verdad.
        // Si cae en mitad de un adjunto no hay token del prompt que empiece ahí.
        if (position() != destino) {
            const auto at = std::lower_bound(puesto.begin(), puesto.begin() + static_cast<long>(comun),
                                             position());
            if (at != puesto.begin() + static_cast<long>(comun) && *at == position()) {
                comun = static_cast<size_t>(at - puesto.begin());
            } else {
                clear();
                comun = 0;
            }
        }
        ids.erase(ids.begin(), ids.begin() + static_cast<long>(comun));
        return done(position());
    }
    clear();
    return done(0);
}

}  // namespace helios
