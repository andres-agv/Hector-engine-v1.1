// POST /v1/chat/completions: turnos del cliente contra lo que ya guarda el KV,
// recorte de lo más antiguo con el contexto lleno y respuesta con o sin `stream`.
#include "servidor.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#include "imagenes.hpp"
#include "../../src/mini_json.hpp"

namespace helios::server {

namespace mj = helios::mini_json;

namespace {

std::string trimmed(const std::string& s) {
    size_t a = 0, b = s.size();
    const auto blank = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
    while (a < b && blank(s[a])) ++a;
    while (b > a && blank(s[b - 1])) --b;
    return s.substr(a, b - a);
}

struct Turn {
    std::string role, text;
    std::vector<Image> images;
    uint64_t images_hash() const {
        uint64_t h = 1469598103934665603ull;
        for (const Image& image : images) {
            h = fnv1a(h, &image.width, sizeof(image.width));
            h = fnv1a(h, &image.height, sizeof(image.height));
            h = fnv1a(h, image.rgb.data(), image.rgb.size());
        }
        return h;
    }
};

bool parse_turns(const mj::Value& doc, std::vector<Turn>* turns, std::string* error) {
    const mj::Value* messages = doc.get("messages");
    if (!messages || !messages->is_array() || messages->array->empty()) {
        *error = "falta `messages`";
        return false;
    }
    for (const mj::Value& m : *messages->array) {
        Turn turn;
        if (const auto* role = m.get("role")) turn.role = role->str();
        if (turn.role.empty()) { *error = "mensaje sin `role`"; return false; }
        const mj::Value* content = m.get("content");
        if (content && content->is_array()) {
            for (const mj::Value& part : *content->array) {
                const std::string type = part.get("type") ? part.get("type")->str() : "";
                if (type == "text") {
                    if (const auto* text = part.get("text")) turn.text += text->str();
                } else if (type == "image_url") {
                    const mj::Value* url = part.get("image_url");
                    const std::string value = !url ? "" : url->is_object()
                        ? (url->get("url") ? url->get("url")->str() : "") : url->str();
                    Image image;
                    if (!parse_image_url(value, &image, error)) return false;
                    turn.images.push_back(std::move(image));
                } else {
                    *error = "parte de contenido no admitida: " + type;
                    return false;
                }
            }
        } else if (content) {
            turn.text = content->str();
        }
        turns->push_back(std::move(turn));
    }
    if (turns->back().role == "assistant") {
        *error = "el último mensaje no puede ser del asistente";
        return false;
    }
    if (turns->back().images.size() > 1) {
        *error = "una imagen por turno";
        return false;
    }
    return true;
}

std::string timings_json(const InferenceSession::TurnStats& st, uint32_t max_seq) {
    const double tps = st.decode_ms > 0 ? st.generated_tokens * 1000.0 / st.decode_ms : 0.0;
    char buffer[512];
    snprintf(buffer, sizeof(buffer),
             "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
             "\"timings\":{\"prefill_tokens\":%u,\"prefill_ms\":%.3f,\"first_token_ms\":%.3f,"
             "\"decode_ms\":%.3f,\"tokens_per_second\":%.3f,\"cache_position\":%u,\"max_seq_len\":%u}",
             st.cache_position_before + st.prefill_tokens, st.generated_tokens,
             st.cache_position_before + st.prefill_tokens + st.generated_tokens,
             st.prefill_tokens, st.prefill_ms, st.first_token_ms, st.decode_ms, tps,
             st.cache_position, max_seq);
    return buffer;
}

const char* finish_reason(InferenceSession::FinishReason reason) {
    switch (reason) {
        case InferenceSession::FinishReason::MaxTokens:
        case InferenceSession::FinishReason::ContextFull: return "length";
        default: return "stop";
    }
}

}  // namespace

void chat_completions(Server& server, const http::Request& request, http::Connection& connection) {
    mj::Value doc;
    std::string error;
    if (!mj::Parser::parse(request.body, &doc, &error) || !doc.is_object()) {
        connection.respond(400, kJson, error_json("JSON no válido: " + error, "invalid_json"));
        return;
    }
    std::vector<Turn> turns;
    if (!parse_turns(doc, &turns, &error)) {
        connection.respond(400, kJson, error_json(error, "invalid_messages"));
        return;
    }
    const bool stream = doc.get("stream") && doc.get("stream")->boo(false);
    InferenceSession::GenConfig gen;
    gen.temperature = server.temperature;
    gen.max_visible_tokens = 1024;
    gen.max_thinking_tokens = 0;
    if (const auto* v = doc.get("temperature")) gen.temperature = static_cast<float>(v->num(gen.temperature));
    if (const auto* v = doc.get("top_k")) gen.top_k = static_cast<int>(v->num(0));
    if (const auto* v = doc.get("top_p")) gen.top_p = static_cast<float>(v->num(0));
    if (const auto* v = doc.get("repetition_penalty")) gen.repetition_penalty = static_cast<float>(v->num(0));
    if (const auto* v = doc.get("max_tokens")) gen.max_visible_tokens = static_cast<int>(v->num(1024));
    if (const auto* v = doc.get("max_completion_tokens")) gen.max_visible_tokens = static_cast<int>(v->num(1024));
    if (const auto* v = doc.get("max_thinking_tokens")) gen.max_thinking_tokens = static_cast<int>(v->num(0));
    if (gen.max_visible_tokens < 1) gen.max_visible_tokens = 1;

    std::lock_guard<std::mutex> lock(server.busy);
    if (!server.session) {
        connection.respond(503, kJson, error_json("no hay ningún modelo cargado", "no_model"));
        return;
    }
    server.generating.store(true);
    struct Idle {
        Server& server;
        ~Idle() {
            server.generating.store(false);
            std::lock_guard<std::mutex> meta(server.meta);
            server.snapshot.cache_position = server.session ? server.session->cache_position() : 0;
        }
    } idle{server};

    const uint32_t max_seq = server.session->info().max_seq_len;
    const size_t sys = turns[0].role == "system" || turns[0].role == "developer" ? 1 : 0;
    const auto same_turn = [](const Held& held, const Turn& turn) {
        return held.role == turn.role && held.text == trimmed(turn.text) && held.images_hash == turn.images_hash();
    };
    // Lo que se recortó en peticiones anteriores sigue llegando (el cliente reenvía la
    // conversación entera): se reconoce y se aparta. Si no coincide, es otra conversación.
    {
        bool same = !server.dropped.empty() && turns.size() > sys + server.dropped.size();
        for (size_t i = 0; same && i < server.dropped.size(); ++i) same = same_turn(server.dropped[i], turns[sys + i]);
        if (same) turns.erase(turns.begin() + sys, turns.begin() + sys + server.dropped.size());
        else server.dropped.clear();
    }
    // Con el contexto lleno se descarta lo más antiguo de la conversación (nunca el
    // sistema ni el mensaje nuevo) hasta dejarla en media ventana, y se reprocesa el
    // resto: la charla sigue. El tamaño de cada turno se estima por sus caracteres, con
    // la proporción que da lo que ya hay en el KV.
    size_t trimmed_now = 0;
    const auto drop_oldest = [&]() {
        const size_t old = turns.size() - sys - 1;
        if (old == 0) return false;
        size_t held_chars = 0, left_chars = 0;
        for (const Held& held : server.held) held_chars += held.text.size() + 16;
        for (size_t i = sys; i < turns.size(); ++i) left_chars += turns[i].text.size() + 16;
        const uint32_t position = server.session->cache_position();
        const double chars_per_token = position > 256 && held_chars > 0 ? double(held_chars) / position : 3.0;
        const double budget = 0.5 * max_seq * chars_per_token;
        size_t count = 0;
        while (count < old && (count == 0 || double(left_chars) > budget)) left_chars -= turns[sys + count++].text.size() + 16;
        while (count < old && turns[sys + count].role != "user") ++count;   // lo que queda empieza por el usuario
        for (size_t i = 0; i < count; ++i)
            server.dropped.push_back({turns[sys + i].role, trimmed(turns[sys + i].text), turns[sys + i].images_hash()});
        turns.erase(turns.begin() + sys, turns.begin() + sys + count);
        trimmed_now += count;
        server.session->reset();
        server.held.clear();
        std::cerr << "[server] contexto lleno: se descartan los " << count << " mensajes más antiguos" << std::endl;
        return true;
    };

    std::vector<ChatMessage> messages;
    std::vector<InferenceSession::ImageAttachment> attachments;
    bool reused = true;   // falso si en esta petición hubo que vaciar el KV
    const auto prepare = [&]() {
        // ¿El KV ya tiene el principio de esta conversación?
        bool reuse = server.held.size() < turns.size();
        for (size_t i = 0; reuse && i < server.held.size(); ++i) reuse = same_turn(server.held[i], turns[i]);
        if (!reuse) {
            server.session->reset();
            server.held.clear();
            reused = false;
        }
        messages.clear();
        for (size_t i = server.held.size(); i < turns.size(); ++i) {
            if (i + 1 < turns.size() && !turns[i].images.empty())
                std::cerr << "[server] se omite una imagen de un mensaje anterior al reconstruir el KV" << std::endl;
            messages.push_back({turns[i].role, turns[i].text});
        }
        attachments.clear();
        for (const Image& image : turns.back().images) {
            InferenceSession::ImageAttachment attachment;
            attachment.data = image.rgb.data();
            attachment.byte_size = image.rgb.size();
            attachment.width = image.width;
            attachment.height = image.height;
            attachment.row_stride_bytes = size_t(image.width) * 3;
            attachments.push_back(attachment);
        }
    };
    prepare();
    // Mejor recortar antes que quedarse sin sitio a media respuesta.
    const uint32_t headroom = std::min<uint32_t>(max_seq / 2, uint32_t(gen.max_visible_tokens) + 512);
    if (server.session->cache_position() + headroom > max_seq && drop_oldest()) prepare();

    const std::string id = "chatcmpl-" + std::to_string(++server.served);
    const std::string head = "\"id\":\"" + id + "\",\"created\":" + std::to_string(std::time(nullptr)) +
                             ",\"model\":\"" + json_escape(server.model_name) + "\"";
    const auto chunk = [&](const std::string& delta, const std::string& tail) {
        return "data: {" + head + ",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":" +
               delta + ",\"finish_reason\":" + tail + "}\n\n";
    };

    std::atomic<bool> cancel{false};
    std::string visible;
    if (stream) {
        connection.begin_stream("text/event-stream; charset=utf-8");
        connection.write(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null}]"));
    }
    const auto emit = [&](const std::string& text) {
        if (text.empty()) return;
        visible += text;
        if (!stream) return;
        if (!connection.write(chunk("{\"content\":\"" + json_escape(text) + "\"}", "null}]")))
            cancel.store(true);   // el cliente se fue: no seguir generando para nadie
    };
    // Lo que genera el modelo no es todo respuesta: los bloques de pensamiento
    // (<|channel>...<channel|>, que Gemma 4 abre a veces aunque estén vacíos) se
    // descartan.
    std::string raw;
    size_t emitted = 0;
    const auto on_text = [&](const std::string& text) {
        static const std::string think_open = "<|channel>", think_close = "<channel|>";
        raw += text;
        for (;;) {
            const size_t think = raw.find(think_open, emitted);
            if (think == std::string::npos) {
                // No soltar un principio de marcador que aún puede completarse.
                size_t safe = raw.size();
                for (size_t k = std::min(think_open.size() - 1, raw.size() - emitted); k > 0; --k) {
                    if (raw.compare(raw.size() - k, k, think_open, 0, k) == 0) {
                        safe = raw.size() - k;
                        break;
                    }
                }
                emit(raw.substr(emitted, safe - emitted));
                emitted = safe;
                return;
            }
            emit(raw.substr(emitted, think - emitted));
            emitted = think;
            const size_t close = raw.find(think_close, think);
            if (close == std::string::npos) return;
            emitted = close + think_close.size();
        }
    };
    InferenceSession::TurnStats stats;
    InferenceSession::FinishReason reason = InferenceSession::FinishReason::Eos;
    std::string error_code;
    uint32_t before = server.session->cache_position();
    bool ok = server.session->run_turn(messages, attachments, gen, on_text, {}, {}, cancel, &stats, &reason,
                                       &error_code, &error);
    // Si ni así cabe el turno, se sigue descartando lo más antiguo.
    while (!ok && error_code == "context_full" && !cancel.load() && drop_oldest()) {
        prepare();
        before = server.session->cache_position();
        error.clear();
        error_code.clear();
        stats = {};
        ok = server.session->run_turn(messages, attachments, gen, on_text, {}, {}, cancel, &stats, &reason,
                                      &error_code, &error);
    }
    if (ok && raw.find("<|channel>", emitted) == std::string::npos)
        emit(raw.substr(emitted));   // lo retenido por si era un marcador
    if (!ok) {
        // Si el KV no volvió a donde estaba, lo guardado ya no lo describe.
        if (server.session->cache_position() != before) {
            server.session->reset();
            server.held.clear();
        }
        std::cerr << "[server] " << id << " error " << error_code << ": " << error << std::endl;
        const std::string body = error_json(error, error_code.empty() ? "generation_failed" : error_code);
        if (stream) connection.write("data: " + body + "\n\ndata: [DONE]\n\n");
        else connection.respond(error_code == "unsupported_attachment" ? 400 : 500, kJson, body);
        return;
    }

    server.held.clear();
    for (const Turn& turn : turns)
        server.held.push_back({turn.role, trimmed(turn.text), turn.images_hash()});
    server.held.push_back({"assistant", trimmed(visible), Turn{}.images_hash()});

    const std::string tail = timings_json(stats, max_seq) + ",\"trimmed_messages\":" + std::to_string(trimmed_now) +
                             ",\"context_full\":" +
                             (reason == InferenceSession::FinishReason::ContextFull ? "true" : "false");
    {
        std::lock_guard<std::mutex> meta(server.meta);
        Snapshot& s = server.snapshot;
        s.requests++;
        s.prompt_tokens += stats.prefill_tokens;
        s.generated_tokens += stats.generated_tokens;
        s.last_prefill_tokens = stats.prefill_tokens;
        s.last_prefill_ms = stats.prefill_ms;
        s.last_generated = stats.generated_tokens;
        s.last_decode_ms = stats.decode_ms;
        s.last_first_token_ms = stats.first_token_ms;
    }
    const double tps = stats.decode_ms > 0 ? stats.generated_tokens * 1000.0 / stats.decode_ms : 0.0;
    fprintf(stderr, "[server] %s prefill %u tok %.0f ms | %u tok %.1f tok/s | KV %u/%u%s\n", id.c_str(),
            stats.prefill_tokens, stats.prefill_ms, stats.generated_tokens, tps, stats.cache_position, max_seq,
            reused ? "" : " (KV reiniciado)");
    if (stream) {
        connection.write(chunk("{}", std::string("\"") + finish_reason(reason) + "\"}]," + tail));
        connection.write("data: [DONE]\n\n");
    } else {
        connection.respond(200, kJson,
            "{" + head + ",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":"
            "{\"role\":\"assistant\",\"content\":\"" + json_escape(visible) + "\"},\"finish_reason\":\"" +
            finish_reason(reason) + "\"}]," + tail + "}");
    }
}

}  // namespace helios::server
