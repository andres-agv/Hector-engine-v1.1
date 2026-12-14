#include "salida.hpp"

#include <atomic>
#include <cstdio>

#include "vram_budget.hpp"

namespace helios::runtime {

// --------------------------------------------------------------------------
// Escape de salida. El parseo lo hace mini_json, que respeta cadenas,
// escapes y pares surrogate: el anterior contaba llaves dentro de strings y
// bastaba pegarle código a Héctor para romperlo.
// --------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\t': o += "\\t";  break;
            case '\r': break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    return o;
}

// Como json_escape pero sin perder ningún byte: la plantilla tiene que llegar
// al cliente idéntica a la del HNF, retornos de carro incluidos.
std::string json_escape_exact(const std::string& s) {
    std::string o;
    o.reserve(s.size() + s.size() / 8);
    for (unsigned char c : s) {
        if (c == '\r') o += "\\r";
        else o += json_escape(std::string(1, static_cast<char>(c)));
    }
    return o;
}

// --------------------------------------------------------------------------
// Salida: una línea por evento, y solo por stdout.
// --------------------------------------------------------------------------

std::mutex g_out;

void emit(const std::string& line) {
    std::lock_guard<std::mutex> lock(g_out);
    std::fputs(line.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);   // el cliente lee en streaming: sin flush no hay UI
}


std::string state_json(uint32_t before, uint32_t now, uint32_t max_seq) {
    return "\"model_state\":{\"cache_position_before\":" + std::to_string(before) +
           ",\"cache_position\":" + std::to_string(now) +
           ",\"max_seq_len\":" + std::to_string(max_seq) + "}";
}

namespace {
std::atomic<uint64_t> g_vram_base{0};
}

void marcar_vram_base() { g_vram_base = process_shared_gpu_bytes(); }

std::string vram_json() {
    const auto mib = [](uint64_t b) { return std::to_string(b >> 20); };
    const uint64_t shared = process_shared_gpu_bytes(), base = g_vram_base.load();
    return "\"vram\":{\"free_mib\":" + mib(free_vram_bytes()) +
           ",\"others_mib\":" + mib(vram_used_by_other_processes()) +
           ",\"spilled_mib\":" + mib(shared > base ? shared - base : 0) + "}";
}

void emit_result(const std::string& rid, bool ok, uint32_t before,
                 uint32_t now, uint32_t max_seq) {
    emit("{\"type\":\"result\",\"request_id\":\"" + json_escape(rid) +
         "\",\"ok\":" + (ok ? "true" : "false") + "," +
         state_json(before, now, max_seq) + "}");
}

void emit_error(const std::string& rid, const std::string& code,
                const std::string& msg, uint32_t before, uint32_t now,
                uint32_t max_seq) {
    emit("{\"type\":\"error\",\"request_id\":\"" + json_escape(rid) +
         "\",\"code\":\"" + json_escape(code) +
         "\",\"message\":\"" + json_escape(msg) + "\"," +
         state_json(before, now, max_seq) + "}");
}

void emit_load_failed(const std::string& msg) {
    emit("{\"type\":\"load_failed\",\"message\":\"" + json_escape(msg) + "\"}");
}

// La línea de cabecera y los píxeles van juntos, sin que otro evento se cuele en medio.
void emitir_imagen(const std::string& cabecera, const std::vector<uint8_t>& rgb) {
    std::lock_guard<std::mutex> lock(g_out);
    std::fputs(cabecera.c_str(), stdout);
    std::fputc('\n', stdout);
    if (!rgb.empty()) std::fwrite(rgb.data(), 1, rgb.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

}  // namespace helios::runtime
