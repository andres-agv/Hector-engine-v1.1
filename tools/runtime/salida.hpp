// Salida de helios_runtime: una línea JSON por evento, solo por stdout.
#pragma once

#include <cstdint>
#include <locale>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace helios::runtime {

// Escape de los eventos; json_escape_exact conserva también los retornos de carro.
std::string json_escape(const std::string& s);
std::string json_escape_exact(const std::string& s);

// Cerrojo de stdout: ningún evento se escribe a medias entre otros.
extern std::mutex g_out;

void emit(const std::string& line);

// El campo `tools` de `ready`: cómo llama el modelo a herramientas, o null.
template <class Info>
std::string herramientas(const Info& info) {
    if (info.tool_syntax.empty()) return "null";
    const auto par = [](const std::string& open, const std::string& close) {
        return "{\"open\":\"" + json_escape(open) + "\",\"close\":\"" + json_escape(close) + "\"}";
    };
    return "{\"syntax\":\"" + json_escape(info.tool_syntax) + "\",\"call\":" +
           par(info.tool_call_open, info.tool_call_close) + ",\"response\":" +
           (info.tool_response_open.empty() ? std::string("null")
                                            : par(info.tool_response_open, info.tool_response_close)) +
           "}";
}

// Las marcas con las que el motor formatea el chat; null en lo que este modelo no tiene.
template <class Info>
std::string marcas_chat(const Info& info) {
    const auto texto = [](const std::string& v) {
        return v.empty() ? std::string("null") : "\"" + json_escape(v) + "\"";
    };
    return "{\"turn_open\":\"" + json_escape(info.chat_turn_open) +
           "\",\"turn_close\":\"" + json_escape(info.chat_turn_close) +
           "\",\"assistant_role\":\"" + json_escape(info.chat_assistant_role) +
           "\",\"assistant_thinking\":\"" + json_escape(info.chat_assistant_thinking) +
           "\",\"assistant_no_thinking\":\"" + json_escape(info.chat_assistant_no_thinking) +
           "\",\"system_thinking\":" + texto(info.chat_system_thinking) +
           ",\"system_no_thinking\":" + texto(info.chat_system_no_thinking) +
           ",\"image\":" + texto(info.chat_image) + ",\"audio\":" + texto(info.chat_audio) + "}";
}

// El muestreo de los turnos que no fijan el suyo. `from_model`: el HNF lo trae.
template <class Info>
std::string muestreo(const Info& info) {
    const auto valores = [](const auto& v) {
        std::ostringstream o;
        o.imbue(std::locale::classic());
        o << "\"temperature\":" << v.temperature << ",\"top_k\":" << v.top_k << ",\"top_p\":" << v.top_p
          << ",\"repetition_penalty\":" << v.repetition_penalty;
        return o.str();
    };
    return "{\"from_model\":" + std::string(info.sampling.from_model ? "true" : "false") + "," +
           valores(info.sampling.thinking) + ",\"no_thinking\":{" + valores(info.sampling.no_thinking) + "}}";
}

// Las LoRA puestas: la del HNF, que va sola, y las de `--lora`.
template <class Info>
std::string loras(const Info& info) {
    std::string o;
    for (const auto& l : info.loras)
        o += std::string(o.empty() ? "" : ",") + "{\"name\":\"" + json_escape(l.name) + "\",\"from_model\":" +
             (l.from_hnf ? "true" : "false") + ",\"rank\":" + std::to_string(l.rank) + "}";
    return "[" + o + "]";
}

std::string state_json(uint32_t before, uint32_t now, uint32_t max_seq);
// La VRAM al acabar un turno, para que el cliente sepa si otro programa le ha quitado
// sitio al modelo después de cargarlo: `"vram":{"free_mib":…,"others_mib":…,"spilled_mib":…}`.
// `spilled_mib` es lo que la memoria compartida del proceso ha crecido desde
// `marcar_vram_base` (en Windows, lo que WDDM ha pasado a la RAM: el modelo va lento);
// en Linux, 0. Se llama a `marcar_vram_base` con el modelo ya cargado.
void marcar_vram_base();
std::string vram_json();
void emit_result(const std::string& rid, bool ok, uint32_t before,
                 uint32_t now, uint32_t max_seq);
void emit_error(const std::string& rid, const std::string& code,
                const std::string& msg, uint32_t before, uint32_t now,
                uint32_t max_seq);

// El modelo no cargó: `{"type":"load_failed","message":…}`, la única línea que sale por
// stdout en ese caso, justo antes de terminar con código 1. No es un `error` porque no
// contesta a ninguna petición y `ready` no ha llegado.
void emit_load_failed(const std::string& msg);

// La línea de cabecera y los píxeles van juntos, sin que otro evento se cuele en medio.
void emitir_imagen(const std::string& cabecera, const std::vector<uint8_t>& rgb);

}  // namespace helios::runtime
