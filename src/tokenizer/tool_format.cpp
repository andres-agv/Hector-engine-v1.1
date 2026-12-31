#include "tool_format.hpp"

namespace helios {

ToolFormat detect_tool_format(const std::string& chat_template,
                              const std::function<bool(const std::string&)>& is_token) {
    ToolFormat format;
    const auto mentions = [&](const char* text) { return chat_template.find(text) != std::string::npos; };
    const auto tokens = [&](const char* open, const char* close) { return is_token(open) && is_token(close); };
    // Una plantilla que no recibe `tools` no tiene cómo declarárselas al modelo.
    if (!mentions("tools"))
        return format;

    if (mentions("<|tool_call>call:") && tokens("<|tool_call>", "<tool_call|>")) {
        format.syntax = "gemma4";
        format.call_open = "<|tool_call>";
        format.call_close = "<tool_call|>";
        if (mentions("<|tool_response>") && tokens("<|tool_response>", "<tool_response|>")) {
            format.response_open = "<|tool_response>";
            format.response_close = "<tool_response|>";
        }
        return format;
    }

    // Muse Glimmer: las etiquetas de la llamada son texto corriente, no tokens; los mensajes los separan
    // `<|start|>` y `<|message|>`.
    if (mentions("<atem:function_calls>") && mentions("<atem:invoke name=\"") && tokens("<|start|>", "<|message|>")) {
        format.syntax = "atem_xml";
        format.call_open = "<atem:function_calls>";
        format.call_close = "</atem:function_calls>";
        return format;
    }

    // MiniCPM5: la llamada es el propio `<function name="…">…</function>`, sin envoltorio, y
    // `<function` es un token (el nombre va detrás como texto).
    if (mentions("<function name=\"") && mentions("<param name=\"") && tokens("<function", "</function>")) {
        format.syntax = "minicpm_xml";
        format.call_open = "<function";
        format.call_close = "</function>";
        if (mentions("<tool_response>") && tokens("<tool_response>", "</tool_response>")) {
            format.response_open = "<tool_response>";
            format.response_close = "</tool_response>";
        }
        return format;
    }

    if (mentions("<tool_call>") && tokens("<tool_call>", "</tool_call>")) {
        // Qwen 3.5 y Qwen3-Coder escriben etiquetas; Qwen 2.5 y 3, JSON.
        if (mentions("<function="))
            format.syntax = "qwen_xml";
        else if (mentions("\"name\"") || mentions("tojson"))
            format.syntax = "json";
        else
            return format;
        format.call_open = "<tool_call>";
        format.call_close = "</tool_call>";
        // El Qwen4 tiene los tokens pero escribe los resultados como un turno `tool`.
        if (mentions("<tool_response>") && tokens("<tool_response>", "</tool_response>")) {
            format.response_open = "<tool_response>";
            format.response_close = "</tool_response>";
        }
    }
    return format;
}

}  // namespace helios
