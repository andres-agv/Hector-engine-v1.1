#pragma once

#include <functional>
#include <string>

namespace helios {

// Cómo escribe un modelo una llamada a herramienta y cómo se le devuelve la
// respuesta, sacado de su tokenizer y de la plantilla de chat que viaja en el
// HNF. Es para el cliente que formatea el prompt con esa plantilla: con esto
// sabe qué buscar en el texto generado y cómo leer los argumentos sin adivinar
// por la familia del modelo. El motor no cambia por anunciarlo.
struct ToolFormat {
    // Cómo van el nombre y los argumentos dentro de la llamada. Vacío: el
    // modelo no llama a herramientas (o su plantilla no sabe ofrecérselas).
    //   "gemma4"    <|tool_call>call:nombre{clave:<|"|>texto<|"|>,n:3}<tool_call|>
    //   "json"      <tool_call>{"name": "nombre", "arguments": {...}}</tool_call>
    //   "qwen_xml"  <tool_call><function=nombre><parameter=clave>valor</parameter></function></tool_call>
    //   "minicpm_xml" <function name="nombre"><param name="clave">valor</param></function>
    //               (MiniCPM5: sin envoltorio, una llamada tras otra; un valor con <, & o saltos de
    //               línea va en <![CDATA[...]]>). Las marcas son `<function` y `</function>`.
    //   "atem_xml"  <atem:function_calls>\n<atem:invoke name="nombre">\n<atem:parameter name="clave">valor</atem:parameter>
    //               \n</atem:invoke>\n</atem:function_calls> (Muse Glimmer). Una llamada por mensaje; sus marcas NO son
    //               tokens, sino texto: no valen como token de parada.
    std::string syntax;
    // Las marcas que encierran la llamada. Son tokens del modelo, salvo en "atem_xml".
    std::string call_open;
    std::string call_close;
    // Las que encierran la respuesta de la herramienta, si la plantilla las
    // escribe y son tokens del modelo; vacías si no. Un modelo que escribe
    // `response_open` justo tras la llamada (Gemma 4) se corta con ella como
    // token de parada.
    std::string response_open;
    std::string response_close;
};

// `chat_template`: la plantilla Jinja del HNF. `is_token`: si ese texto es un
// token del tokenizer. Solo se anuncia lo que está en los dos sitios: la
// plantilla sabe declarar herramientas y escribir llamadas, y sus marcas son
// tokens.
ToolFormat detect_tool_format(const std::string& chat_template,
                              const std::function<bool(const std::string&)>& is_token);

}  // namespace helios
