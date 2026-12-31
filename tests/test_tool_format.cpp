#include "tool_format.hpp"

#include <cstdlib>
#include <iostream>
#include <set>
#include <string>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        std::exit(1);
    }
}

helios::ToolFormat detect(const std::string& chat_template, const std::set<std::string>& vocabulary) {
    return helios::detect_tool_format(chat_template,
                                      [&](const std::string& token) { return vocabulary.count(token) > 0; });
}

// Trozos de las plantillas de verdad: lo que el detector mira de cada una.
const std::string kGemma4 =
    "{%- if tools -%}{%- for tool in tools %}{{- '<|tool>' -}}{%- endfor %}{%- endif -%}"
    "{{- '<|tool_call>call:' + function['name'] + '{' -}}{{- '}<tool_call|>' -}}"
    "{{- '<|tool_response>' -}}{{- '<tool_response|>' -}}";
const std::string kQwenJson =
    "{%- if tools %}<tools>{%- for tool in tools %}{{ tool | tojson }}{%- endfor %}</tools>"
    "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>"
    "{{- '<tool_call>\\n{\"name\": \"' }}{{- '<tool_response>\\n' }}";
const std::string kQwenXml =
    "{%- if tools %}<tools>{%- for tool in tools %}<function><name>{{ tool.name }}</name></function>"
    "{%- endfor %}</tools>{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
    "{{- '<parameter=' + args_name + '>\\n' }}{{- '</tool_call>' }}{{- '<tool_response>\\n' }}";

// MiniCPM5: <tools> en el system, la llamada sin envoltorio y la respuesta en un turno user.
const std::string kMiniCpm5 =
    "{%- if tools %}{{- '\\n</tools>\\n\\nTool usage guidelines:\\n' }}{%- endif %}"
    "{{- '<function name=\"' ~ tool_call.name ~ '\">' }}{{- '<param name=\"' ~ param_name ~ '\">' }}"
    "{{- '</param>' }}{{- '</function>' }}{{- '\\n<tool_response>\\n' }}{{- '\\n</tool_response>' }}";
const std::set<std::string> kMiniCpmTokens{"<function", "</function>", "<param", "</param>", "<tool_response>",
                                           "</tool_response>", "<tools>", "</tools>"};

// Muse Glimmer: las etiquetas de la llamada son texto; los tokens son los que separan los mensajes.
const std::string kGlimmer =
    "{%- if tools %}{{- '<atem:function_calls>\\n' }}{%- endif %}{{- '<atem:invoke name=\"' + name + '\">' }}"
    "{{- '</atem:function_calls>' }}{{- '<|start|>' + role + '<|message|>' }}";

const std::set<std::string> kGemmaTokens{"<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"};
const std::set<std::string> kQwenTokens{"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};

}  // namespace

int main() {
    auto f = detect(kGemma4, kGemmaTokens);
    require(f.syntax == "gemma4", "gemma4 syntax");
    require(f.call_open == "<|tool_call>" && f.call_close == "<tool_call|>", "gemma4 call marks");
    require(f.response_open == "<|tool_response>" && f.response_close == "<tool_response|>",
            "gemma4 response marks");

    f = detect(kQwenJson, kQwenTokens);
    require(f.syntax == "json", "qwen json syntax");
    require(f.call_open == "<tool_call>" && f.call_close == "</tool_call>", "qwen call marks");
    require(f.response_open == "<tool_response>" && f.response_close == "</tool_response>", "qwen response marks");

    f = detect(kQwenXml, kQwenTokens);
    require(f.syntax == "qwen_xml", "qwen xml syntax");

    f = detect(kMiniCpm5, kMiniCpmTokens);
    require(f.syntax == "minicpm_xml", "minicpm xml syntax");
    require(f.call_open == "<function" && f.call_close == "</function>", "minicpm call marks");
    require(f.response_open == "<tool_response>" && f.response_close == "</tool_response>", "minicpm response marks");
    require(detect(kMiniCpm5, {"<tool_response>", "</tool_response>"}).syntax.empty(), "minicpm without its call tokens");

    f = detect(kGlimmer, {"<|start|>", "<|message|>"});
    require(f.syntax == "atem_xml", "glimmer syntax");
    require(f.call_open == "<atem:function_calls>" && f.call_close == "</atem:function_calls>", "glimmer call marks");
    require(f.response_open.empty() && f.response_close.empty(), "glimmer results go in their own message");
    require(detect(kGlimmer, {}).syntax.empty(), "glimmer template without its message tokens");

    // Las marcas de la respuesta solo se anuncian si son tokens.
    f = detect(kQwenXml, {"<tool_call>", "</tool_call>"});
    require(f.syntax == "qwen_xml" && f.response_open.empty() && f.response_close.empty(),
            "response marks that are not tokens");
    // Ni si son tokens que la plantilla no escribe: el Qwen4 los tiene en el vocabulario y
    // pone los resultados en un turno `tool`.
    f = detect("{%- if tools %}{{- '<tool_call>\\n<function=' + name + '>' }}{{- '</tool_call>' }}{%- endif %}"
               "{{- '<|im_start|>tool\\n' + content }}", kQwenTokens);
    require(f.syntax == "qwen_xml" && f.response_open.empty() && f.response_close.empty(),
            "response tokens the template never writes");

    // Sin tokens de llamada, o sin una plantilla que reciba herramientas, nada.
    require(detect(kGemma4, {}).syntax.empty(), "gemma4 template without its tokens");
    require(detect(kQwenJson, {"<tool_call>"}).syntax.empty(), "only one of the call tokens");
    require(detect("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", kGemmaTokens).syntax.empty(),
            "template without tools");
    require(detect("", kQwenTokens).syntax.empty(), "no template");
    // Una plantilla que recibe herramientas pero no escribe llamadas reconocibles.
    require(detect("{% if tools %}{{ tools }}{% endif %}<tool_call>", kQwenTokens).syntax.empty(),
            "unknown call syntax");

    std::cout << "ToolFormatTest: all passed\n";
    return 0;
}
