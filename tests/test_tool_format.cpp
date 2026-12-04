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

    // Las marcas de la respuesta solo se anuncian si son tokens.
    f = detect(kQwenXml, {"<tool_call>", "</tool_call>"});
    require(f.syntax == "qwen_xml" && f.response_open.empty() && f.response_close.empty(),
            "response marks that are not tokens");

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
