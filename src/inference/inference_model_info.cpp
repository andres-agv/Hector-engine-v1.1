// Lo que un modelo cargado anuncia: su muestreo, sus marcas de chat, cómo llama a herramientas y qué
// tokens no puede escribir. Son pasos de Model::load (model_family.hpp).

#include "model_family.hpp"
#include "prompt_only_tokens.hpp"
#include "tool_format.hpp"

#include <cstdlib>
#include <iostream>

namespace helios {
namespace {

float env_f(const char* k, float def) {
    const char* v = getenv(k);
    return v ? static_cast<float>(atof(v)) : def;
}
int env_i(const char* k, int def) {
    const char* v = getenv(k);
    return v ? atoi(v) : def;
}

}  // namespace

void choose_sampling(ModelState& s, const Model::Config& config) {
    // Sin penalización de repetición por defecto, en ninguna familia. Hasta el 19/11 lo
    // que no era Gemma 4 heredaba la del oráculo (1,15 y 0,1 por frecuencia). Con el
    // Qwen3.6 35B dirigido en greedy por HexOS cortaba el turno a media palabra («Voy a
    // proponer la versión correg»): la ventana arrastra el código de la llamada anterior,
    // los tokens corrientes quedan castigados y <|im_end|>, que nunca se penaliza, gana.
    // Quien la quiera la pide con HELIOS_REP / HELIOS_FREQ.
    // Lo demás, y la penalización si su fabricante la pide, viene en el HNF.
    s.cfg_freq = env_f("HELIOS_FREQ", 0.0f);
    s.penalty_window = env_i("HELIOS_WINDOW", 384);
    {
        const FixedSampling fixed{config.temperature, env_i("HELIOS_TOPK", 0),
                                  env_f("HELIOS_TOPP", 0.0f), env_f("HELIOS_REP", 0.0f)};
        s.info.sampling = model_sampling(s.model_config, s.family->engine_sampling(), fixed);
        for (SamplingValues* v : {&s.info.sampling.thinking, &s.info.sampling.no_thinking}) {
            v->top_k = effective_top_k(v->top_k);
            std::cerr << "[modelo] muestreo " << (v == &s.info.sampling.thinking ? "razonando" : "sin razonar")
                      << ": temperatura " << v->temperature << ", top_k " << v->top_k << ", top_p " << v->top_p
                      << ", repetición " << v->repetition_penalty << std::endl;
        }
        std::cerr << "[modelo] muestreo: " << (s.info.sampling.from_model ? "del HNF" : "del motor (el HNF no lo trae)")
                  << ", frecuencia " << s.cfg_freq << ", ventana " << s.penalty_window << std::endl;
        if (const std::string missing = unsupported_sampling(s.model_config); !missing.empty())
            std::cerr << "[modelo] AVISO: el HNF pide " << missing << ", que el motor no aplica" << std::endl;
    }
    s.seed = env_i("HELIOS_SEED", 0);
}

void publish_info(ModelState& s, const ModelCapabilities& caps) {
    s.info.architecture = s.family->architecture(caps);
    s.info.max_seq_len = s.max_seq_len;
    // Solo se anuncia lo que el ejecutable puede cumplir de verdad.
    if (s.multimodal) s.info.vision_adapter = s.multimodal->id();
    s.info.multimodal = (s.multimodal != nullptr);
    s.info.vision_dropped = s.placement.vision_dropped;
    s.info.chat_template = s.loader.chat_template();
    if (const auto id = s.tokenizer->bos_token_id()) s.info.bos_token = s.tokenizer->id_to_token(*id);
    if (const auto id = s.tokenizer->eos_token_id()) s.info.eos_token = s.tokenizer->id_to_token(*id);
    // Se anuncia lo que hay en el tokenizer: sin la marca que cierra, no razona.
    {
        const std::string& open = s.chat.think_open;
        const std::string& close = s.chat.think_close;
        if (s.channels.active()) {   // la apertura es una cabecera entera, no un token
            s.info.thinking_open = open;
            s.info.thinking_close = close;
        } else if (s.tokenizer->token_to_id(close)) {
            s.info.thinking_close = close;
            if (s.tokenizer->token_to_id(open)) s.info.thinking_open = open;
        }
    }
    // Las marcas del chat; las de los adjuntos, solo si esta carga los admite.
    s.info.chat_turn_open = s.chat.turn_open;
    s.info.chat_turn_close = s.chat.turn_close;
    s.info.chat_assistant_role = s.chat.assistant_role;
    s.info.chat_assistant_thinking = s.chat.assistant_thinking;
    s.info.chat_assistant_no_thinking = s.chat.assistant_no_thinking;
    s.info.chat_system_thinking = s.chat.system_thinking;
    s.info.chat_system_no_thinking = s.chat.system_no_thinking;
    if (s.multimodal && s.multimodal->marker_token(AttachmentKind::ImageRgb8) >= 0)
        s.info.chat_image = s.chat.image;
    if (s.multimodal && s.multimodal->marker_token(AttachmentKind::AudioPcmF32) >= 0)
        s.info.chat_audio = s.chat.audio;
    // Lo que solo escribe el prompt: el muestreo de cada sesión lo veta.
    {
        std::vector<const ModelConfig*> configs = {&s.model_config};
        for (BlockID block : {BLOCK_VISION, BLOCK_AUDIO})
            if (s.loader.has_config_for_block(block)) configs.push_back(&s.loader.config_for_block(block));
        std::vector<int32_t> writes = {s.turn_start, s.turn_end, s.eos_id};
        if (s.think_open) writes.push_back(*s.think_open);
        if (s.think_close) writes.push_back(*s.think_close);
        for (const std::string& mark : {s.chat.think_open, s.chat.think_close})
            if (const auto id = s.tokenizer->token_to_id(mark)) writes.push_back(*id);
        const HTFTokenizer& tok = *s.tokenizer;
        s.prompt_only_tokens = prompt_only_tokens(
            configs, {s.chat.image, s.chat.audio},
            [&](const std::string& text) { return tok.encode(text); },
            [&](int32_t id) { return tok.is_added_token(id); }, writes);
        std::cerr << "[modelo] tokens vetados al generar (solo del prompt):";
        for (int32_t id : s.prompt_only_tokens) std::cerr << ' ' << tok.id_to_token(id);
        std::cerr << std::endl;
    }
    // Y cómo llama a herramientas, si su plantilla sabe ofrecérselas.
    {
        const ToolFormat tools = detect_tool_format(
            s.info.chat_template,
            [&](const std::string& token) { return s.tokenizer->token_to_id(token).has_value(); });
        s.info.tool_syntax = tools.syntax;
        s.info.tool_call_open = tools.call_open;
        s.info.tool_call_close = tools.call_close;
        s.info.tool_response_open = tools.response_open;
        s.info.tool_response_close = tools.response_close;
    }
}

}  // namespace helios
