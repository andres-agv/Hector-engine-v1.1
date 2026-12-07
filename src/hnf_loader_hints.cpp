// hnf_loader_hints.cpp
// Configuración binaria del HNF (TNIH): cabecera, registros de texto, visión,
// cortex y código, y su paso a ModelConfig. Las extensiones de Gemma 4 están en
// hnf_loader_gemma4.cpp.

#include "hnf_loader.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>

namespace helios {

// ============================================================================
// EXECUTION HINTS - PRIORIDAD: BINARIO [0xB] > JSON [0xA]
// ============================================================================

bool HnfLoader::read_execution_hints(std::ifstream& f) {
    // La configuración binaria es obligatoria y la única fuente de configuración.
    if (blocks_[BLOCK_EXEC_HINTS_BIN].size == 0) {
        last_error_ = "HNFv10 sin componente de configuración";
        return false;
    }
    if (!read_execution_hints_binary(f)) {
        if (last_error_.empty()) last_error_ = "invalid binary execution hints";
        std::cerr << "HnfLoader: " << last_error_ << std::endl;
        return false;
    }
    return true;
}

bool HnfLoader::read_execution_hints_binary(std::ifstream& f) {
    const BlockEntry& block = blocks_[BLOCK_EXEC_HINTS_BIN];
    if (block.size < sizeof(ExecutionHintsBin)) return false;
    
    std::vector<uint8_t> data(block.size);
    f.clear(); f.seekg(block.offset);
    f.read(reinterpret_cast<char*>(data.data()), block.size);
    if (!f.good()) return false;
    
    return parse_execution_hints_binary(data.data(), data.size());
}

bool HnfLoader::parse_execution_hints_binary(const uint8_t* data, size_t size) {
    if (size < sizeof(ExecutionHintsBin)) {
        last_error_ = "binary execution hints header is truncated";
        return false;
    }

    ExecutionHintsBin hints{};
    std::memcpy(&hints, data, sizeof(hints));
    if (hints.magic != HINTS_MAGIC) {
        last_error_ = "binary execution hints have invalid magic";
        return false;
    }
    if (hints.version_major != 1) {
        last_error_ = "unsupported binary execution hints major version";
        return false;
    }

    auto range_fits = [size](uint32_t offset, size_t bytes) {
        const size_t start = static_cast<size_t>(offset);
        return start <= size && bytes <= size - start;
    };

    TextModelConfigBin text_config{};
    bool has_text_config = false;
    if (hints.text_offset > 0) {
        if (!range_fits(hints.text_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary text config is outside the hints block";
            return false;
        }
        std::memcpy(&text_config, data + hints.text_offset, sizeof(text_config));
        has_text_config = true;

        if (text_config.arch == ARCH_GEMMA4 &&
            !parse_gemma4_extension(data, size, hints, text_config)) {
            return false;
        }
    } else if (hints.num_text_models != 0) {
        last_error_ = "binary hints declare a text model without a text config";
        return false;
    }
    
    // Text → config_ (default) AND block_configs_[TEXT]
    if (has_text_config) {
        apply_text_config_bin(text_config, config_);
        apply_text_config_bin(text_config, block_configs_[BLOCK_TEXT_MODEL]);
    }
    // Vision
    if (hints.vision_offset > 0) {
        if (hints.num_vision_models != 1) {
            last_error_ = "binary vision config requires exactly one vision model";
            return false;
        }
        if (!range_fits(hints.vision_offset, sizeof(VisionModelConfigBin))) {
            last_error_ = "binary vision config is outside the hints block";
            return false;
        }
        VisionModelConfigBin vision_config{};
        std::memcpy(&vision_config, data + hints.vision_offset, sizeof(vision_config));
        if (vision_config.encoder_type > VISION_ENCODER_GEMMA4) {
            last_error_ = "binary vision config has an unknown encoder type";
            return false;
        }
        if (vision_config.encoder_type == VISION_ENCODER_GEMMA4 &&
            !parse_gemma4_vision_extension(data, size, hints, vision_config)) {
            return false;
        }
        if (vision_config.encoder_type != VISION_ENCODER_GEMMA4) {
            uint32_t unexpected_offset = 0;
            uint32_t unexpected_size = 0;
            std::memcpy(&unexpected_offset, hints.reserved + 12,
                        sizeof(unexpected_offset));
            std::memcpy(&unexpected_size, hints.reserved + 16,
                        sizeof(unexpected_size));
            if (unexpected_offset != 0 || unexpected_size != 0) {
                last_error_ = "non-Gemma vision config carries an unexpected GM4V pointer";
                return false;
            }
        }
        apply_vision_config_bin(vision_config);
    } else if (hints.num_vision_models != 0) {
        last_error_ = "binary hints declare a vision model without a vision config";
        return false;
    } else {
        uint32_t unexpected_offset = 0;
        uint32_t unexpected_size = 0;
        std::memcpy(&unexpected_offset, hints.reserved + 12,
                    sizeof(unexpected_offset));
        std::memcpy(&unexpected_size, hints.reserved + 16,
                    sizeof(unexpected_size));
        if (unexpected_offset != 0 || unexpected_size != 0) {
            last_error_ = "binary hints carry GM4V without a vision config";
            return false;
        }
    }
    // Cortex → block_configs_[CORTEX] (single call, no wrapper)
    if (hints.cortex_offset > 0) {
        if (!range_fits(hints.cortex_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary cortex config is outside the hints block";
            return false;
        }
        TextModelConfigBin cortex_config{};
        std::memcpy(&cortex_config, data + hints.cortex_offset, sizeof(cortex_config));
        apply_text_config_bin(cortex_config, block_configs_[BLOCK_CORTEX]);
    }
    // Code → block_configs_[CODE_EXEC] (single call, no wrapper)
    if (hints.code_offset > 0) {
        if (!range_fits(hints.code_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary code config is outside the hints block";
            return false;
        }
        TextModelConfigBin code_config{};
        std::memcpy(&code_config, data + hints.code_offset, sizeof(code_config));
        apply_text_config_bin(code_config, block_configs_[BLOCK_CODE_EXEC]);
    }
    
    config_.set("text_enabled", (hints.flags & 0x0001) != 0);
    config_.set("vision_enabled", (hints.flags & 0x0002) != 0);
    config_.set("audio_enabled", (hints.flags & 0x0004) != 0);
    config_.set("code_enabled", (hints.flags & 0x0008) != 0);
    config_.set("cortex_enabled", (hints.flags & 0x0010) != 0);
    return true;
}

// ============================================================================
// APPLY CONFIG — SINGLE GENERIC VERSION
// ============================================================================

void HnfLoader::apply_text_config_bin(const TextModelConfigBin& cfg, ModelConfig& target) {
    static const char* arch_names[] = {
        "unknown","llama","llama2","llama3","qwen","qwen2",
        "phi3","phi4","gemma","gemma2","mistral","mixtral","deepseek","clip","siglip","gemma4"
    };
    const uint32_t arch_index = cfg.arch <= ARCH_GEMMA4 ? cfg.arch : ARCH_UNKNOWN;
    target.set("arch", std::string(arch_names[arch_index]));
    
    static const char* dtype_names[] = {"fp16","bf16","fp32"};
    target.set("dtype", std::string(dtype_names[std::min(cfg.dtype, 2u)]));
    
    target.set("num_hidden_layers", (int64_t)cfg.num_hidden_layers);
    target.set("hidden_size", (int64_t)cfg.hidden_size);
    target.set("intermediate_size", (int64_t)cfg.intermediate_size);
    target.set("vocab_size", (int64_t)cfg.vocab_size);
    target.set("max_position_embeddings", (int64_t)cfg.max_position_embeddings);
    target.set("num_attention_heads", (int64_t)cfg.num_attention_heads);
    target.set("num_key_value_heads", (int64_t)cfg.num_key_value_heads);
    target.set("head_dim", (int64_t)cfg.head_dim);
    
    static const char* attn_types[] = {"mha","gqa","mqa"};
    target.set("attention_type", std::string(attn_types[std::min(cfg.attention_type, 2u)]));
    
    static const char* mlp_types[] = {"swiglu","swiglu_fused","geglu","gated","standard"};
    target.set("mlp_type", std::string(mlp_types[std::min(cfg.mlp_type, 4u)]));
    
    // Map MLP type to activation
    static const char* mlp_acts[] = {"silu","silu","gelu","silu","gelu"};
    target.set("mlp_activation", std::string(mlp_acts[std::min(cfg.mlp_type, 4u)]));
    
    static const char* norm_types[] = {"rmsnorm","layernorm"};
    target.set("norm_type", std::string(norm_types[std::min(cfg.norm_type, 1u)]));
    target.set("rms_norm_eps", (double)cfg.rms_norm_eps);
    
    static const char* rope_types[] = {"default","llama3","linear","dynamic","yarn","longrope","su","none","proportional"};
    const uint32_t rope_index = cfg.rope_type <= ROPE_PROPORTIONAL ? cfg.rope_type : ROPE_DEFAULT;
    target.set("rope_type", std::string(rope_types[rope_index]));
    target.set("rope_theta", (double)cfg.rope_theta);
    target.set("rope_scaling_factor", (double)cfg.rope_scaling_factor);
    target.set("partial_rotary_factor", (double)cfg.partial_rotary_factor);
    target.set("rope_dim", (int64_t)cfg.rope_dim);
    
    target.set("attention_bias", (cfg.flags & CFG_FLAG_ATTENTION_BIAS) != 0);
    target.set("mlp_bias", (cfg.flags & CFG_FLAG_MLP_BIAS) != 0);
    target.set("norm_bias", (cfg.flags & CFG_FLAG_NORM_BIAS) != 0);
    target.set("use_qk_norm", (cfg.flags & CFG_FLAG_USE_QK_NORM) != 0);
    target.set("parallel_attention", (cfg.flags & CFG_FLAG_PARALLEL_ATTENTION) != 0);
    target.set("tie_word_embeddings", (cfg.flags & CFG_FLAG_TIE_EMBEDDINGS) != 0);
}

void HnfLoader::apply_vision_config_bin(const VisionModelConfigBin& cfg) {
    ModelConfig& vc = block_configs_[BLOCK_VISION];
    static const char* enc_types[] = {"clip","siglip","vit","eva","gemma4"};
    const uint32_t encoder = cfg.encoder_type <= VISION_ENCODER_GEMMA4
        ? cfg.encoder_type : VISION_ENCODER_CLIP;
    vc.set("encoder_type", std::string(enc_types[encoder]));
    vc.set("image_size", (int64_t)cfg.image_size);
    vc.set("patch_size", (int64_t)cfg.patch_size);
    vc.set("hidden_size", (int64_t)cfg.hidden_size);
    vc.set("num_hidden_layers", (int64_t)cfg.num_hidden_layers);
    vc.set("num_attention_heads", (int64_t)cfg.num_attention_heads);
    vc.set("intermediate_size", (int64_t)cfg.intermediate_size);
    vc.set("num_channels", (int64_t)cfg.num_channels);
    vc.set("layer_norm_eps", (double)cfg.layer_norm_eps);
    vc.set("projection_dim", (int64_t)cfg.projection_dim);
    vc.set("num_image_tokens", (int64_t)cfg.num_image_tokens);
    vc.set("image_token_id", (int64_t)cfg.image_token_id);
    if (has_gemma4_vision_config_) {
        const Gemma4VisionConfig& gemma = gemma4_vision_config_;
        vc.set("num_key_value_heads", (int64_t)gemma.num_key_value_heads);
        vc.set("head_dim", (int64_t)gemma.head_dim);
        vc.set("position_embedding_size", (int64_t)gemma.position_embedding_size);
        vc.set("pooling_kernel_size", (int64_t)gemma.pooling_kernel_size);
        vc.set("max_soft_tokens", (int64_t)gemma.max_soft_tokens);
        vc.set("rope_theta", (double)gemma.rope_theta);
        vc.set("attention_scale", (double)gemma.attention_scale);
        vc.set("rms_norm_eps", (double)gemma.rms_norm_eps);
        vc.set("resize_multiple", (int64_t)gemma.resize_multiple);
    }
}

} // namespace helios
