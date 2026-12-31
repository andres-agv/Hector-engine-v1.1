// src/graph/graph_detect.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: detección de la arquitectura
// ============================================================================
// Lee los tensores cargados (en uno o en los dos motores, si el modelo va repartido) y la
// configuración del modelo, y rellena el ArchDescriptor.

#include "graph_builder.hpp"
#include "head_lora.hpp"
#include <algorithm>
#include <stdexcept>

namespace helios {

static ActivationType parse_activation(const std::string& s) {
    if (s == "silu" || s == "swish") return ActivationType::SILU;
    if (s == "gelu") return ActivationType::GELU;
    if (s == "gelu_new" || s == "gelu_fast" ||
        s == "gelu_pytorch_tanh") return ActivationType::GELU_NEW;
    if (s == "relu") return ActivationType::RELU;
    return ActivationType::SILU;  // Safe default
}

static RoPEType parse_rope_type(const std::string& s) {
    if (s == "default" || s == "standard") return RoPEType::DEFAULT;
    if (s == "llama3") return RoPEType::LLAMA3;
    if (s == "linear") return RoPEType::LINEAR;
    if (s == "dynamic") return RoPEType::DYNAMIC;
    if (s == "yarn") return RoPEType::YARN;
    if (s == "longrope") return RoPEType::LONGROPE;
    if (s == "su") return RoPEType::SU;
    if (s == "none") return RoPEType::NONE;
    return RoPEType::DEFAULT;
}

const TensorInfo* TensorLookup::get(const std::string& name) const {
    if (const TensorInfo* t = primary_.tensors().get(name)) return t;
    return secondary_ ? secondary_->tensors().get(name) : nullptr;
}

bool TensorLookup::any_with_prefix(const std::string& prefix) const {
    for (const Engine* engine : {&primary_, secondary_}) {
        if (!engine) continue;
        for (const auto& name : engine->tensors().names()) {
            if (name.compare(0, prefix.size(), prefix) == 0) return true;
        }
    }
    return false;
}

ArchDescriptor GraphBuilder::detect_architecture(
    const Engine& engine,
    const std::string& prefix,
    const ModelConfig& config,
    const Engine* secondary
) const {
    ArchDescriptor arch;
    arch.prefix = prefix;
    const TensorLookup tensors(engine, secondary);
    
    // ====== PHASE 1: Detect from tensors (ground truth) ======
    
    // Count layers
    while (arch.num_layers < 256 &&
           tensors.any_with_prefix(prefix + ".layer" + std::to_string(arch.num_layers) + ".")) {
        ++arch.num_layers;
    }
    if (arch.num_layers == 0) {
        throw std::runtime_error("No layers found for prefix: " + prefix);
    }
    // Con el modelo repartido, un hueco a mitad (una tarjeta sin sus capas) dejaría el resto fuera.
    const uint32_t declared = uint32_t(config.num_hidden_layers());
    if (secondary && declared && arch.num_layers != declared) {
        throw std::runtime_error("repartido entre dos GPUs se ven " + std::to_string(arch.num_layers) +
                                 " capas de " + std::to_string(declared));
    }
    
    // Detect from layer 0
    std::string L0 = prefix + ".layer0.";

    // Qwen3.5: capas de dos tipos. La atención se mira en la primera capa que lo sea; en esta
    // familia la capa 0 es lineal y no trae ningún tensor de atención.
    arch.layer_types = config.get<std::string>("layer_types", "");
    if (!arch.layer_types.empty()) {
        if (arch.layer_types.size() != arch.num_layers ||
            arch.layer_types.find_first_not_of("la") != std::string::npos ||
            arch.layer_types.find('a') == std::string::npos) {
            throw std::runtime_error("layer_types no cuadra con las capas del modelo: " + arch.layer_types);
        }
        arch.lin_key_heads = (uint32_t)config.get<int64_t>("linear_num_key_heads", 0);
        arch.lin_value_heads = (uint32_t)config.get<int64_t>("linear_num_value_heads", 0);
        arch.lin_key_dim = (uint32_t)config.get<int64_t>("linear_key_head_dim", 0);
        arch.lin_value_dim = (uint32_t)config.get<int64_t>("linear_value_head_dim", 0);
        arch.lin_kernel = (uint32_t)config.get<int64_t>("linear_conv_kernel", 0);
        arch.attn_output_gate = config.get<bool>("attn_output_gate", false);
        if (arch.has_linear() && (arch.lin_key_heads == 0 || arch.lin_value_heads == 0 || arch.lin_key_dim == 0 ||
                                  arch.lin_value_dim == 0 || arch.lin_kernel < 2 ||
                                  arch.lin_value_heads % arch.lin_key_heads != 0)) {
            throw std::runtime_error("faltan las dimensiones de la atención lineal en la configuración");
        }
    }
    arch.rope_axes3 = config.get<std::string>("vision_family", "") == "qwen3_5";
    // Qwen-Image-2.1: el texto de su Qwen3-VL, con RoPE 3D intercalado por secciones (t, h, w).
    if (config.get<std::string>("image_family", "") == "qimage21") {
        const std::string sections = config.get<std::string>("text_mrope_section", "");
        const size_t first = sections.find(','), second = sections.find(',', first + 1);
        if (first == std::string::npos || second == std::string::npos)
            throw std::runtime_error("el HNF de Qwen-Image-2.1 no trae text_mrope_section");
        const uint32_t h = uint32_t(std::stod(sections.substr(first + 1, second - first - 1)));
        const uint32_t w = uint32_t(std::stod(sections.substr(second + 1)));
        if (h != w) throw std::runtime_error("text_mrope_section con alto y ancho distintos: no se conoce");
        arch.rope_axes3 = true;
        arch.rope_axes3_limit = 3 * h;
    }
    arch.moe_experts = (uint32_t)config.get<int64_t>("moe_experts", 0);
    if (arch.has_moe()) {
        arch.moe_top_k = (uint32_t)config.get<int64_t>("moe_top_k", 0);
        arch.moe_intermediate = (uint32_t)config.get<int64_t>("moe_intermediate", 0);
        if (arch.moe_top_k == 0 || arch.moe_top_k > arch.moe_experts || arch.moe_intermediate == 0) {
            throw std::runtime_error("las dimensiones del MoE en la configuración no son válidas");
        }
        // Qué capas llevan MoE: las que traen enrutador. Densas son las que traen solo su MLP (las
        // primeras de MiniCPM5); en Qwen, ninguna. Una capa sin ninguna de las dos cosas es que no se
        // ve entera (antes pasaba con el modelo repartido): mejor parar que saltarse sus expertos.
        arch.moe_layers.assign(arch.num_layers, false);
        int32_t first_moe = -1;
        for (uint32_t l = 0; l < arch.num_layers; ++l) {
            const std::string LL = prefix + ".layer" + std::to_string(l) + ".";
            const bool router = tensors.exists(LL + "moe.router.weight");
            const bool dense = tensors.exists(LL + "mlp.gate.weight") || tensors.exists(LL + "mlp.up.weight") ||
                               tensors.exists(LL + "mlp.gate_up.weight");
            if (!router && !dense) throw std::runtime_error("la capa " + std::to_string(l) + " no trae ni MoE ni MLP");
            arch.moe_layers[l] = router;
            if (router && first_moe < 0) first_moe = int32_t(l);
        }
        if (first_moe < 0) throw std::runtime_error("moe_experts sin ninguna capa con enrutador");
        const std::string LM = prefix + ".layer" + std::to_string(first_moe) + ".";
        arch.moe_shared_gate = tensors.exists(LM + "moe.shared_gate.weight");
        if (const TensorInfo* gate = tensors.get(LM + "mlp.gate.weight")) {
            arch.moe_shared_intermediate = gate->shape[0];
            arch.moe_shared_scratch = gate->shape[0] != config.intermediate_size();
        }
        const std::string router = config.get<std::string>("moe_router", "softmax");
        if (router != "softmax" && router != "sigmoid") throw std::runtime_error("moe_router desconocido: " + router);
        arch.moe_sigmoid = router == "sigmoid";
        arch.moe_route_scale = float(config.get<double>("moe_route_scale", 1.0));
        if (arch.moe_sigmoid && (arch.moe_experts > 256 || !tensors.exists(LM + "moe.router.bias"))) {
            throw std::runtime_error("el enrutador sigmoide pide sesgo (moe.router.bias) y hasta 256 expertos");
        }
    }
    const std::string LA = prefix + ".layer" + std::to_string(
        arch.layer_types.empty() ? size_t(0) : arch.layer_types.find('a')) + ".";
    
    // Attention: fused or separate QKV?
    arch.has_fused_qkv = tensors.exists(LA + "attn.qkv_proj.weight");
    
    // Attention bias
    arch.has_qkv_bias = arch.has_fused_qkv
        ? tensors.exists(LA + "attn.qkv_proj.bias")
        : tensors.exists(LA + "attn.q_proj.bias");
    
    // O projection bias
    arch.has_o_proj_bias = tensors.exists(LA + "attn.o_proj.bias");

    // QK-norm (Qwen3): RMSNorm por-head sobre Q y K antes de RoPE
    arch.use_qk_norm = tensors.exists(LA + "attn.q_norm.weight");
    
    // Qwen4: hyper-connections, sin normas de capa. Lo suyo lo lee Qwen4GraphBuilder::detect,
    // también los nombres de las normas (las de sus mezcladores).
    arch.hc_count = (uint32_t)config.get<int64_t>("hc_count", 0);
    arch.lin_gate_sigmoid = config.get<std::string>("linear_output_gate", "silu") == "sigmoid";
    if (arch.has_hc()) Qwen4GraphBuilder::detect(tensors, prefix, config, arch);

    // Norm names
    if (arch.has_hc()) {
        // Ya puestos.
    } else if (tensors.exists(L0 + "ln_attn_in.weight")) {
        arch.pre_attn_norm = "ln_attn_in";
        arch.post_attn_norm = tensors.exists(L0 + "ln_attn_post.weight")
            ? "ln_attn_post" : "ln_attn_out";
    } else if (tensors.exists(L0 + "ln1.weight")) {
        arch.pre_attn_norm = "ln1";
        arch.post_attn_norm = "ln2";
    } else {
        throw std::runtime_error("Cannot detect norm names for: " + prefix);
    }
    
    // Norm bias (LayerNorm vs RMSNorm)
    arch.norm_has_bias = tensors.exists(L0 + arch.pre_attn_norm + ".bias");
    
    // MLP structure
    if (tensors.exists(L0 + "mlp.gate.weight")) {
        arch.has_gate = true;
        arch.mlp_gate_name = "gate";
        arch.mlp_up_name = "up";
        arch.mlp_down_name = "down";
    } else if (tensors.exists(L0 + "mlp.gate_up.weight")) {
        arch.has_fused_gate_up = true;
        arch.has_gate = true;  // Fused gate_up IS gated
        arch.mlp_gate_name = "gate_up";
        arch.mlp_up_name = "";
        arch.mlp_down_name = "down";
    } else if (tensors.exists(L0 + "mlp.fc1.weight")) {
        arch.has_gate = false;
        arch.mlp_up_name = "fc1";
        arch.mlp_down_name = "fc2";
    } else {
        throw std::runtime_error("Cannot detect MLP structure for: " + prefix);
    }
    
    // MLP bias
    if (arch.has_fused_gate_up) {
        arch.has_mlp_bias = tensors.exists(L0 + "mlp.gate_up.bias");
    } else if (arch.has_gate) {
        arch.has_mlp_bias = tensors.exists(L0 + "mlp.gate.bias");
    } else {
        arch.has_mlp_bias = tensors.exists(L0 + "mlp.fc1.bias");
    }
    
    // Global tensors - embedding
    if (tensors.exists(prefix + ".token_embedding.weight")) {
        arch.embedding_name = "token_embedding.weight";
    } else if (tensors.exists(prefix + ".embed_tokens.weight")) {
        arch.embedding_name = "embed_tokens.weight";
    }
    
    // Global tensors - final norm (weight)
    if (tensors.exists(prefix + ".final_norm.weight")) {
        arch.final_norm_name = "final_norm.weight";
    } else if (tensors.exists(prefix + ".norm.weight")) {
        arch.final_norm_name = "norm.weight";
    }
    
    // Global tensors - final norm (bias) — DETECTADO, no inventado
    // Derivar nombre de bias del nombre de weight
    if (!arch.final_norm_name.empty()) {
        std::string bias_name = arch.final_norm_name;
        // "final_norm.weight" → "final_norm.bias", "norm.weight" → "norm.bias"
        auto pos = bias_name.rfind(".weight");
        if (pos != std::string::npos) {
            bias_name.replace(pos, 7, ".bias");
        }
        if (tensors.exists(prefix + "." + bias_name)) {
            arch.final_norm_bias = bias_name;
        }
        // else: stays empty → no bias
    }
    
    // Global tensors - lm_head
    if (tensors.exists(prefix + ".lm_head.weight")) {
        arch.lm_head_name = "lm_head.weight";
        arch.head_lora = tensors.exists(head_lora_up(prefix));
    }
    
    // Auto-detect compute dtype from first weight found
    {
        std::string test_weight = L0 + arch.pre_attn_norm + ".weight";
        auto* t = tensors.get(test_weight);
        if (t) {
            arch.compute_dtype = t->dtype;
        }
    }
    
    // ====== PHASE 2: Enrich from ModelConfig (semantics) ======
    
    // Activation: check config, fallback to structural default
    if (config.has("mlp_activation")) {
        arch.activation = parse_activation(
            config.get<std::string>("mlp_activation", "silu")
        );
    } else if (config.has("hidden_act")) {
        // HuggingFace naming convention
        arch.activation = parse_activation(
            config.get<std::string>("hidden_act", "silu")
        );
    } else {
        // Structural default: gated → SiLU, non-gated → GELU
        arch.activation = arch.has_gate ? ActivationType::SILU : ActivationType::GELU;
    }
    
    // RoPE type
    arch.rope_type = parse_rope_type(
        config.get<std::string>("rope_type", "default")
    );
    arch.rope_theta = config.get<float>("rope_theta", 10000.0f);
    arch.rope_scaling_factor = config.get<float>("rope_scaling_factor", 1.0f);
    arch.partial_rotary_factor = config.get<float>("partial_rotary_factor", 1.0f);
    
    // Config "dtype" describes the ORIGINAL model precision (before quantization).
    // Actual compute dtype comes from the real tensors loaded in GPU.
    // Detected dtype (from norm weights) takes priority because:
    //   - Quantized weights (HQ4.1/HQ5.1) dequantize to FP16
    //   - Norm weights are stored in compute precision (FP16)
    //   - Config saying "bf16" just means the source model was BF16
    // Only use config dtype if we couldn't detect from tensors.
    if (arch.compute_dtype == 0 && config.has("dtype")) {
        std::string dtype_str = config.get<std::string>("dtype", "");
        if (dtype_str == "bf16") arch.compute_dtype = dtype::BF16();
        else if (dtype_str == "fp32") arch.compute_dtype = dtype::FP32();
        else if (dtype_str == "fp16") arch.compute_dtype = dtype::FP16();
    }
    
    return arch;
}

} // namespace helios
