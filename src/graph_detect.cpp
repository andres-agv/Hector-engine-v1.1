// src/graph_detect.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: detección de la arquitectura
// ============================================================================
// Lee los tensores cargados y la configuración del modelo y rellena el ArchDescriptor.

#include "graph_builder.hpp"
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

ArchDescriptor GraphBuilder::detect_architecture(
    const Engine& engine,
    const std::string& prefix,
    const ModelConfig& config,
    uint32_t known_layers
) const {
    ArchDescriptor arch;
    arch.prefix = prefix;
    
    // ====== PHASE 1: Detect from tensors (ground truth) ======
    
    // Count layers
    for (uint32_t i = 0; i < 256; i++) {
        std::string test = prefix + ".layer" + std::to_string(i) + ".";
        bool found = false;
        for (const auto& name : engine.tensors().names()) {
            if (name.find(test) == 0) {
                found = true;
                break;
            }
        }
        if (!found) {
            arch.num_layers = i;
            break;
        }
    }
    
    if (arch.num_layers == 0) {
        throw std::runtime_error("No layers found for prefix: " + prefix);
    }
    if (known_layers) arch.num_layers = known_layers;
    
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
        // Qué capas llevan MoE. Densa es la que trae su MLP y no enrutador (las primeras de MiniCPM5); en
        // Qwen, ninguna. Con el modelo repartido en dos GPUs la arquitectura se detecta en la principal, que
        // solo tiene sus capas: una capa sin nada cargado es de la otra tarjeta y se toma por MoE. Mirar solo
        // el enrutador las daba por densas y se saltaba sus expertos (el 35B en dos GPUs decía basura).
        arch.moe_layers.assign(arch.num_layers, false);
        int32_t first_moe = -1;
        for (uint32_t l = 0; l < arch.num_layers; ++l) {
            const std::string LL = prefix + ".layer" + std::to_string(l) + ".";
            const bool router = engine.tensors().exists(LL + "moe.router.weight");
            const bool dense = engine.tensors().exists(LL + "mlp.gate.weight") || engine.tensors().exists(LL + "mlp.up.weight");
            arch.moe_layers[l] = router || !dense;
            if (router && first_moe < 0) first_moe = int32_t(l);
        }
        if (first_moe < 0) throw std::runtime_error("moe_experts sin ninguna capa con enrutador");
        const std::string LM = prefix + ".layer" + std::to_string(first_moe) + ".";
        arch.moe_shared_gate = engine.tensors().exists(LM + "moe.shared_gate.weight");
        if (const TensorInfo* gate = engine.tensors().get(LM + "mlp.gate.weight")) {
            arch.moe_shared_intermediate = gate->shape[0];
            arch.moe_shared_scratch = gate->shape[0] != config.intermediate_size();
        }
        const std::string router = config.get<std::string>("moe_router", "softmax");
        if (router != "softmax" && router != "sigmoid") throw std::runtime_error("moe_router desconocido: " + router);
        arch.moe_sigmoid = router == "sigmoid";
        arch.moe_route_scale = float(config.get<double>("moe_route_scale", 1.0));
        if (arch.moe_sigmoid && (arch.moe_experts > 256 || !engine.tensors().exists(LM + "moe.router.bias"))) {
            throw std::runtime_error("el enrutador sigmoide pide sesgo (moe.router.bias) y hasta 256 expertos");
        }
    }
    const std::string LA = prefix + ".layer" + std::to_string(
        arch.layer_types.empty() ? size_t(0) : arch.layer_types.find('a')) + ".";
    
    // Attention: fused or separate QKV?
    arch.has_fused_qkv = engine.tensors().exists(LA + "attn.qkv_proj.weight");
    
    // Attention bias
    arch.has_qkv_bias = arch.has_fused_qkv
        ? engine.tensors().exists(LA + "attn.qkv_proj.bias")
        : engine.tensors().exists(LA + "attn.q_proj.bias");
    
    // O projection bias
    arch.has_o_proj_bias = engine.tensors().exists(LA + "attn.o_proj.bias");

    // QK-norm (Qwen3): RMSNorm por-head sobre Q y K antes de RoPE
    arch.use_qk_norm = engine.tensors().exists(LA + "attn.q_norm.weight");
    
    // Qwen4: hyper-connections, sin normas de capa. Lo suyo lo lee Qwen4GraphBuilder::detect,
    // también los nombres de las normas (las de sus mezcladores).
    arch.hc_count = (uint32_t)config.get<int64_t>("hc_count", 0);
    arch.lin_gate_sigmoid = config.get<std::string>("linear_output_gate", "silu") == "sigmoid";
    if (arch.has_hc()) Qwen4GraphBuilder::detect(engine, prefix, config, arch);

    // Norm names
    if (arch.has_hc()) {
        // Ya puestos.
    } else if (engine.tensors().exists(L0 + "ln_attn_in.weight")) {
        arch.pre_attn_norm = "ln_attn_in";
        arch.post_attn_norm = engine.tensors().exists(L0 + "ln_attn_post.weight")
            ? "ln_attn_post" : "ln_attn_out";
    } else if (engine.tensors().exists(L0 + "ln1.weight")) {
        arch.pre_attn_norm = "ln1";
        arch.post_attn_norm = "ln2";
    } else {
        throw std::runtime_error("Cannot detect norm names for: " + prefix);
    }
    
    // Norm bias (LayerNorm vs RMSNorm)
    arch.norm_has_bias = engine.tensors().exists(L0 + arch.pre_attn_norm + ".bias");
    
    // MLP structure
    if (engine.tensors().exists(L0 + "mlp.gate.weight")) {
        arch.has_gate = true;
        arch.mlp_gate_name = "gate";
        arch.mlp_up_name = "up";
        arch.mlp_down_name = "down";
    } else if (engine.tensors().exists(L0 + "mlp.gate_up.weight")) {
        arch.has_fused_gate_up = true;
        arch.has_gate = true;  // Fused gate_up IS gated
        arch.mlp_gate_name = "gate_up";
        arch.mlp_up_name = "";
        arch.mlp_down_name = "down";
    } else if (engine.tensors().exists(L0 + "mlp.fc1.weight")) {
        arch.has_gate = false;
        arch.mlp_up_name = "fc1";
        arch.mlp_down_name = "fc2";
    } else {
        throw std::runtime_error("Cannot detect MLP structure for: " + prefix);
    }
    
    // MLP bias
    if (arch.has_fused_gate_up) {
        arch.has_mlp_bias = engine.tensors().exists(L0 + "mlp.gate_up.bias");
    } else if (arch.has_gate) {
        arch.has_mlp_bias = engine.tensors().exists(L0 + "mlp.gate.bias");
    } else {
        arch.has_mlp_bias = engine.tensors().exists(L0 + "mlp.fc1.bias");
    }
    
    // Global tensors - embedding
    if (engine.tensors().exists(prefix + ".token_embedding.weight")) {
        arch.embedding_name = "token_embedding.weight";
    } else if (engine.tensors().exists(prefix + ".embed_tokens.weight")) {
        arch.embedding_name = "embed_tokens.weight";
    }
    
    // Global tensors - final norm (weight)
    if (engine.tensors().exists(prefix + ".final_norm.weight")) {
        arch.final_norm_name = "final_norm.weight";
    } else if (engine.tensors().exists(prefix + ".norm.weight")) {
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
        if (engine.tensors().exists(prefix + "." + bias_name)) {
            arch.final_norm_bias = bias_name;
        }
        // else: stays empty → no bias
    }
    
    // Global tensors - lm_head
    if (engine.tensors().exists(prefix + ".lm_head.weight")) {
        arch.lm_head_name = "lm_head.weight";
    }
    
    // Auto-detect compute dtype from first weight found
    {
        std::string test_weight = L0 + arch.pre_attn_norm + ".weight";
        auto* t = engine.tensors().get(test_weight);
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
