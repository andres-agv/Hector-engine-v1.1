// src/graph_builder.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder Implementation
// ============================================================================
//
// REGLA DE ORO: No inventar nombres. Detectar desde tensores reales.
// REGLA DE PLATA: Un solo path. Si hay variante, parametrizar, no duplicar.
//
// Data flow genérico (por capa):
//
//   hidden → pre_norm → normed
//   normed → QKV projection (separado o fusionado) → +bias?
//   Q, K → RoPE (tipo desde config)
//   [cached: update KV cache]
//   Q, K, V → Attention [cached: usa K/V de cache] → attn_out
//   attn_out → o_proj → attn_proj
//   hidden + attn_proj → residual
//   residual → post_norm → normed2
//   normed2 → MLP (gated/fused_gate/simple) → mlp_out
//   residual + mlp_out → hidden (next layer)
//

#include "graph_builder.hpp"
#include "gemma4_ple.hpp"
#include "../kernels/kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <sstream>
#include <iostream>

namespace helios {

// Sequence splits per head for the experimental decode; bounds the workspace
// independently of context length.
constexpr uint32_t kFlashDecodeSplits = 64;

// ============================================================================
// NAMING HELPERS
// ============================================================================

std::string GraphBuilder::W(const ArchDescriptor& arch, uint32_t layer,
                             const std::string& component) const {
    return arch.prefix + ".layer" + std::to_string(layer) + "." + component;
}

std::string GraphBuilder::WG(const ArchDescriptor& arch, const std::string& name) const {
    return arch.prefix + "." + name;
}

std::string GraphBuilder::S(const std::string& name) {
    return "_s." + name;
}

std::string GraphBuilder::G4(uint32_t layer, const std::string& name) {
    return "_s.g4.layer" + std::to_string(layer) + "." + name;
}

// ============================================================================
// ACTIVATION DISPATCH (polimórfico)
// ============================================================================

void GraphBuilder::add_activation(
    CommandBuffer& cb,
    const std::string& dst,
    const std::string& src,
    ActivationType type
) {
    switch (type) {
        case ActivationType::SILU:
            cb.add_silu(dst, src);
            break;
        case ActivationType::GELU:
        case ActivationType::GELU_NEW:
            cb.add_gelu(dst, src);
            break;
        case ActivationType::RELU:
            // TODO: add_relu cuando tengamos el kernel
            cb.add_silu(dst, src);  // Fallback temporal
            break;
    }
}

// Fused activation × mul: act(gate) * up → dst (single kernel)
void GraphBuilder::add_gated_activation(
    CommandBuffer& cb,
    const std::string& dst,
    const std::string& gate,
    const std::string& up,
    ActivationType type
) {
    OpTypeID fused_op;
    switch (type) {
        case ActivationType::SILU:
            fused_op = op_id("silu_mul");
            break;
        case ActivationType::GELU:
        case ActivationType::GELU_NEW:
            fused_op = op_id("gelu_mul");
            break;
        default:
            // Fallback to unfused
            add_activation(cb, dst, gate, type);
            cb.add_mul(dst, dst, up);
            return;
    }
    cb.add_op(fused_op, dst).in({gate, up});
}

// ============================================================================
// ARCHITECTURE DETECTION
// ============================================================================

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
    
    // Qwen4: hyper-connections, sin normas de capa. Lo que las sustituye se lee aquí.
    arch.hc_count = (uint32_t)config.get<int64_t>("hc_count", 0);
    arch.lin_gate_sigmoid = config.get<std::string>("linear_output_gate", "silu") == "sigmoid";
    if (arch.has_hc()) detect_qwen4(engine, prefix, config, arch);

    // Norm names
    if (arch.has_hc()) {
        // Las normas de cada bloque van dentro de sus mezcladores (hc_attn, hc_mlp).
        arch.pre_attn_norm = "hc_attn.norm";
        arch.post_attn_norm = "hc_mlp.norm";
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

// ============================================================================
// SCRATCH ALLOCATION
// ============================================================================

void GraphBuilder::allocate_scratch(
    Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t max_batch,
    uint32_t max_seq
) {
    if (scratch_allocated_) {
        free_scratch(engine);
    }
    
    alloc_batch_ = max_batch;
    alloc_seq_ = max_seq;
    
    uint32_t B = max_batch;
    uint32_t L = max_seq;
    uint32_t D = config.hidden_size();
    uint32_t I = config.intermediate_size();
    uint32_t V = config.vocab_size();
    uint32_t H = config.num_attention_heads();
    uint32_t KVH = config.num_key_value_heads();
    uint32_t HD = config.head_dim();
    
    // Use model's compute dtype for scratch (not hardcoded FP16)
    DTypeID scratch_dtype = arch.compute_dtype;
    if (scratch_dtype == 0) scratch_dtype = dtype::FP16();  // Safe fallback
    
    auto alloc = [&](const std::string& name, std::vector<uint32_t> shape) {
        std::string full = S(name);
        engine.tensors().allocate_and_register(full, shape, scratch_dtype);
        scratch_names_.push_back(full);
    };
    
    // Hidden states
    alloc("hidden",   {B, L, D});
    alloc("normed",   {B, L, D});
    alloc("residual", {B, L, D});
    
    // Attention
    alloc("q", {B, L, H * HD});
    alloc("k", {B, L, KVH * HD});
    alloc("v", {B, L, KVH * HD});
    alloc("attn_out",  {B, L, H * HD});
    alloc("attn_proj", {B, L, D});
    if (engine.config().use_flash_decode && B == 1) {
        const auto count = static_cast<uint32_t>(kernels::attention_flash_decode_workspace_bytes(
            H, HD, kFlashDecodeSplits) / sizeof(float));
        engine.tensors().allocate_and_register(S("flash_partials"), {count}, dtype::FP32());
        scratch_names_.push_back(S("flash_partials"));
    }
    flash_decode_ = engine.config().use_flash_decode && B == 1;
    flash_decode_min_seq_ = engine.config().flash_decode_min_seq;
    
    // Fused QKV buffer (for architectures with fused qkv_proj)
    if (arch.has_fused_qkv) {
        alloc("qkv_fused", {B, L, H * HD + 2 * KVH * HD});
    }
    
    // Qwen3.5: la consulta doble y su puerta, y lo que mueve la capa lineal.
    if (arch.attn_output_gate) {
        alloc("q_doubled", {B, L, 2 * H * HD});
        alloc("attn_gate", {B, L, H * HD});
    }
    if (arch.has_linear()) {
        const uint32_t VD = arch.lin_value_heads * arch.lin_value_dim;
        alloc("lin_qkv",   {B, L, arch.lin_channels()});
        alloc("lin_mixed", {B, L, arch.lin_channels()});
        alloc("lin_z",     {B, L, VD});
        alloc("lin_a",     {B, L, arch.lin_value_heads});
        alloc("lin_b",     {B, L, arch.lin_value_heads});
        alloc("lin_out",   {B, L, VD});
    }
    if (arch.rope_axes3) {
        // Rango 2: no sigue la forma activa del lote; la sesión escribe las filas que tocan.
        engine.tensors().allocate_and_register(S("rope3"), {L, 3}, dtype::INT32());
        scratch_names_.push_back(S("rope3"));
    }
    if (arch.has_moe()) {
        const uint32_t E = arch.moe_experts, K = arch.moe_top_k, I = arch.moe_intermediate;
        const uint32_t P = (I + 255) / 256 * 256;      // columnas físicas de down si va en HQ44
        const auto other = [&](const std::string& name, const std::vector<uint32_t>& shape, DTypeID type) {
            engine.tensors().allocate_and_register(S(name), shape, type);
            scratch_names_.push_back(S(name));
        };
        other("moe_router", {B, L, D}, dtype::FP32());
        other("moe_logits", {B, L, E}, dtype::FP32());
        other("moe_indices", {B, L, K}, dtype::INT32());
        other("moe_weights", {B, L, K}, dtype::FP32());
        alloc("moe_out", {B, L, D});
        // Rango 2: un token de decode, no siguen la forma activa del lote.
        other("moe_gate_up", {K, 2 * I}, dtype::FP16());
        other("moe_hidden", {K, P}, dtype::FP16());
        other("moe_rows", {K, D}, dtype::FP16());
        // moe_route multiplica por una escala por experto que Qwen no tiene: unos.
        other("moe_ones", {E}, dtype::FP16());
        const std::vector<uint16_t> ones(E, 0x3C00);
        if (cudaMemcpy(engine.tensors().get(S("moe_ones"))->ptr, ones.data(), E * sizeof(uint16_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("GraphBuilder: no pude inicializar la escala del MoE");
        }
    }

    if (arch.has_hc()) allocate_qwen4_scratch(engine, arch, B, L);

    // MLP
    alloc("gate",     {B, L, I});
    alloc("up",       {B, L, I});
    alloc("gate_act", {B, L, I});
    alloc("mlp_h",    {B, L, I});
    alloc("mlp_out",  {B, L, D});
    
    // Fused gate_up buffer
    if (arch.has_fused_gate_up) {
        alloc("gate_up_fused", {B, L, 2 * I});
    }
    
    // Output
    // Solo UNA fila: desde que el lm_head calcula únicamente la última
    // posición (row_offset), las demás filas nunca se escriben ni se leen.
    // Con vocab 152k y prefill de 512 eran 155 MB de VRAM tirados.
    alloc("logits", {B, 1, V});
    
    scratch_allocated_ = true;
}

void GraphBuilder::allocate_gemma4_scratch(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t max_batch,
    uint32_t max_seq
) {
    if (scratch_allocated_) free_scratch(engine);
    if (config.arch() != "gemma4" || gemma.layers.size() != arch.num_layers ||
        arch.num_layers != config.num_hidden_layers()) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4/GM4X contract");
    }
    // Gemma 4 «unified» (12B/31B) no lleva Per-Layer Embeddings: su
    // hidden_size_per_layer_input es 0 y el GM4X trae el flag PLE apagado.
    // Para las E-series el flag viene encendido y el check es el de siempre.
    const bool has_ple = gemma.has_flag(GEMMA4_EXT_FLAG_PLE);
    if (max_batch == 0 || max_seq == 0 || config.hidden_size() == 0 ||
        (has_ple && gemma.ple_hidden_size == 0)) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 scratch dimensions");
    }

    alloc_batch_ = max_batch;
    alloc_seq_ = max_seq;
    const uint32_t B = max_batch;
    const uint32_t L = max_seq;
    const uint32_t D = config.hidden_size();
    const uint32_t H = config.num_attention_heads();
    const uint32_t KVH = config.num_key_value_heads();
    const uint32_t V = config.vocab_size();
    const uint32_t P = gemma.ple_hidden_size;
    const uint32_t PW = P * arch.num_layers;

    uint32_t max_hd = 0;
    uint32_t max_intermediate = 0;
    for (const Gemma4LayerConfig& layer : gemma.layers) {
        max_hd = std::max(max_hd, layer.head_dim);
        max_intermediate = std::max(max_intermediate, layer.intermediate_size);
    }
    if (max_hd == 0 || max_intermediate == 0) {
        throw std::invalid_argument("GraphBuilder: zero-sized GM4X layer");
    }

    auto alloc = [&](const std::string& name, const std::vector<uint32_t>& shape) {
        engine.tensors().allocate_and_register(name, shape, dtype::FP16());
        scratch_names_.push_back(name);
    };
    auto view = [&](const std::string& name, const std::string& backing,
                    const std::vector<uint32_t>& shape) {
        engine.tensors().register_external(
            name, engine.tensors().at(backing).ptr, shape, dtype::FP16());
        scratch_view_names_.push_back(name);
    };

    alloc(S("hidden"), {B, L, D});
    alloc(S("normed"), {B, L, D});
    alloc(S("attn_proj"), {B, L, D});
    alloc(S("mlp_out"), {B, L, D});
    alloc(S("g4.ple_projected"), {B, L, D});

    alloc(S("g4.q_backing"), {B, L, H * max_hd});
    alloc(S("g4.k_backing"), {B, L, KVH * max_hd});
    alloc(S("g4.v_backing"), {B, L, KVH * max_hd});
    alloc(S("g4.attn_out_backing"), {B, L, H * max_hd});
    if (engine.config().use_split_attention && B == 1 && H == 16) {
        const auto count = static_cast<uint32_t>(
            kernels::attention_cached_split_workspace_bytes(B, H) / sizeof(float));
        engine.tensors().allocate_and_register(S("g4.attn_partials"), {count}, dtype::FP32());
        scratch_names_.push_back(S("g4.attn_partials"));
    }
    if (engine.config().use_flash_decode && B == 1) {
        const auto count = static_cast<uint32_t>(kernels::attention_flash_decode_workspace_bytes(
            H, max_hd, kFlashDecodeSplits) / sizeof(float));
        engine.tensors().allocate_and_register(S("g4.flash_partials"), {count}, dtype::FP32());
        scratch_names_.push_back(S("g4.flash_partials"));
    }
    alloc(S("g4.gate_backing"), {B, L, max_intermediate});
    alloc(S("g4.up_backing"), {B, L, max_intermediate});
    alloc(S("g4.mlp_h_backing"), {B, L, max_intermediate});

    if (gemma.has_flag(GEMMA4_EXT_FLAG_MOE)) {
        // Con la bandera y sin dimensiones, la cola correria con top-k 0.
        if (gemma.moe_experts == 0 || gemma.moe_top_k == 0 ||
            gemma.moe_top_k > gemma.moe_experts ||
            gemma.moe_intermediate_size == 0) {
            throw std::invalid_argument("GraphBuilder: invalid Gemma 4 MoE dimensions");
        }
        const uint32_t K = gemma.moe_top_k;
        engine.tensors().allocate_and_register(S("g4.moe_router"), {B, L, D}, dtype::FP32());
        scratch_names_.push_back(S("g4.moe_router"));
        engine.tensors().allocate_and_register(S("g4.moe_logits"), {B, L, gemma.moe_experts}, dtype::FP32());
        scratch_names_.push_back(S("g4.moe_logits"));
        alloc(S("g4.moe_out"), {B, L, D});
        engine.tensors().allocate_and_register(S("g4.moe_indices"), {B, L, K}, dtype::INT32());
        scratch_names_.push_back(S("g4.moe_indices"));
        engine.tensors().allocate_and_register(S("g4.moe_weights"), {B, L, K}, dtype::FP32());
        scratch_names_.push_back(S("g4.moe_weights"));

        // Rango 2: un token de decode, no siguen la forma activa del lote.
        const uint32_t I = gemma.moe_intermediate_size;
        const uint32_t P = (I + 255) / 256 * 256;
        auto alloc_fixed = [&](const std::string& name, const std::vector<uint32_t>& shape) {
            engine.tensors().allocate_and_register(name, shape, dtype::FP16());
            scratch_names_.push_back(name);
        };
        alloc_fixed(S("g4.moe_gate_up"), {K, 2 * I});
        alloc_fixed(S("g4.moe_hidden"), {K, P});
        alloc_fixed(S("g4.moe_rows"), {K, D});

        uint32_t shared_cols = 0;
        for (const Gemma4LayerConfig& layer : gemma.layers) {
            shared_cols = std::max(shared_cols, layer.moe_shared_down.physical_cols);
        }
        if (shared_cols != 0) alloc(S("g4.mlp_h_padded"), {B, L, shared_cols});
    }

    if (has_ple) {
        alloc(S("g4.ple"), {B, L, PW});
        alloc(S("g4.ple_context"), {B, L, PW});
        alloc(S("g4.ple_segment"), {B, L, P});
        alloc(S("g4.ple_gate"), {B, L, P});
    }
    alloc(S("logits"), {B, 1, V});

    for (uint32_t i = 0; i < arch.num_layers; ++i) {
        const uint32_t HD = gemma.layers[i].head_dim;
        const uint32_t I = gemma.layers[i].intermediate_size;
        // Los KV heads son POR CAPA en Gemma 4 «unified» (1 en las globales,
        // 8 en las deslizantes).  La vista tiene que describir lo que k_proj
        // produce de verdad, no el maximo global, o el tensor declara mas
        // columnas de las que se escriben y la atencion lee basura.
        const uint32_t LKVH = gemma.layers[i].kv_heads_or(KVH);
        view(G4(i, "q"), S("g4.q_backing"), {B, L, H * HD});
        view(G4(i, "k"), S("g4.k_backing"), {B, L, LKVH * HD});
        view(G4(i, "v"), S("g4.v_backing"), {B, L, LKVH * HD});
        view(G4(i, "attn_out"), S("g4.attn_out_backing"), {B, L, H * HD});
        view(G4(i, "gate"), S("g4.gate_backing"), {B, L, I});
        view(G4(i, "up"), S("g4.up_backing"), {B, L, I});
        view(G4(i, "mlp_h"), S("g4.mlp_h_backing"), {B, L, I});
    }

    // Pesos q|k|v y gate|up fusionados por el cargador (HELIOS_FUSE_QKV). El GEMV
    // escribe [filas, q+k+v]; en decode, con una fila, q/k/v son trozos fijos de
    // esa salida (vistas *_dec) y no hay que mover punteros, que con el CUDA Graph
    // y las vistas de Gemma 4 no se podria deshacer. En prefill se copia a q/k/v.
    uint32_t qkv_width = 0, gate_up_width = 0;
    for (uint32_t i = 0; i < arch.num_layers; ++i) {
        const Gemma4LayerConfig& layer = gemma.layers[i];
        const uint32_t kv = layer.kv_heads_or(KVH) * layer.head_dim;
        if (engine.tensors().exists(W(arch, i, "attn.qkv_proj.weight")))
            qkv_width = std::max(qkv_width, H * layer.head_dim + 2 * kv);
        if (engine.tensors().exists(W(arch, i, "mlp.gate_up.weight")))
            gate_up_width = std::max(gate_up_width, 2 * layer.intermediate_size);
    }
    auto view_at = [&](const std::string& name, const std::string& backing, uint32_t offset,
                       const std::vector<uint32_t>& shape) {
        engine.tensors().register_external(
            name, static_cast<half*>(engine.tensors().at(backing).ptr) + offset, shape, dtype::FP16());
        scratch_view_names_.push_back(name);
    };
    g4_fused_qkv_.assign(arch.num_layers, 0);
    g4_fused_gate_up_.assign(arch.num_layers, 0);
    if (qkv_width) alloc(S("g4.qkv_backing"), {B, L, qkv_width});
    if (gate_up_width) alloc(S("g4.gate_up_backing"), {B, L, gate_up_width});
    for (uint32_t i = 0; i < arch.num_layers; ++i) {
        const Gemma4LayerConfig& layer = gemma.layers[i];
        const uint32_t q = H * layer.head_dim, kv = layer.kv_heads_or(KVH) * layer.head_dim;
        if (engine.tensors().exists(W(arch, i, "attn.qkv_proj.weight"))) {
            g4_fused_qkv_[i] = 1;
            view(G4(i, "qkv"), S("g4.qkv_backing"), {B, L, q + 2 * kv});
            view_at(G4(i, "q_dec"), S("g4.qkv_backing"), 0, {B, L, q});
            view_at(G4(i, "k_dec"), S("g4.qkv_backing"), q, {B, L, kv});
            view_at(G4(i, "v_dec"), S("g4.qkv_backing"), q + kv, {B, L, kv});
        }
        if (engine.tensors().exists(W(arch, i, "mlp.gate_up.weight"))) {
            g4_fused_gate_up_[i] = 1;
            const uint32_t I = layer.intermediate_size;
            view(G4(i, "gate_up"), S("g4.gate_up_backing"), {B, L, 2 * I});
            view_at(G4(i, "gate_dec"), S("g4.gate_up_backing"), 0, {B, L, I});
            view_at(G4(i, "up_dec"), S("g4.gate_up_backing"), I, {B, L, I});
        }
    }
    scratch_allocated_ = true;
}

void GraphBuilder::free_scratch(Engine& engine) {
    flash_decode_ = false;
    for (const auto& name : scratch_view_names_) {
        if (engine.tensors().exists(name)) engine.tensors().remove(name);
    }
    scratch_view_names_.clear();
    for (const auto& name : scratch_names_) {
        if (engine.tensors().exists(name)) {
            engine.tensors().remove(name);
        }
    }
    scratch_names_.clear();
    g4_fused_qkv_.clear();
    g4_fused_gate_up_.clear();
    scratch_allocated_ = false;
    alloc_batch_ = 0;
    alloc_seq_ = 0;
}

CommandBuffer GraphBuilder::build_gemma4_input(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_gemma4_scratch() first");
    }
    if (batch_size == 0 || seq_len == 0 || batch_size > alloc_batch_ ||
        seq_len > alloc_seq_) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 input shape");
    }
    const TensorInfo* tokens = engine.tensors().get(input_tokens);
    if (!tokens || tokens->shape.empty() || tokens->shape[0] != batch_size ||
        (tokens->shape.size() > 1 ? tokens->shape[1] : 1) != seq_len) {
        throw std::invalid_argument("GraphBuilder: Gemma 4 token shape mismatch");
    }
    set_active_scratch_shape(engine, batch_size, seq_len);

    CommandBuffer cb;
    cb.reserve(10);
    cb.add_embedding(S("hidden"), input_tokens, WG(arch, arch.embedding_name));
    cb.add_scale(S("hidden"), S("hidden"),
                 std::sqrt(static_cast<float>(config.hidden_size())));

    // Sin PLE (Gemma 4 «unified») la entrada es solo embedding + escala.
    if (gemma.has_flag(GEMMA4_EXT_FLAG_PLE)) {
        Gemma4PlePreparationNames names;
        names.input_tokens = input_tokens;
        names.main_embeddings = S("hidden");
        names.ple = S("g4.ple");
        names.context = S("g4.ple_context");
        append_gemma4_ple_preparation(cb, config, gemma, names);
    }
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_multimodal_input(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    const Gemma4MultimodalInputNames& names,
    uint32_t batch_size,
    uint32_t seq_len
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_gemma4_scratch() first");
    }
    if (batch_size != 1 || seq_len == 0 || seq_len > alloc_seq_) {
        throw std::invalid_argument(
            "GraphBuilder: Gemma 4 V5 supports one multimodal sequence");
    }

    const TensorInfo* embedding_tokens = engine.tensors().get(names.embedding_tokens);
    const TensorInfo* ple_tokens = engine.tensors().get(names.ple_identity_tokens);
    const TensorInfo* image_embeddings = engine.tensors().get(names.image_embeddings);
    const TensorInfo* image_positions = engine.tensors().get(names.image_positions);
    auto valid_tokens = [&](const TensorInfo* tensor) {
        return tensor && tensor->dtype == dtype::INT32() &&
               tensor->shape.size() == 2 && tensor->shape[0] == batch_size &&
               tensor->shape[1] == seq_len;
    };
    if (!valid_tokens(embedding_tokens) || !valid_tokens(ple_tokens)) {
        throw std::invalid_argument(
            "GraphBuilder: Gemma 4 multimodal token shape/dtype mismatch");
    }
    if (!image_embeddings || image_embeddings->dtype != dtype::FP16() ||
        image_embeddings->shape.size() != 2 ||
        image_embeddings->shape[0] == 0 ||
        image_embeddings->shape[1] != config.hidden_size() ||
        !image_positions || image_positions->dtype != dtype::INT32() ||
        image_positions->shape.size() != 1 ||
        image_positions->shape[0] != image_embeddings->shape[0] ||
        image_positions->shape[0] > seq_len) {
        throw std::invalid_argument(
            "GraphBuilder: Gemma 4 visual embedding contract mismatch");
    }
    set_active_scratch_shape(engine, batch_size, seq_len);

    CommandBuffer cb;
    cb.reserve(11);
    cb.add_embedding(S("hidden"), names.embedding_tokens,
                     WG(arch, arch.embedding_name));
    cb.add_scale(S("hidden"), S("hidden"),
                 std::sqrt(static_cast<float>(config.hidden_size())));
    cb.add_scatter_rows(S("hidden"), names.image_embeddings,
                        names.image_positions);

    // Idem en la ruta multimodal: sin PLE no hay preparacion que hacer.
    if (gemma.has_flag(GEMMA4_EXT_FLAG_PLE)) {
        Gemma4PlePreparationNames ple_names;
        ple_names.input_tokens = names.ple_identity_tokens;
        ple_names.main_embeddings = S("hidden");
        ple_names.ple = S("g4.ple");
        ple_names.context = S("g4.ple_context");
        append_gemma4_ple_preparation(cb, config, gemma, ple_names);
    }
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_single_layer(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_gemma4_scratch() first");
    }
    if (layer_idx >= gemma.layers.size() || batch_size == 0 || seq_len == 0 ||
        batch_size > alloc_batch_ || seq_len > alloc_seq_) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 layer request");
    }
    if (gemma.num_kv_shared_layers > config.num_hidden_layers()) {
        throw std::invalid_argument("GraphBuilder: invalid shared-KV layer count");
    }
    const uint32_t first_shared = config.num_hidden_layers() -
                                  gemma.num_kv_shared_layers;
    if (layer_idx >= first_shared) {
        throw std::invalid_argument(
            "GraphBuilder: shared-KV Gemma 4 layers belong to Phase 6");
    }

    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    set_active_scratch_shape(engine, batch_size, seq_len);

    const uint32_t H = config.num_attention_heads();
    // «unified» trae los KV heads por capa; los HNF anteriores traen 0 y se
    // sigue usando el valor global, asi que esto es no-op para E2B/E4B.
    const uint32_t KVH = layer.kv_heads_or(config.num_key_value_heads());
    const uint32_t HD = layer.head_dim;
    const std::string attn_out = G4(layer_idx, "attn_out");
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };

    CommandBuffer cb;
    cb.reserve(32);
    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_attn_in.weight"),
                   config.rms_norm_eps());
    const Gemma4Qkv proj = append_gemma4_qkv(cb, config, gemma, arch, layer_idx,
                                             batch_size, seq_len, true);
    const std::string& q = proj.q;
    const std::string& k = proj.k;
    const std::string& v = proj.v;

    cb.add_rmsnorm(q, q, W(arch, layer_idx, "attn.q_norm.weight"),
                   config.rms_norm_eps(), HD);
    cb.add_rmsnorm(k, k, W(arch, layer_idx, "attn.k_norm.weight"),
                   config.rms_norm_eps(), HD);
    cb.add_rmsnorm_no_weight(v, v, config.rms_norm_eps(), HD);

    cb.add_rope(q, q, layer.rope_theta, HD, position_offset,
                layer.partial_rotary_factor, layer.rope_type == ROPE_PROPORTIONAL);
    cb.commands().back().set("num_heads", H).set("seq_len", seq_len);
    cb.add_rope(k, k, layer.rope_theta, HD, position_offset,
                layer.partial_rotary_factor, layer.rope_type == ROPE_PROPORTIONAL);
    cb.commands().back().set("num_heads", KVH).set("seq_len", seq_len);

    auto& attention = cb.add_op(op::ATTENTION(), attn_out);
    attention.in({q, k, v})
        .set("num_heads", H)
        .set("num_kv_heads", KVH)
        .set("head_dim", HD)
        .set("scale", 1.0f)
        .set("causal", true)
        .set("seq_q", seq_len)
        .set("seq_kv", seq_len)
        .set("window_size", layer.is_global_attention() ? 0u
                                                         : layer.sliding_window);

    cb.add_matmul(S("attn_proj"), attn_out,
                  W(arch, layer_idx, "attn.o_proj.weight"));
    set_seq(cb);
    // Post-norm + residual + the MLP's input norm, in one kernel.
    cb.add_rmsnorm_residual(S("hidden"), S("attn_proj"),
                            W(arch, layer_idx, "ln_attn_post.weight"),
                            config.rms_norm_eps(), "", S("normed"),
                            W(arch, layer_idx, "ln_mlp_in.weight"));

    append_gemma4_mlp_ple_tail(
        cb, config, gemma, arch, layer_idx, batch_size, seq_len, true);
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_layer_cached(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    const KVCacheParams& cache,
    Gemma4BidirectionalBlock bidirectional
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_gemma4_scratch() first");
    }
    if (!bidirectional.empty() && (seq_len == 1 || bidirectional.end > seq_len)) {
        throw std::invalid_argument("GraphBuilder: image block outside the prefill chunk");
    }
    if (layer_idx >= gemma.layers.size() || batch_size == 0 || seq_len == 0 ||
        batch_size > alloc_batch_ || seq_len > alloc_seq_ ||
        cache.max_cache_len == 0 || cache.cache_position > cache.max_cache_len ||
        seq_len > cache.max_cache_len - cache.cache_position ||
        gemma.num_kv_shared_layers > gemma.layers.size()) {
        throw std::invalid_argument("GraphBuilder: invalid cached Gemma 4 layer request");
    }

    const uint32_t first_shared = static_cast<uint32_t>(gemma.layers.size()) -
                                  gemma.num_kv_shared_layers;
    const bool shared = layer_idx >= first_shared;
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    const uint32_t H = config.num_attention_heads();
    // «unified» trae los KV heads por capa; los HNF anteriores traen 0 y se
    // sigue usando el valor global, asi que esto es no-op para E2B/E4B.
    const uint32_t KVH = layer.kv_heads_or(config.num_key_value_heads());
    const uint32_t HD = layer.head_dim;
    const uint32_t window = layer.is_global_attention() ? 0u : layer.sliding_window;
    if (H == 0 || KVH == 0 || HD == 0 || (shared && first_shared == 0)) {
        throw std::invalid_argument("GraphBuilder: invalid cached Gemma 4 geometry");
    }

    const std::string attn_out = G4(layer_idx, "attn_out");
    const std::string cache_base = cache.kv_prefix + ".layer" +
                                   std::to_string(layer_idx);
    const std::string k_cache = cache_base + ".k";
    const std::string v_cache = cache_base + ".v";
    const TensorInfo* cached_k = engine.tensors().get(k_cache);
    const TensorInfo* cached_v = engine.tensors().get(v_cache);
    if (!cached_k || !cached_v || cached_k->shape.size() != 4 ||
        cached_v->shape != cached_k->shape || cached_k->shape[0] < batch_size ||
        cached_k->shape[2] != KVH || cached_k->shape[3] != HD) {
        throw std::invalid_argument("GraphBuilder: Gemma 4 KV alias shape mismatch");
    }
    /* Ranuras REALES de esta capa, tomadas del tensor ya registrado. Una capa
     * deslizante tiene un anillo más corto que la secuencia, y ahí la posición
     * lógica y la ranura física dejan de coincidir: los kernels hacen el módulo.
     * Cuando son iguales —capas globales, o modelos sin ventana— el módulo no
     * cambia nada y se recorre el mismo camino de siempre. */
    const uint32_t slots = cached_k->shape[1];
    if (slots < (window ? 1u : cache.max_cache_len) ||
        (window == 0 && slots < cache.max_cache_len)) {
        throw std::invalid_argument("GraphBuilder: Gemma 4 KV alias shape mismatch");
    }
    if (window && slots < cache.max_cache_len && slots < window + seq_len) {
        // El anillo tiene que aguantar la ventana MÁS la tanda que se escribe de
        // una vez; si no, una tanda larga se pisa a sí misma antes de atenderse.
        throw std::invalid_argument("GraphBuilder: anillo de KV menor que ventana + tanda");
    }

    set_active_scratch_shape(engine, batch_size, seq_len);
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };
    auto add_rope = [&](CommandBuffer& commands, const std::string& tensor,
                        uint32_t heads) {
        commands.add_rope(tensor, tensor, layer.rope_theta, HD,
                          cache.cache_position, layer.partial_rotary_factor,
                          layer.rope_type == ROPE_PROPORTIONAL);
        auto& rope = commands.commands().back();
        rope.set("num_heads", heads).set("seq_len", seq_len);
        if (seq_len == 1) rope.set("device_pos", uint32_t{1});
    };

    CommandBuffer cb;
    cb.reserve(shared ? 26 : 34);
    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_attn_in.weight"),
                   config.rms_norm_eps());
    const Gemma4Qkv proj = append_gemma4_qkv(cb, config, gemma, arch, layer_idx,
                                             batch_size, seq_len, !shared);
    const std::string& q = proj.q;
    const std::string& k = proj.k;
    const std::string& v = proj.v;
    cb.add_rmsnorm(q, q, W(arch, layer_idx, "attn.q_norm.weight"),
                   config.rms_norm_eps(), HD);
    add_rope(cb, q, H);

    if (!shared) {
        cb.add_rmsnorm(k, k, W(arch, layer_idx, "attn.k_norm.weight"),
                       config.rms_norm_eps(), HD);
        cb.add_rmsnorm_no_weight(v, v, config.rms_norm_eps(), HD);
        add_rope(cb, k, KVH);
        cb.add_kv_cache_update(k_cache, v_cache, k, v,
                               cache.cache_position, slots,
                               KVH, HD, seq_len);
        if (seq_len == 1) cb.commands().back().set("device_pos", uint32_t{1});
    }

    if (seq_len > 1) {
        auto& attention = cb.add_op(op::ATTENTION_PREFILL_CACHED(), attn_out);
        attention.in({q, k_cache, v_cache})
            .set("num_heads", H)
            .set("num_kv_heads", KVH)
            .set("head_dim", HD)
            .set("scale", 1.0f)
            .set("seq_len", seq_len)
            .set("past_len", cache.cache_position)
            .set("max_seq_len", cache.max_cache_len)
            .set("cache_slots", slots)
            .set("window_size", window);
        if (window > 0 && !bidirectional.empty()) {
            attention.set("bidir_begin", cache.cache_position + bidirectional.begin)
                     .set("bidir_end", cache.cache_position + bidirectional.end);
        }
    } else {
        cb.add_attention_cached(attn_out, q, k_cache, v_cache,
                                H, KVH, HD, cache.cache_position + 1,
                                cache.max_cache_len, window);
        auto& attention = cb.commands().back();
        attention.set("scale", 1.0f).set("device_pos", uint32_t{1})
                 .set("cache_slots", slots);
        // Select once when constructing decode commands; no device-to-host
        // length read or allocation during capture. A short turn may keep the
        // reference until its next rebuild, even if it crosses this threshold.
        const bool geometry = H == 16 &&
            ((HD == 256 && KVH == 8 && window == 1024) ||
             (HD == 512 && KVH == 1 && window == 0));
        if (engine.config().use_flash_decode &&
            cache.cache_position + 1 >= engine.config().flash_decode_min_seq &&
            engine.tensors().exists(S("g4.flash_partials"))) {
            attention.in(S("g4.flash_partials")).set("flash_splits", kFlashDecodeSplits);
            // Only the global 12B geometry shares one KV head across 16 Q heads.
            if (H == 16 && HD == 512 && KVH == 1 && window == 0)
                attention.set("flash_grouped", uint32_t{1});
        } else if (engine.config().use_split_attention && geometry &&
            cache.cache_position + 1 >= 2048 &&
            engine.tensors().exists(S("g4.attn_partials"))) {
            attention.in(S("g4.attn_partials"));
        }
    }

    cb.add_matmul(S("attn_proj"), attn_out,
                  W(arch, layer_idx, "attn.o_proj.weight"));
    set_seq(cb);
    // Post-norm + residual + the MLP's input norm, in one kernel.
    cb.add_rmsnorm_residual(S("hidden"), S("attn_proj"),
                            W(arch, layer_idx, "ln_attn_post.weight"),
                            config.rms_norm_eps(), "", S("normed"),
                            W(arch, layer_idx, "ln_mlp_in.weight"));
    append_gemma4_mlp_ple_tail(cb, config, gemma, arch, layer_idx, batch_size, seq_len, true);
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_forward_cached(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    const KVCacheParams& cache
) {
    if (config.arch() != "gemma4" || gemma.layers.size() != arch.num_layers ||
        arch.num_layers != config.num_hidden_layers()) {
        throw std::invalid_argument("GraphBuilder: invalid complete Gemma 4 contract");
    }

    CommandBuffer cb = build_gemma4_input(
        engine, config, gemma, arch, input_tokens, batch_size, seq_len);
    cb.reserve(cb.size() + arch.num_layers * 30 + 4);
    cb.append(build_gemma4_layers_cached(engine, config, gemma, arch, 0, arch.num_layers,
                                         batch_size, seq_len, cache));
    cb.append(build_gemma4_head(config, gemma, arch, seq_len));
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_layers_cached(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t first_layer,
    uint32_t end_layer,
    uint32_t batch_size,
    uint32_t seq_len,
    const KVCacheParams& cache,
    Gemma4BidirectionalBlock bidirectional
) {
    if (first_layer > end_layer || end_layer > arch.num_layers) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 layer span");
    }
    CommandBuffer cb;
    cb.reserve(size_t(end_layer - first_layer) * 30);
    for (uint32_t layer = first_layer; layer < end_layer; ++layer) {
        cb.append(build_gemma4_layer_cached(
            engine, config, gemma, arch, layer, batch_size, seq_len, cache,
            bidirectional));
    }
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_head(
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t seq_len
) {
    CommandBuffer cb;
    cb.reserve(4);
    cb.add_rmsnorm(S("normed"), S("hidden"),
                   WG(arch, arch.final_norm_name), config.rms_norm_eps());
    const std::string& lm_head = arch.lm_head_name.empty()
        ? arch.embedding_name : arch.lm_head_name;
    cb.add_matmul(S("logits"), S("normed"), WG(arch, lm_head));
    auto& logits = cb.commands().back();
    if (seq_len > 1) {
        logits.set("seq_len", uint32_t{1});
        logits.set("row_offset", seq_len - 1);
    } else {
        logits.set("seq_len", seq_len);
    }

    if (gemma.has_flag(GEMMA4_EXT_FLAG_LOGIT_SOFTCAP)) {
        const float cap = config.get<float>("final_logit_softcapping", 30.0f);
        if (!(cap > 0.0f)) {
            throw std::invalid_argument("GraphBuilder: invalid Gemma 4 logit softcap");
        }
        cb.add_softcap(S("logits"), S("logits"), cap);
    }
    return cb;
}

CommandBuffer GraphBuilder::build_gemma4_multimodal_forward_cached(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    const Gemma4MultimodalInputNames& names,
    uint32_t batch_size,
    uint32_t seq_len,
    const KVCacheParams& cache,
    Gemma4BidirectionalBlock bidirectional
) {
    if (config.arch() != "gemma4" || gemma.layers.size() != arch.num_layers ||
        arch.num_layers != config.num_hidden_layers()) {
        throw std::invalid_argument("GraphBuilder: invalid complete Gemma 4 contract");
    }

    CommandBuffer cb = build_gemma4_multimodal_input(
        engine, config, gemma, arch, names, batch_size, seq_len);
    cb.reserve(cb.size() + arch.num_layers * 30 + 4);
    for (uint32_t layer = 0; layer < arch.num_layers; ++layer) {
        cb.append(build_gemma4_layer_cached(
            engine, config, gemma, arch, layer, batch_size, seq_len, cache,
            bidirectional));
    }

    cb.add_rmsnorm(S("normed"), S("hidden"),
                   WG(arch, arch.final_norm_name), config.rms_norm_eps());
    const std::string& lm_head = arch.lm_head_name.empty()
        ? arch.embedding_name : arch.lm_head_name;
    cb.add_matmul(S("logits"), S("normed"), WG(arch, lm_head));
    auto& logits = cb.commands().back();
    if (seq_len > 1) {
        logits.set("seq_len", uint32_t{1});
        logits.set("row_offset", seq_len - 1);
    } else {
        logits.set("seq_len", seq_len);
    }
    if (gemma.has_flag(GEMMA4_EXT_FLAG_LOGIT_SOFTCAP)) {
        const float cap = config.get<float>("final_logit_softcapping", 30.0f);
        if (!(cap > 0.0f)) {
            throw std::invalid_argument("GraphBuilder: invalid Gemma 4 logit softcap");
        }
        cb.add_softcap(S("logits"), S("logits"), cap);
    }
    return cb;
}

// Deja en mlp_out la suma de las dos ramas, cada una con su norma propia. El
// router y la rama de expertos leen hidden, que sigue siendo el residual.
void GraphBuilder::append_gemma4_moe_branch(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    const float eps = config.rms_norm_eps();
    cb.add_rmsnorm(S("mlp_out"), S("mlp_out"),
                   W(arch, layer_idx, "ln_mlp_branch_post.weight"), eps);

    cb.add_moe_router_input(S("g4.moe_router"), S("hidden"),
                            W(arch, layer_idx, "moe.router.input_scale"), eps,
                            std::pow(static_cast<float>(config.hidden_size()), -0.5f));
    cb.add_moe_logits(S("g4.moe_logits"), S("g4.moe_router"),
                      W(arch, layer_idx, "moe.router.weight"));
    cb.add_moe_route(S("g4.moe_indices"), S("g4.moe_weights"), S("g4.moe_logits"),
                     W(arch, layer_idx, "moe.router.expert_scale"), gemma.moe_top_k);

    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_moe_in.weight"), eps);
    if (batch_size == 1 && seq_len == 1) {
        cb.add_moe_experts_decode(S("g4.moe_out"), S("normed"), S("g4.moe_indices"),
                                  S("g4.moe_weights"),
                                  W(arch, layer_idx, "moe.experts.gate_up.weight"),
                                  W(arch, layer_idx, "moe.experts.down.weight"),
                                  S("g4.moe_gate_up"), S("g4.moe_hidden"), S("g4.moe_rows"));
    } else {
        cb.add_moe_experts(S("g4.moe_out"), S("normed"), S("g4.moe_indices"),
                           S("g4.moe_weights"),
                           W(arch, layer_idx, "moe.experts.gate_up.weight"),
                           W(arch, layer_idx, "moe.experts.down.weight"));
    }
    if (arch.moe_cache_slots) {
        // Igual que en el camino general: los tensores de arriba son la copia en RAM y
        // aquí entra la caché de VRAM con su mapa y, en decode, el registro.
        auto& inputs = cb.commands().back().inputs;
        inputs.push_back(expert_cache_name(arch, layer_idx, "gate_up"));
        inputs.push_back(expert_cache_name(arch, layer_idx, "down"));
        inputs.push_back(expert_cache_name(arch, layer_idx, "map"));
        if (batch_size * seq_len == 1) inputs.push_back(expert_cache_name(arch, layer_idx, "record"));
    }
    cb.add_rmsnorm(S("g4.moe_out"), S("g4.moe_out"),
                   W(arch, layer_idx, "ln_moe_branch_post.weight"), eps);
    cb.add_add(S("mlp_out"), S("mlp_out"), S("g4.moe_out"));
}

GraphBuilder::Gemma4Qkv GraphBuilder::append_gemma4_qkv(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    bool with_kv
) {
    Gemma4Qkv names{G4(layer_idx, "q"), G4(layer_idx, "k"), G4(layer_idx, "v")};
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    auto set_seq = [&]() { cb.commands().back().set("seq_len", seq_len); };
    // El cargador no fusiona las capas con KV compartido, que solo proyectan q.
    if (with_kv && layer_idx < g4_fused_qkv_.size() && g4_fused_qkv_[layer_idx]) {
        cb.add_matmul(G4(layer_idx, "qkv"), S("normed"), W(arch, layer_idx, "attn.qkv_proj.weight"));
        set_seq();
        if (batch_size * seq_len == 1) {
            return {G4(layer_idx, "q_dec"), G4(layer_idx, "k_dec"), G4(layer_idx, "v_dec")};
        }
        const uint32_t q = config.num_attention_heads() * layer.head_dim;
        const uint32_t kv = layer.kv_heads_or(config.num_key_value_heads()) * layer.head_dim;
        cb.add_split_qkv(names.q, names.k, names.v, G4(layer_idx, "qkv"), q, kv, kv);
        cb.commands().back().set("seq_len", batch_size * seq_len);
        return names;
    }
    cb.add_matmul(names.q, S("normed"), W(arch, layer_idx, "attn.q_proj.weight"));
    set_seq();
    if (!with_kv) return names;
    cb.add_matmul(names.k, S("normed"), W(arch, layer_idx, "attn.k_proj.weight"));
    set_seq();
    // attention_k_eq_v: la capa no tiene v_proj y V sale de la MISMA
    // proyeccion que K.  Lo que sigue diferenciandolos es el tramo de abajo:
    // K lleva k_norm + RoPE, V solo su norma sin peso.
    cb.add_matmul(names.v, S("normed"),
                  W(arch, layer_idx, layer.k_eq_v() ? "attn.k_proj.weight" : "attn.v_proj.weight"));
    set_seq();
    return names;
}

void GraphBuilder::append_gemma4_mlp_ple_tail(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    bool mlp_input_normed
) {
    const std::string gate = G4(layer_idx, "gate");
    const std::string up = G4(layer_idx, "up");
    const std::string mlp_h = G4(layer_idx, "mlp_h");
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };

    if (!mlp_input_normed) {
        cb.add_rmsnorm(S("normed"), S("hidden"),
                       W(arch, layer_idx, "ln_mlp_in.weight"),
                       config.rms_norm_eps());
    }
    if (layer_idx < g4_fused_gate_up_.size() && g4_fused_gate_up_[layer_idx]) {
        // gate|up en un GEMV. En decode el producto lee los dos trozos de su
        // salida; en prefill se copian antes a gate y up.
        cb.add_matmul(G4(layer_idx, "gate_up"), S("normed"), W(arch, layer_idx, "mlp.gate_up.weight"));
        set_seq(cb);
        if (batch_size * seq_len == 1) {
            cb.add_gelu_mul_rounded(mlp_h, G4(layer_idx, "gate_dec"), G4(layer_idx, "up_dec"), 0);
        } else {
            cb.add_split_half(gate, up, G4(layer_idx, "gate_up"),
                              gemma.layers[layer_idx].intermediate_size);
            cb.commands().back().set("seq_len", batch_size * seq_len);
            cb.add_gelu_mul_rounded(mlp_h, gate, up, 0);
        }
    } else {
        cb.add_matmul(gate, S("normed"), W(arch, layer_idx, "mlp.gate.weight"));
        set_seq(cb);
        cb.add_matmul(up, S("normed"), W(arch, layer_idx, "mlp.up.weight"));
        set_seq(cb);
        cb.add_gelu_mul_rounded(mlp_h, gate, up, 0);
    }
    // GM4X v2 guarda down con columnas fisicas: mlp_h entra con su cola a cero.
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    const bool padded_down = layer.moe_shared_down.physical_cols != 0 &&
                             layer.moe_shared_down.physical_cols != layer.intermediate_size;
    if (padded_down) cb.add_pad_columns(S("g4.mlp_h_padded"), mlp_h);
    cb.add_matmul(S("mlp_out"), padded_down ? S("g4.mlp_h_padded") : mlp_h,
                  W(arch, layer_idx, "mlp.down.weight"));
    set_seq(cb);
    if (gemma.has_flag(GEMMA4_EXT_FLAG_MOE)) {
        append_gemma4_moe_branch(cb, config, gemma, arch, layer_idx, batch_size, seq_len);
    }
    // Gemma 4 «unified» no tiene Per-Layer Embeddings, pero SI layer_scalar:
    // la referencia cierra cada capa con `hidden_states *= layer_scalar`, y en
    // las E-series ese producto viaja dentro de la inyeccion PLE.  Sin PLE hay
    // que aplicarlo igualmente o las 48 capas salen sin escalar.
    const bool ple = gemma.has_flag(GEMMA4_EXT_FLAG_PLE);
    const bool scalar_here = !ple && gemma.has_flag(GEMMA4_EXT_FLAG_LAYER_SCALAR);
    cb.add_rmsnorm_residual(S("hidden"), S("mlp_out"),
                            W(arch, layer_idx, "ln_mlp_post.weight"),
                            config.rms_norm_eps(),
                            scalar_here ? "text.layer" + std::to_string(layer_idx) + ".layer_scalar"
                                        : std::string());
    if (!ple) return;

    Gemma4PleLayerNames ple_names;
    ple_names.hidden = S("hidden");
    ple_names.ple_packed = S("g4.ple");
    ple_names.gate = S("g4.ple_gate");
    ple_names.projected = S("g4.ple_projected");
    append_gemma4_ple_layer_injection(
        cb, config, gemma, layer_idx, ple_names);
}

CommandBuffer GraphBuilder::build_gemma4_mlp_ple_tail(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    if (!scratch_allocated_ || layer_idx >= gemma.layers.size() ||
        batch_size == 0 || seq_len == 0 || batch_size > alloc_batch_ ||
        seq_len > alloc_seq_) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 MLP/PLE request");
    }
    set_active_scratch_shape(engine, batch_size, seq_len);
    CommandBuffer cb;
    cb.reserve(18);
    append_gemma4_mlp_ple_tail(
        cb, config, gemma, arch, layer_idx, batch_size, seq_len);
    return cb;
}

void GraphBuilder::set_active_scratch_shape(
    Engine& engine, uint32_t batch_size, uint32_t seq_len
) {
    auto update = [&](const std::string& name) {
        TensorInfo* tensor = engine.tensors().get(name);
        if (tensor && tensor->shape.size() == 3 && name != S("logits")) {
            tensor->shape[0] = batch_size;
            tensor->shape[1] = seq_len;
        }
    };
    for (const std::string& name : scratch_names_) update(name);
    for (const std::string& name : scratch_view_names_) update(name);
}

// ============================================================================
// BUILD FORWARD (UNIFICADO)
// ============================================================================
// Un solo path para cached y non-cached.
// Si cache == nullptr → prefill (full attention)
// Si cache != nullptr → autoregresivo (KV cache)

CommandBuffer GraphBuilder::build_forward(
    Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_scratch() first");
    }

    // Ajustar la METADATA de forma de los scratch al seq actual (los buffers
    // siguen dimensionados a max_seq; solo cambia shape[1]). Los kernels que
    // derivan su tamaño de la forma (silu, add, rmsnorm, mul...) procesan así
    // exactamente seq filas — sin esto, un decode con scratch de 512 hacía
    // 512× trabajo en cada op elementwise (¡21 tok/s en vez de 85!).
    if (seq_len <= alloc_seq_) {
        for (const auto& name : scratch_names_) {
            TensorInfo* t = engine.tensors().get(name);
            if (t && t->shape.size() == 3) t->shape[1] = seq_len;
        }
    }

    CommandBuffer cb;
    cb.reserve(arch.num_layers * 20 + 10);
    
    // 1. Embedding
    input_tokens_ = input_tokens;
    cb.add_embedding(S("hidden"), input_tokens, WG(arch, arch.embedding_name));
    
    // 2. Transformer layers
    for (uint32_t i = 0; i < arch.num_layers; i++) {
        build_layer(cb, config, arch, i, batch_size, seq_len, position_offset, cache);
    }
    
    // 3. Final norm (en el Qwen4, el último mezclador de las corrientes)
    if (arch.has_hc()) {
        build_hc_mixer(cb, config, arch, WG(arch, "hc_out."), false, seq_len);
    } else if (arch.norm_has_bias && !arch.final_norm_bias.empty()) {
        cb.add_layernorm(S("normed"), S("hidden"), 
                         WG(arch, arch.final_norm_name),
                         WG(arch, arch.final_norm_bias),
                         config.rms_norm_eps());
    } else {
        cb.add_rmsnorm(S("normed"), S("hidden"),
                       WG(arch, arch.final_norm_name),
                       config.rms_norm_eps());
    }
    
    // 4. LM head (logits)
    // En prefill (seq>1) solo importa la ÚLTIMA posición: es de donde sale el
    // token siguiente. Calcular vocab×seq logits para tirar seq-1 filas es el
    // mayor desperdicio del prefill y obliga a descuantizar la matriz entera
    // (1.16 GB en un 8B). Con row_offset el lm_head del prefill es un GEMV y
    // los logits quedan SIEMPRE en la fila 0.
    {
        const std::string& w = arch.lm_head_name.empty()
            ? arch.embedding_name : arch.lm_head_name;
        cb.add_matmul(S("logits"), S("normed"), WG(arch, w));
        auto& c = cb.commands().back();
        if (seq_len > 1) {
            c.set("seq_len", (uint32_t)1);
            c.set("row_offset", (uint32_t)(seq_len - 1));
        } else {
            c.set("seq_len", seq_len);
        }
    }
    
    return cb;
}

// ============================================================================
// FORWARD PASS CON REUSE (decode optimizado)
// ============================================================================
// En decode (batch=1, seq=1), el CommandBuffer es idéntico entre tokens
// excepto por cache_position. Esta función:
//   1ª llamada: build completo + indexa qué commands tienen cache_pos params
//   N llamadas: solo actualiza esos params (O(K) donde K ~ 3*num_layers)

const CommandBuffer& GraphBuilder::build_forward_reuse(
    Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    // Si dimensiones cambian (ej: prefill→decode) o no hay cache → rebuild
    if (cached_decode_.valid &&
        cached_decode_.batch_size == batch_size &&
        cached_decode_.seq_len == seq_len)
    {
        // Fast path: solo actualizar cache_pos params
        if (cache) {
            uint32_t pos = cache->cache_position;
            auto& cmds = cached_decode_.cb.commands();
            for (const auto& ref : cached_decode_.refs) {
                uint32_t val = (ref.kind == CachedDecode::CachePosRef::PLUS_SEQ)
                             ? (pos + seq_len) : pos;
                cmds[ref.cmd_idx].params[ref.param_name] = ParamValue(val);
            }
        }
        return cached_decode_.cb;
    }
    
    // Build completo (primera vez o cambio de dimensiones)
    cached_decode_.cb = build_forward(
        engine, config, arch, input_tokens,
        batch_size, seq_len, position_offset, cache);
    cached_decode_.batch_size = batch_size;
    cached_decode_.seq_len = seq_len;
    cached_decode_.refs.clear();
    
    // Indexar commands que contienen cache_pos-dependent params
    auto& cmds = cached_decode_.cb.commands();
    for (size_t i = 0; i < cmds.size(); i++) {
        const auto& cmd = cmds[i];
        
        // RoPE: "offset" param = cache_pos
        if (cmd.op == op::ROPE() && cmd.has("offset")) {
            cached_decode_.refs.push_back({
                i, "offset", CachedDecode::CachePosRef::DIRECT
            });
        }
        // KV_CACHE_UPDATE: "position" param = cache_pos
        else if (cmd.op == op::KV_CACHE_UPDATE() && cmd.has("position")) {
            cached_decode_.refs.push_back({
                i, "position", CachedDecode::CachePosRef::DIRECT
            });
        }
        // ATTENTION_CACHED: "seq_len" param = cache_pos + seq_len
        else if (cmd.op == op::ATTENTION_CACHED() && cmd.has("seq_len")) {
            cached_decode_.refs.push_back({
                i, "seq_len", CachedDecode::CachePosRef::PLUS_SEQ
            });
        }
    }
    
    cached_decode_.valid = true;
    return cached_decode_.cb;
}

// ============================================================================
// ATTENTION BLOCK (unificado: con y sin cache)
// ============================================================================

void GraphBuilder::build_attention_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    uint32_t H = config.num_attention_heads();
    uint32_t KVH = config.num_key_value_heads();
    uint32_t HD = config.head_dim();
    
    // 1. Pre-attention norm + 2. Q/K/V projections
    // In decode (seq_len=1), fuse rmsnorm + first matmul when possible
    // Fusion disabled — current fused kernel is slower due to block-wide
    // RMSNorm reduction serializing all GEMV warps. Needs redesign.
    // TODO: pre-pass rmsnorm in separate small kernel, or warp-0-only reduction.
    bool can_fuse_norm_qkv = false; // was: (seq_len == 1) && !arch.norm_has_bias && arch.has_fused_qkv;
    
    std::string norm_w = W(arch, layer_idx, arch.pre_attn_norm + ".weight");
    
    if (can_fuse_norm_qkv) {
        // FUSED: rmsnorm(hidden) + matmul(normed, qkv_weight) → qkv_fused
        // Eliminates: normed write (K bytes) + normed read (K bytes per GEMV row)
        auto rmsnorm_gemv_id = OpTypeRegistry::instance().get_id("rmsnorm_gemv");
        auto& cmd = cb.add_op(rmsnorm_gemv_id, S("qkv_fused"));
        cmd.in({S("hidden"), norm_w, W(arch, layer_idx, "attn.qkv_proj.weight")});
        cmd.set("eps", config.rms_norm_eps());
        cmd.set("seq_len", seq_len);
        
        // Still need bias if present (applied after fused kernel)
        if (arch.has_qkv_bias) {
            cb.add_bias(S("qkv_fused"), S("qkv_fused"), W(arch, layer_idx, "attn.qkv_proj.bias"));
        }
        
        // Split QKV (same as unfused path)
        uint32_t q_size = H * HD;
        uint32_t kv_size = KVH * HD;
        cb.add_split_qkv(S("q"), S("k"), S("v"), S("qkv_fused"), 
                         q_size, kv_size, kv_size);
        cb.commands().back().set("seq_len", seq_len);
        
        // Also need to write normed for potential downstream use
        // Actually no — in this architecture, normed is only used by QKV matmul
        // which we've fused. But we still need it for the O_proj and MLP paths
        // that read from "normed". Wait — O_proj reads from attn_out, not normed.
        // And MLP block reads from "residual" and "hidden". So normed is ONLY
        // used by the QKV projections. Fusion is clean!
        
    } else {
        // UNFUSED: separate rmsnorm + matmul. Con hyper-connections `normed` ya es la
        // entrada del bloque: la ha dejado su mezclador.
        if (arch.has_hc()) {
            // Nada: `normed` ya es la mezcla de las corrientes.
        } else if (arch.norm_has_bias) {
            std::string norm_b = W(arch, layer_idx, arch.pre_attn_norm + ".bias");
            cb.add_layernorm(S("normed"), S("hidden"), norm_w, norm_b, config.rms_norm_eps());
        } else {
            cb.add_rmsnorm(S("normed"), S("hidden"), norm_w, config.rms_norm_eps());
        }
        
        // 2. Q/K/V projections (polimórfico: fused o separado)
        if (arch.has_fused_qkv) {
            cb.add_matmul(S("qkv_fused"), S("normed"), W(arch, layer_idx, "attn.qkv_proj.weight"));
            cb.commands().back().set("seq_len", seq_len);
            
            if (arch.has_qkv_bias) {
                cb.add_bias(S("qkv_fused"), S("qkv_fused"), W(arch, layer_idx, "attn.qkv_proj.bias"));
            }
            
            uint32_t q_size = H * HD;
            uint32_t kv_size = KVH * HD;
            cb.add_split_qkv(S("q"), S("k"), S("v"), S("qkv_fused"), 
                             q_size, kv_size, kv_size);
            cb.commands().back().set("seq_len", seq_len);
        } else {
            // Con puerta, q_proj saca el doble: por cabeza, la consulta y después la puerta.
            cb.add_matmul(arch.attn_output_gate ? S("q_doubled") : S("q"), S("normed"),
                          W(arch, layer_idx, "attn.q_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
            if (arch.attn_output_gate) {
                auto& split = cb.add_op(OpTypeRegistry::instance().get_id("split_query_gate"), S("q"));
                split.in({S("q_doubled"), S("attn_gate")});
                split.set("seq_len", seq_len);
                split.set("num_heads", H);
                split.set("head_dim", HD);
            }
            cb.add_matmul(S("k"), S("normed"), W(arch, layer_idx, "attn.k_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
            cb.add_matmul(S("v"), S("normed"), W(arch, layer_idx, "attn.v_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
            
            if (arch.has_qkv_bias) {
                cb.add_bias(S("q"), S("q"), W(arch, layer_idx, "attn.q_proj.bias"));
                cb.add_bias(S("k"), S("k"), W(arch, layer_idx, "attn.k_proj.bias"));
                cb.add_bias(S("v"), S("v"), W(arch, layer_idx, "attn.v_proj.bias"));
            }
        }
    }
    
    // 2b/3 fusionados (Qwen3): qk_norm + rope de Q y K en UN kernel.
    // 4 lanzamientos por capa → 1 (rmsnorm(q), rmsnorm(k), rope(q), rope(k)).
    if (arch.use_qk_norm && arch.rope_type != RoPEType::NONE) {
        uint32_t rope_offset = cache ? cache->cache_position : position_offset;
        bool device_pos = (cache != nullptr) && (seq_len == 1);
        // Si ademas escribe el cache, el KV_CACHE_UPDATE de esta capa sobra.
        // Solo en decode: en prefill el cache debe escribirse antes de la
        // atencion sobre toda la historia, y ese orden lo fija el branch de
        // abajo.
        const bool fuse_kv = fuse_kv_into_rope_ && cache && seq_len == 1;
        auto id = OpTypeRegistry::instance().get_id("qk_norm_rope");
        auto& c = cb.add_op(id, S("q"));
        if (fuse_kv) {
            c.in({S("q"), S("k"),
                  W(arch, layer_idx, "attn.q_norm.weight"),
                  W(arch, layer_idx, "attn.k_norm.weight"),
                  S("v"),
                  cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".k",
                  cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".v"});
            c.set("max_seq_len", cache->max_cache_len);
        } else {
            c.in({S("q"), S("k"),
                  W(arch, layer_idx, "attn.q_norm.weight"),
                  W(arch, layer_idx, "attn.k_norm.weight")});
        }
        c.set("num_heads", H);
        c.set("num_kv_heads", KVH);
        c.set("dim", HD);
        c.set("seq_len", seq_len);
        c.set("offset", rope_offset);
        c.set("eps", config.rms_norm_eps());
        c.set("theta", arch.rope_theta);
        c.set("partial_rotary", arch.partial_rotary_factor);
        c.set("rope_scaling_factor", arch.rope_scaling_factor);
        if (device_pos) c.set("device_pos", (uint32_t)1);
        if (arch.rope_axes3) c.set("axes3", (uint32_t)1).set("axes3_limit", arch.rope_axes3_limit);
    }
    // 2b. QK-norm sin RoPE (poco común): RMSNorm por-head separada
    else if (arch.use_qk_norm) {
        cb.add_rmsnorm(S("q"), S("q"), W(arch, layer_idx, "attn.q_norm.weight"),
                       config.rms_norm_eps());
        cb.commands().back().set("dim", HD);
        cb.add_rmsnorm(S("k"), S("k"), W(arch, layer_idx, "attn.k_norm.weight"),
                       config.rms_norm_eps());
        cb.commands().back().set("dim", HD);
    }

    // 3. RoPE clásico (arquitecturas sin qk_norm)
    if (!arch.use_qk_norm && arch.rope_type != RoPEType::NONE) {
        uint32_t rope_offset = cache ? cache->cache_position : position_offset;
        // All RoPE config as explicit params — polimórfico, escalable.
        // Cada modelo aporta su propia combinación:
        //   - partial_rotary: fracción de head_dim a rotar (Phi=0.75, default=1.0)
        //   - rope_scaling_factor: escala posicional (DeepSeek linear=4.0, default=1.0)
        //   - theta/dim/offset: standard RoPE params
        //   - num_heads/seq_len: explícitos (no deducir de scratch shapes)
        // En decode con cache, offset se lee de device (d_cache_pos) para que el
        // command buffer sea capturable una sola vez (CUDA Graph replay).
        bool device_pos = (cache != nullptr) && (seq_len == 1);
        {
            auto& cmd_q = cb.add_op(op::ROPE(), S("q"));
            cmd_q.in({S("q")});
            cmd_q.set("theta", arch.rope_theta);
            cmd_q.set("dim", HD);
            cmd_q.set("offset", rope_offset);
            cmd_q.set("num_heads", H);
            cmd_q.set("seq_len", seq_len);
            cmd_q.set("partial_rotary", arch.partial_rotary_factor);
            cmd_q.set("rope_scaling_factor", arch.rope_scaling_factor);
            if (device_pos) cmd_q.set("device_pos", (uint32_t)1);
        }
        {
            auto& cmd_k = cb.add_op(op::ROPE(), S("k"));
            cmd_k.in({S("k")});
            cmd_k.set("theta", arch.rope_theta);
            cmd_k.set("dim", HD);
            cmd_k.set("offset", rope_offset);
            cmd_k.set("num_heads", KVH);
            cmd_k.set("seq_len", seq_len);
            cmd_k.set("partial_rotary", arch.partial_rotary_factor);
            cmd_k.set("rope_scaling_factor", arch.rope_scaling_factor);
            if (device_pos) cmd_k.set("device_pos", (uint32_t)1);
        }
    }
    
    // 4. Attention (bifurcación prefill vs decode)
    if (cache) {
        std::string k_cache = cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".k";
        std::string v_cache = cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".v";
        
        if (seq_len > 1) {
            // ============================================================
            // PREFILL con cache: cache primero, atención sobre TODO el cache
            // ============================================================
            // El orden importa: al escribir K/V nuevos al cache antes de la
            // atención, cada query nueva atiende causalmente a la historia
            // completa [0..past+q]. (El branch anterior atendía solo dentro
            // del turno nuevo — incorrecto en multi-turno.)
            cb.add_kv_cache_update(k_cache, v_cache, S("k"), S("v"),
                                   cache->cache_position, cache->max_cache_len, KVH, HD, seq_len);
            {
                float scale = 1.0f / std::sqrt(static_cast<float>(HD));
                auto pf_id = OpTypeRegistry::instance().get_id("attention_prefill_cached");
                auto& c = cb.add_op(pf_id, S("attn_out"));
                c.in({S("q"), k_cache, v_cache});
                c.set("num_heads", H);
                c.set("num_kv_heads", KVH);
                c.set("head_dim", HD);
                c.set("scale", scale);
                c.set("seq_len", seq_len);
                c.set("past_len", cache->cache_position);
                c.set("max_seq_len", cache->max_cache_len);
                if (cache->key_limit) c.set("key_limit", cache->key_limit);
            }
        } else {
            // ============================================================
            // DECODE: update cache primero, luego cached attention
            // ============================================================
            // device_pos: position/total_seq se leen de device en ejecución
            // (los params horneados son solo fallback sin CUDA Graph)
            const bool ya_escrito = fuse_kv_into_rope_ && arch.use_qk_norm &&
                                    arch.rope_type != RoPEType::NONE;
            if (!ya_escrito) {
                cb.add_kv_cache_update(k_cache, v_cache, S("k"), S("v"),
                                       cache->cache_position, cache->max_cache_len, KVH, HD, 1);
                cb.commands().back().set("device_pos", (uint32_t)1);
            }

            uint32_t total_seq = cache->cache_position + seq_len;
            cb.add_attention_cached(S("attn_out"), S("q"), k_cache, v_cache,
                                    H, KVH, HD, total_seq, cache->max_cache_len);
            cb.commands().back().set("device_pos", (uint32_t)1);
            if (flash_decode_ && total_seq >= flash_decode_min_seq_) {
                cb.commands().back().in(S("flash_partials")).set("flash_splits", kFlashDecodeSplits);
            }
        }
    } else {
        // 4b. Full attention (no cache)
        cb.add_attention(S("attn_out"), S("q"), S("k"), S("v"), H, KVH, HD, true,
                        seq_len, seq_len);
    }
    
    // 5. Output projection. Con puerta (Qwen3.5), la salida pasa antes por su sigmoide.
    if (arch.attn_output_gate) {
        auto& gate = cb.add_op(OpTypeRegistry::instance().get_id("sigmoid_mul"), S("attn_out"));
        gate.in({S("attn_out"), S("attn_gate")});
        gate.set("count", batch_size * seq_len * H * HD);
    }
    cb.add_matmul(S("attn_proj"), S("attn_out"), W(arch, layer_idx, "attn.o_proj.weight"));
    cb.commands().back().set("seq_len", seq_len);
    
    if (arch.has_o_proj_bias) {
        cb.add_bias(S("attn_proj"), S("attn_proj"), W(arch, layer_idx, "attn.o_proj.bias"));
    }
    
    // 6. Residual (deferred to fused add_rmsnorm in mlp_block)
    // cb.add_add(S("residual"), S("hidden"), S("attn_proj")); // FUSED into mlp_block
}

// ============================================================================
// LINEAR ATTENTION BLOCK (Gated DeltaNet, familia Qwen3.5)
// ============================================================================

// Los nombres del estado de una capa lineal, junto a los de la caché de su sesión.
std::string GraphBuilder::linear_state_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".lin_state";
}
std::string GraphBuilder::linear_conv_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".lin_conv";
}

void GraphBuilder::build_linear_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t seq_len,
    const KVCacheParams* cache
) {
    if (!cache) {
        throw std::runtime_error("GraphBuilder: una capa de atención lineal necesita el estado de una sesión");
    }
    const float eps = config.rms_norm_eps();
    if (!arch.has_hc()) cb.add_rmsnorm(S("normed"), S("hidden"), W(arch, layer_idx, arch.pre_attn_norm + ".weight"), eps);
    const auto project = [&](const char* dst, const char* weight) {
        cb.add_matmul(S(dst), S("normed"), W(arch, layer_idx, weight));
        cb.commands().back().set("seq_len", seq_len);
    };
    project("lin_qkv", "lin.qkv.weight");
    project("lin_z", "lin.z.weight");
    project("lin_a", "lin.a.weight");
    project("lin_b", "lin.b.weight");

    auto& conv = cb.add_op(OpTypeRegistry::instance().get_id("causal_conv_silu"), S("lin_mixed"));
    conv.in({S("lin_qkv"), W(arch, layer_idx, "lin.conv.weight"), linear_conv_name(cache->kv_prefix, layer_idx)});
    conv.set("seq_len", seq_len);

    auto& rule = cb.add_op(OpTypeRegistry::instance().get_id("gated_delta_rule"), S("lin_out"));
    rule.in({S("lin_mixed"), S("lin_z"), S("lin_a"), S("lin_b"),
             W(arch, layer_idx, "lin.a_log"), W(arch, layer_idx, "lin.dt_bias"),
             W(arch, layer_idx, "lin.norm.weight"), linear_state_name(cache->kv_prefix, layer_idx)});
    rule.set("seq_len", seq_len);
    rule.set("num_key_heads", arch.lin_key_heads);
    rule.set("num_value_heads", arch.lin_value_heads);
    rule.set("key_head_dim", arch.lin_key_dim);
    rule.set("value_head_dim", arch.lin_value_dim);
    rule.set("eps", eps);
    rule.set("gate_sigmoid", arch.lin_gate_sigmoid ? 1u : 0u);

    cb.add_matmul(S("attn_proj"), S("lin_out"), W(arch, layer_idx, "lin.out.weight"));
    cb.commands().back().set("seq_len", seq_len);
}

// ============================================================================
// MLP BLOCK (polimórfico: gated / fused_gate / simple)
// ============================================================================

void GraphBuilder::build_mlp_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    // 1. Post-attention / Pre-MLP norm
    std::string norm_w = W(arch, layer_idx, arch.post_attn_norm + ".weight");
    
    if (arch.has_hc()) {
        // Con hyper-connections el residual ya está sumado y `normed` es la mezcla de la MLP.
    } else if (arch.norm_has_bias) {
        std::string norm_b = W(arch, layer_idx, arch.post_attn_norm + ".bias");
        cb.add_layernorm(S("normed"), S("residual"), norm_w, norm_b, config.rms_norm_eps());
    } else {
        cb.add_add_rmsnorm(S("residual"), S("normed"), S("hidden"), S("attn_proj"), norm_w, config.rms_norm_eps());
    }
    
    // 2. MLP (polimórfico según estructura detectada)
    if (arch.has_fused_gate_up) {
        // Fused gate_up: single matmul then split
        cb.add_matmul(S("gate_up_fused"), S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_gate_name + ".weight"));
        cb.commands().back().set("seq_len", seq_len);
        
        uint32_t I = config.intermediate_size();
        cb.add_split_half(S("gate"), S("up"), S("gate_up_fused"), I);
        cb.commands().back().set("seq_len", seq_len);
        
        // Gated activation: fused act(gate) * up
        add_gated_activation(cb, S("mlp_h"), S("gate"), S("up"), arch.activation);
        cb.add_matmul(S("mlp_out"), S("mlp_h"),
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    } else if (arch.has_gate) {
        // Separate gate and up: gate, up, act(gate) * up, down
        cb.add_matmul(S("gate"), S("normed"), 
                      W(arch, layer_idx, "mlp." + arch.mlp_gate_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        cb.add_matmul(S("up"), S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_up_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        
        // Gated activation: fused act(gate) * up
        add_gated_activation(cb, S("mlp_h"), S("gate"), S("up"), arch.activation);
        cb.add_matmul(S("mlp_out"), S("mlp_h"),
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    } else {
        // Simple MLP: up → activation → down (CLIP, older models)
        cb.add_matmul(S("up"), S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_up_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        
        add_activation(cb, S("gate_act"), S("up"), arch.activation);
        
        cb.add_matmul(S("mlp_out"), S("gate_act"),
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    }

    // MoE de Qwen: lo anterior ha sido el experto compartido. Se le suman los expertos
    // elegidos y él entra por su puerta. Enrutador y expertos leen la misma `normed`.
    if (arch.has_moe()) {
        const auto& ops = OpTypeRegistry::instance();
        const uint32_t silu = arch.activation == ActivationType::SILU ? 1 : 0;
        cb.add_op(ops.get_id("moe_widen"), S("moe_router")).in({S("normed")});
        cb.add_moe_logits(S("moe_logits"), S("moe_router"), W(arch, layer_idx, "moe.router.weight"));
        cb.add_moe_route(S("moe_indices"), S("moe_weights"), S("moe_logits"), S("moe_ones"), arch.moe_top_k);
        if (batch_size * seq_len == 1) {
            cb.add_moe_experts_decode(S("moe_out"), S("normed"), S("moe_indices"), S("moe_weights"),
                                      W(arch, layer_idx, "moe.experts.gate_up.weight"),
                                      W(arch, layer_idx, "moe.experts.down.weight"),
                                      S("moe_gate_up"), S("moe_hidden"), S("moe_rows"));
        } else {
            cb.add_moe_experts(S("moe_out"), S("normed"), S("moe_indices"), S("moe_weights"),
                               W(arch, layer_idx, "moe.experts.gate_up.weight"),
                               W(arch, layer_idx, "moe.experts.down.weight"));
        }
        if (arch.moe_cache_slots) {
            // Los tensores de expertos de arriba son la copia completa en RAM; se añade la
            // caché de VRAM con su mapa y, en decode, el registro de lo elegido.
            auto& inputs = cb.commands().back().inputs;
            inputs.push_back(expert_cache_name(arch, layer_idx, "gate_up"));
            inputs.push_back(expert_cache_name(arch, layer_idx, "down"));
            inputs.push_back(expert_cache_name(arch, layer_idx, "map"));
            if (batch_size * seq_len == 1) inputs.push_back(expert_cache_name(arch, layer_idx, "record"));
        }
        cb.commands().back().set("silu", silu);
        cb.add_op(ops.get_id("moe_add_gated_shared"), S("mlp_out"))
            .in({S("normed"), W(arch, layer_idx, "moe.shared_gate.weight"), S("moe_out")});
    }

    // 3. Residual (con hyper-connections lo inyecta build_layer)
    if (!arch.has_hc()) cb.add_add(S("hidden"), S("residual"), S("mlp_out"));
}

// ============================================================================
// UNA CAPA (las piezas del Qwen4 están en graph_qwen4.cpp)
// ============================================================================

void GraphBuilder::build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                               uint32_t layer_idx, uint32_t batch_size, uint32_t seq_len, uint32_t position_offset,
                               const KVCacheParams* cache) {
    if (arch.has_hc()) {
        const auto& ops = OpTypeRegistry::instance();
        if (layer_idx == 0) {
            // El embedding (o lo que haya dejado en `hidden` la visión) entra en todas las corrientes.
            auto& expand = cb.add_op(ops.get_id("hc_expand"), S("hc"));
            expand.in({S("hidden")});
            expand.set("streams", arch.hc_count);
            expand.set("width", arch.hc_width);
        }
        if (int32_t(layer_idx) == arch.ple_layer) build_ple(cb, config, arch, layer_idx, batch_size, seq_len, cache);
        build_hc_mixer(cb, config, arch, W(arch, layer_idx, "hc_attn."), true, seq_len);
    }
    if (arch.is_linear(layer_idx)) {
        build_linear_block(cb, config, arch, layer_idx, seq_len, cache);
    } else {
        build_attention_block(cb, config, arch, layer_idx, batch_size, seq_len, position_offset, cache);
    }
    if (arch.has_hc()) {
        build_hc_inject(cb, arch, S("attn_proj"));
        build_hc_mixer(cb, config, arch, W(arch, layer_idx, "hc_mlp."), true, seq_len);
    }
    build_mlp_block(cb, config, arch, layer_idx, batch_size, seq_len);
    if (arch.has_hc()) build_hc_inject(cb, arch, S("mlp_out"));
}



// ============================================================================
// OUTPUT ACCESS
// ============================================================================

TensorInfo* GraphBuilder::get_logits(Engine& engine) const {
    return engine.tensors().get("_s.logits");
}

// ============================================================================
// VALIDATION
// ============================================================================

std::string GraphBuilder::validate_weights(
    const Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const Gemma4Config* gemma
) const {
    std::ostringstream missing;
    int count = 0;
    
    auto check = [&](const std::string& name) {
        if (!engine.tensors().exists(name)) {
            if (count > 0) missing << ", ";
            missing << name;
            count++;
        }
    };
    
    // Global
    check(WG(arch, arch.embedding_name));
    check(WG(arch, arch.final_norm_name));
    if (!arch.lm_head_name.empty()) {
        check(WG(arch, arch.lm_head_name));
    }
    
    // Per layer
    for (uint32_t i = 0; i < arch.num_layers; i++) {
        check(W(arch, i, arch.pre_attn_norm + ".weight"));
        check(W(arch, i, arch.post_attn_norm + ".weight"));
        
        // QKV
        if (arch.has_fused_qkv) {
            check(W(arch, i, "attn.qkv_proj.weight"));
        } else {
            check(W(arch, i, "attn.q_proj.weight"));
            check(W(arch, i, "attn.k_proj.weight"));
            // Gemma 4 «unified»: las capas globales declaran attention_k_eq_v y
            // no traen v_proj porque V sale de k_proj.  Exigirlo las marcaria
            // como incompletas estando bien formadas.
            const bool k_eq_v = gemma != nullptr &&
                                i < gemma->layers.size() &&
                                gemma->layers[i].k_eq_v();
            if (!k_eq_v) {
                check(W(arch, i, "attn.v_proj.weight"));
            }
        }
        check(W(arch, i, "attn.o_proj.weight"));
        
        // MLP
        if (arch.has_fused_gate_up) {
            check(W(arch, i, "mlp." + arch.mlp_gate_name + ".weight"));
        } else if (arch.has_gate) {
            check(W(arch, i, "mlp." + arch.mlp_gate_name + ".weight"));
            check(W(arch, i, "mlp." + arch.mlp_up_name + ".weight"));
        } else {
            check(W(arch, i, "mlp." + arch.mlp_up_name + ".weight"));
        }
        check(W(arch, i, "mlp." + arch.mlp_down_name + ".weight"));
    }
    
    if (count > 0) {
        return "Missing " + std::to_string(count) + " weight(s): " + missing.str();
    }
    return "";
}

void GraphBuilder::print_scratch_info(const Engine& engine) const {
    if (!scratch_allocated_) {
        std::cout << "GraphBuilder: no scratch allocated" << std::endl;
        return;
    }
    
    size_t total = 0;
    std::cout << "Scratch tensors:" << std::endl;
    for (const auto& name : scratch_names_) {
        auto* t = engine.tensors().get(name);
        if (t) {
            std::cout << "  " << name << " " << (t->size_bytes / 1024) << " KB" << std::endl;
            total += t->size_bytes;
        }
    }
    std::cout << "  TOTAL: " << (total / 1024 / 1024) << " MB" << std::endl;
}

// ============================================================================
// WEIGHT FUSION — Runtime concatenation of separate weights
// ============================================================================
// For models with separate Q/K/V weights, create fused qkv_proj.weight tensors.
// For models with separate gate/up weights, create fused gate_up.weight tensors.
// This turns 3 matmuls + 0 splits → 1 matmul + 1 split (net: 2 fewer kernel launches per layer).

void GraphBuilder::fuse_weights(Engine& engine, ArchDescriptor& arch, const ModelConfig& config) {
    auto& reg = engine.tensors();
    uint32_t H = config.num_attention_heads();
    uint32_t KVH = config.num_key_value_heads();
    uint32_t HD = config.head_dim();
    uint32_t D = config.hidden_size();
    uint32_t I = config.intermediate_size();
    
    // ========================================================================
    // Fuse Q+K+V → qkv_proj (if separate)
    // ========================================================================
    if (!arch.has_fused_qkv) {
        uint32_t q_dim = H * HD;
        uint32_t k_dim = KVH * HD;
        uint32_t v_dim = KVH * HD;
        uint32_t fused_dim = q_dim + k_dim + v_dim;
        
        bool all_same_dtype = true;
        DTypeID qkv_dtype = 0;
        
        for (uint32_t i = 0; i < arch.num_layers; i++) {
            std::string q_name = W(arch, i, "attn.q_proj.weight");
            std::string k_name = W(arch, i, "attn.k_proj.weight");
            std::string v_name = W(arch, i, "attn.v_proj.weight");
            
            TensorInfo* q = reg.get(q_name);
            TensorInfo* k = reg.get(k_name);
            TensorInfo* v = reg.get(v_name);
            
            if (!q || !k || !v) continue;
            
            if (i == 0) qkv_dtype = q->dtype;
            if (k->dtype != qkv_dtype || v->dtype != qkv_dtype) {
                all_same_dtype = false;
                break;
            }
        }
        
        if (all_same_dtype && qkv_dtype != 0) {
            // CRITICAL: Cannot fuse quantized tensors by simple byte concatenation!
            // HQ4.1/HQ5.1 data is organized in superblocks per-row. Concatenating
            // Q_blob + K_blob + V_blob does NOT produce a valid [Q+K+V, K] quantized tensor.
            // The dequant kernel would index into wrong rows.
            // Only fuse FP16/FP32 tensors where rows are simple contiguous memory.
            bool is_quantized = dtype_is_quantized(qkv_dtype);
            
            if (is_quantized) {
                // printf("  [FUSE] Skipping QKV fusion for quantized dtype=%s (superblock layout incompatible)\n",
                //        dtype_name(qkv_dtype));
            } else {
            // printf("  [FUSE] Fusing Q+K+V weights → qkv_proj (%d layers, dtype=%s)\n",
            //        arch.num_layers, dtype_name(qkv_dtype));
            
            for (uint32_t i = 0; i < arch.num_layers; i++) {
                std::string q_name = W(arch, i, "attn.q_proj.weight");
                std::string k_name = W(arch, i, "attn.k_proj.weight");
                std::string v_name = W(arch, i, "attn.v_proj.weight");
                std::string fused_name = W(arch, i, "attn.qkv_proj.weight");
                
                TensorInfo* q = reg.get(q_name);
                TensorInfo* k = reg.get(k_name);
                TensorInfo* v = reg.get(v_name);
                
                if (!q || !k || !v) continue;
                
                // Allocate fused tensor
                size_t fused_bytes = q->size_bytes + k->size_bytes + v->size_bytes;
                void* fused_ptr = nullptr;
                cudaMalloc(&fused_ptr, fused_bytes);
                
                // Copy Q, K, V contiguously
                uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                cudaMemcpy(dst, q->ptr, q->size_bytes, cudaMemcpyDeviceToDevice);
                dst += q->size_bytes;
                cudaMemcpy(dst, k->ptr, k->size_bytes, cudaMemcpyDeviceToDevice);
                dst += k->size_bytes;
                cudaMemcpy(dst, v->ptr, v->size_bytes, cudaMemcpyDeviceToDevice);
                
                // Register fused tensor
                TensorInfo fused;
                fused.ptr = fused_ptr;
                fused.shape = {fused_dim, (uint32_t)(q->shape.size() > 1 ? q->shape[1] : D)};
                fused.dtype = qkv_dtype;
                fused.size_bytes = fused_bytes;
                fused.owns_memory = true;
                reg.register_tensor(fused_name, fused);
            }
            
            // Fuse biases too if present
            if (arch.has_qkv_bias) {
                for (uint32_t i = 0; i < arch.num_layers; i++) {
                    std::string qb = W(arch, i, "attn.q_proj.bias");
                    std::string kb = W(arch, i, "attn.k_proj.bias");
                    std::string vb = W(arch, i, "attn.v_proj.bias");
                    std::string fb = W(arch, i, "attn.qkv_proj.bias");
                    
                    TensorInfo* q = reg.get(qb);
                    TensorInfo* k = reg.get(kb);
                    TensorInfo* v = reg.get(vb);
                    
                    if (!q || !k || !v) continue;
                    
                    size_t fused_bytes = q->size_bytes + k->size_bytes + v->size_bytes;
                    void* fused_ptr = nullptr;
                    cudaMalloc(&fused_ptr, fused_bytes);
                    
                    uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                    cudaMemcpy(dst, q->ptr, q->size_bytes, cudaMemcpyDeviceToDevice);
                    dst += q->size_bytes;
                    cudaMemcpy(dst, k->ptr, k->size_bytes, cudaMemcpyDeviceToDevice);
                    dst += k->size_bytes;
                    cudaMemcpy(dst, v->ptr, v->size_bytes, cudaMemcpyDeviceToDevice);
                    
                    TensorInfo fused;
                    fused.ptr = fused_ptr;
                    fused.shape = {fused_dim};
                    fused.dtype = q->dtype;
                    fused.size_bytes = fused_bytes;
                    fused.owns_memory = true;
                    reg.register_tensor(fb, fused);
                }
            }
            
            arch.has_fused_qkv = true;
            // printf("  [FUSE] ✓ QKV fusion complete\n");
            } // end else (non-quantized)
        }
    }
    
    // ========================================================================
    // Fuse gate+up → gate_up (if separate)
    // ========================================================================
    if (!arch.has_fused_gate_up && arch.has_gate) {
        DTypeID gate_dtype = 0;
        bool ok = true;
        
        for (uint32_t i = 0; i < arch.num_layers && ok; i++) {
            std::string g = W(arch, i, "mlp." + arch.mlp_gate_name + ".weight");
            std::string u = W(arch, i, "mlp." + arch.mlp_up_name + ".weight");
            TensorInfo* gt = reg.get(g);
            TensorInfo* ut = reg.get(u);
            if (!gt || !ut) { ok = false; break; }
            if (i == 0) gate_dtype = gt->dtype;
            if (gt->dtype != gate_dtype || ut->dtype != gate_dtype) ok = false;
        }
        
        if (ok && gate_dtype != 0) {
            bool is_quantized = dtype_is_quantized(gate_dtype);
            
            if (is_quantized) {
                // printf("  [FUSE] Skipping gate+up fusion for quantized dtype=%s\n",
                //        dtype_name(gate_dtype));
            } else {
            // printf("  [FUSE] Fusing gate+up → gate_up (%d layers, dtype=%s)\n",
            //        arch.num_layers, dtype_name(gate_dtype));
            
            for (uint32_t i = 0; i < arch.num_layers; i++) {
                std::string g_name = W(arch, i, "mlp." + arch.mlp_gate_name + ".weight");
                std::string u_name = W(arch, i, "mlp." + arch.mlp_up_name + ".weight");
                std::string fused_name = W(arch, i, "mlp.gate_up.weight");
                
                TensorInfo* gt = reg.get(g_name);
                TensorInfo* ut = reg.get(u_name);
                
                if (!gt || !ut) continue;
                
                size_t fused_bytes = gt->size_bytes + ut->size_bytes;
                void* fused_ptr = nullptr;
                cudaMalloc(&fused_ptr, fused_bytes);
                
                uint8_t* dst = static_cast<uint8_t*>(fused_ptr);
                cudaMemcpy(dst, gt->ptr, gt->size_bytes, cudaMemcpyDeviceToDevice);
                dst += gt->size_bytes;
                cudaMemcpy(dst, ut->ptr, ut->size_bytes, cudaMemcpyDeviceToDevice);
                
                uint32_t K_dim = gt->shape.size() > 1 ? gt->shape[1] : D;
                TensorInfo fused;
                fused.ptr = fused_ptr;
                fused.shape = {2 * I, K_dim};
                fused.dtype = gate_dtype;
                fused.size_bytes = fused_bytes;
                fused.owns_memory = true;
                reg.register_tensor(fused_name, fused);
            }
            
            arch.has_fused_gate_up = true;
            arch.mlp_gate_name = "gate_up";
            // printf("  [FUSE] ✓ gate_up fusion complete\n");
            } // end else (non-quantized)
        }
    }
}

} // namespace helios
