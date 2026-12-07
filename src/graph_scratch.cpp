// src/graph_scratch.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: memoria de trabajo
// ============================================================================
// Reserva y libera los buffers de trabajo (scratch) del grafo general y de Gemma 4,
// y ajusta su forma activa a la tanda de cada paso.

#include "graph_builder.hpp"
#include "graph_builder_internal.hpp"
#include "../kernels/kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace helios {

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

} // namespace helios
