// src/graph_scratch.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: memoria de trabajo
// ============================================================================
// Reserva y libera los buffers de trabajo (scratch) del grafo general (el de Gemma 4 está en
// graph_gemma4_scratch.cpp),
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
    if (engine.config().attention.flash_decode && B == 1) {
        const auto count = static_cast<uint32_t>(kernels::attention_flash_decode_workspace_bytes(
            H, HD, kFlashDecodeSplits) / sizeof(float));
        engine.tensors().allocate_and_register(S("flash_partials"), {count}, dtype::FP32());
        scratch_names_.push_back(S("flash_partials"));
    }
    flash_decode_ = engine.config().attention.flash_decode && B == 1;
    flash_decode_min_seq_ = engine.config().attention.flash_decode_min_seq;
    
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
        if (arch.moe_shared_scratch) {
            // MiniCPM5: el experto compartido es más estrecho que la MLP densa y la matmul toma
            // K de la forma de su entrada.
            const uint32_t Is = arch.moe_shared_intermediate;
            alloc("sh_gate", {B, L, Is});
            alloc("sh_up", {B, L, Is});
            alloc("sh_h", {B, L, Is});
        }
        const std::vector<uint16_t> ones(E, 0x3C00);
        if (cudaMemcpy(engine.tensors().get(S("moe_ones"))->ptr, ones.data(), E * sizeof(uint16_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("GraphBuilder: no pude inicializar la escala del MoE");
        }
    }

    if (arch.has_hc()) qwen4().allocate_scratch(engine, arch, B, L);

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
