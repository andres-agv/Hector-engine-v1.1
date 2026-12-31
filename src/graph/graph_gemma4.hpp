// src/graph/graph_gemma4.hpp
// El constructor de grafos de Gemma 4: entradas, capas con caché heterogénea o compartida, el
// forward entero o por tramos y su scratch. Trabaja sobre un GraphBuilder, del que usa los
// nombres de pesos y scratch y la forma activa; se obtiene con GraphBuilder::gemma4().
//   graph_gemma4.cpp          entradas y forward, entero o por tramos
//   graph_gemma4_layer.cpp    capas y sus piezas (qkv, MoE, MLP + PLE)
//   graph_gemma4_scratch.cpp  allocate_scratch

#pragma once

#include "graph_builder.hpp"

namespace helios {

class Gemma4GraphBuilder {
public:
    explicit Gemma4GraphBuilder(GraphBuilder& base) : b_(base) {}

    // Explicit Gemma 4 scratch. Per-layer aliases carry exact GM4X shapes
    // while sharing max-sized backing allocations sequentially.
    void allocate_scratch(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t max_batch = 1,
        uint32_t max_seq = 1
    );

    // Gemma 4 input path: scaled main embedding plus complete packed PLE.
    CommandBuffer build_input(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        const std::string& input_tokens,
        uint32_t batch_size,
        uint32_t seq_len
    );

    // Multimodal prefill input. The main embedding lookup uses PAD at image
    // slots, scales normal text embeddings, then replaces only those rows with
    // projected visual embeddings. PLE identity uses its own PAD-rewritten IDs
    // while PLE context consumes the already-substituted main embeddings.
    CommandBuffer build_multimodal_input(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        const Gemma4MultimodalInputNames& names,
        uint32_t batch_size,
        uint32_t seq_len
    );

    // One exact non-shared Gemma 4 layer. Local attention is valid here only
    // while the supplied sequence does not exceed its sliding window; the
    // long-context mask and shared KV semantics belong to Phase 6.
    CommandBuffer build_single_layer(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t position_offset = 0
    );

    // Exact cached Gemma 4 layer. Non-shared layers project and update their
    // own K/V; shared layers only project Q and consume the cache alias
    // registered for their local/global source layer.
    CommandBuffer build_layer_cached(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len,
        const KVCacheParams& cache,
        Gemma4BidirectionalBlock bidirectional = {}
    );

    // Complete cached text forward for Gemma 4: scaled embedding + PLE,
    // heterogeneous/shared-KV layers, final norm, LM head and logit softcap.
    CommandBuffer build_forward_cached(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        const std::string& input_tokens,
        uint32_t batch_size,
        uint32_t seq_len,
        const KVCacheParams& cache
    );

    // Las piezas de ese forward, para repartirlo entre GPUs.
    CommandBuffer build_layers_cached(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t first_layer,
        uint32_t end_layer,
        uint32_t batch_size,
        uint32_t seq_len,
        const KVCacheParams& cache,
        Gemma4BidirectionalBlock bidirectional = {}
    );
    CommandBuffer build_head(
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t seq_len
    );

    CommandBuffer build_multimodal_forward_cached(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        const Gemma4MultimodalInputNames& names,
        uint32_t batch_size,
        uint32_t seq_len,
        const KVCacheParams& cache,
        Gemma4BidirectionalBlock bidirectional = {}
    );

    // Attention-independent tail shared by normal and shared-KV layers. This
    // permits validating double-wide MLP+PLE before Phase 6 supplies shared KV.
    CommandBuffer build_mlp_ple_tail(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len
    );

private:
    GraphBuilder& b_;

    void append_gemma4_moe_branch(
        CommandBuffer& cb,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len
    );

    // q/k/v of one Gemma 4 layer, from three GEMVs or from the fused
    // attn.qkv_proj.weight. Returns the names the following commands read: in
    // fused decode they are fixed slices of the GEMV output.
    struct Gemma4Qkv { std::string q, k, v; };
    Gemma4Qkv append_gemma4_qkv(CommandBuffer& cb, const ModelConfig& config,
                                const Gemma4Config& gemma, const ArchDescriptor& arch,
                                uint32_t layer_idx, uint32_t batch_size, uint32_t seq_len,
                                bool with_kv);

    // mlp_input_normed: the caller already left rmsnorm(hidden)*ln_mlp_in in
    // _scratch.normed (fused into the attention residual).
    void append_gemma4_mlp_ple_tail(
        CommandBuffer& cb,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len,
        bool mlp_input_normed = false
    );

    static std::string S(const std::string& name) { return GraphBuilder::S(name); }
    static std::string expert_cache_name(const ArchDescriptor& arch, uint32_t layer, const std::string& part) {
        return GraphBuilder::expert_cache_name(arch, layer, part);
    }
    static std::string G4(uint32_t layer, const std::string& name) { return GraphBuilder::G4(layer, name); }
    std::string W(const ArchDescriptor& arch, uint32_t layer, const std::string& component) const {
        return b_.W(arch, layer, component);
    }
    std::string WG(const ArchDescriptor& arch, const std::string& name) const { return b_.WG(arch, name); }
    void set_active_scratch_shape(Engine& engine, uint32_t batch_size, uint32_t seq_len) {
        b_.set_active_scratch_shape(engine, batch_size, seq_len);
    }
};

}  // namespace helios
