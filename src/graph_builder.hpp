// src/graph_builder.hpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder
// ============================================================================
// Genera CommandBuffers para forward pass de cualquier transformer.
// 
// DISEÑO POLIMÓRFICO:
//   - ArchDescriptor detectado desde tensores reales (nunca inventa nombres)
//   - ModelConfig consultado para semántica (activación, rope_type, dtype)
//   - Un solo build path para cached y non-cached (sin duplicación)
//   - Scratch dtype parametrizado desde modelo
//
// Data flow genérico (por capa):
//   hidden → pre_norm → normed
//   normed → QKV (separado o fusionado) → +bias?
//   Q, K → RoPE (según tipo)
//   [opcional: KV cache update]
//   Q, K, V → Attention → attn_out
//   attn_out → o_proj → attn_proj
//   hidden + attn_proj → residual
//   residual → post_norm → normed2
//   normed2 → MLP (según variante) → mlp_out
//   residual + mlp_out → hidden (next layer)
//

#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "graph_types.hpp"
#include <string>
#include <vector>
#include <functional>

namespace helios {

// ============================================================================
// GRAPH BUILDER
// ============================================================================
// Los tipos que usa (ArchDescriptor, KVCacheParams...) están en graph_types.hpp.
// La implementación va partida por responsabilidad:
//   graph_builder.cpp       nombres, activaciones, build_forward(_reuse), build_layer,
//                           salida y validación
//   graph_detect.cpp        detect_architecture
//   graph_scratch.cpp       allocate_scratch, allocate_gemma4_scratch, free_scratch,
//                           set_active_scratch_shape
//   graph_blocks.cpp        bloques de atención, lineal (Qwen3.5) y MLP
//   graph_gemma4.cpp        entradas y forward de Gemma 4, entero o por tramos
//   graph_gemma4_layer.cpp  capas de Gemma 4 y sus piezas (qkv, MoE, MLP + PLE)
//   graph_qwen4.cpp         hyper-connections y PLE de n-gramas del Qwen4
//   graph_fuse.cpp          fuse_weights

class GraphBuilder {
public:
    GraphBuilder() = default;
    
    // ========================================================================
    // ARCHITECTURE DETECTION
    // ========================================================================
    
    // Detectar arquitectura desde tensores cargados + enriquecer con config
    // Llamar DESPUÉS de load_block()
    // Con el modelo repartido entre GPUs el motor solo tiene las primeras capas: se le
    // dice cuántas son en total con `known_layers`, en vez de contarlas.
    ArchDescriptor detect_architecture(
        const Engine& engine,
        const std::string& prefix,
        const ModelConfig& config = ModelConfig{},
        uint32_t known_layers = 0
    ) const;
    
    // ========================================================================
    // SCRATCH ALLOCATION
    // ========================================================================
    
    void allocate_scratch(
        Engine& engine,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t max_batch = 1,
        uint32_t max_seq = 1
    );

    // Explicit Gemma 4 scratch. Per-layer aliases carry exact GM4X shapes
    // while sharing max-sized backing allocations sequentially.
    void allocate_gemma4_scratch(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t max_batch = 1,
        uint32_t max_seq = 1
    );
    
    void free_scratch(Engine& engine);
    
    bool is_allocated() const { return scratch_allocated_; }
    
    // ========================================================================
    // WEIGHT FUSION (runtime optimization)
    // ========================================================================
    // For models with separate Q/K/V and gate/up weights, concatenate them
    // into fused tensors at load time. This reduces 3 matmuls → 1 matmul + split.
    // Must be called AFTER detect_architecture, BEFORE allocate_scratch.
    // Modifies arch in-place to reflect the fusion.
    
    void fuse_weights(Engine& engine, ArchDescriptor& arch, const ModelConfig& config);
    
    // ========================================================================
    // FORWARD PASS (unificado)
    // ========================================================================
    
    // Forward completo: embedding → layers → final_norm → logits
    // Si cache != nullptr, usa KV cache autoregresivo
    CommandBuffer build_forward(
        Engine& engine,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        const std::string& input_tokens,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t position_offset = 0,
        const KVCacheParams* cache = nullptr
    );
    
    // ========================================================================
    // FORWARD PASS CON REUSE (decode optimizado)
    // ========================================================================
    // Primera llamada decode: build completo + cachea CB + indexa refs.
    // Siguientes: solo actualiza cache_pos params. Retorna ref (no copia).
    
    const CommandBuffer& build_forward_reuse(
        Engine& engine,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        const std::string& input_tokens,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t position_offset = 0,
        const KVCacheParams* cache = nullptr
    );
    
    // Invalidar cache de decode (llamar si cambia modelo, config, o prefill)
    void invalidate_decode_cache() { cached_decode_.invalidate(); }
    
    // Gemma 4 input path: scaled main embedding plus complete packed PLE.
    CommandBuffer build_gemma4_input(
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
    CommandBuffer build_gemma4_multimodal_input(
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
    CommandBuffer build_gemma4_single_layer(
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
    CommandBuffer build_gemma4_layer_cached(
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
    CommandBuffer build_gemma4_forward_cached(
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
    CommandBuffer build_gemma4_layers_cached(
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
    CommandBuffer build_gemma4_head(
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t seq_len
    );

    CommandBuffer build_gemma4_multimodal_forward_cached(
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
    CommandBuffer build_gemma4_mlp_ple_tail(
        Engine& engine,
        const ModelConfig& config,
        const Gemma4Config& gemma,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len
    );
    
    // El forward por piezas, para quien necesite mirar entre capas (herramientas de volcado):
    // el embedding, una capa con su residual ya sumado en `hidden`, y la norma final con la
    // cabeza. Encadenadas dan lo mismo que build_forward.
    CommandBuffer build_embedding_only(const ArchDescriptor& arch, const std::string& input_tokens) {
        CommandBuffer cb;
        input_tokens_ = input_tokens;
        cb.add_embedding(S("hidden"), input_tokens, WG(arch, arch.embedding_name));
        return cb;
    }
    CommandBuffer build_layer_only(const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer,
                                   uint32_t batch_size, uint32_t seq_len, const KVCacheParams& cache) {
        CommandBuffer cb;
        build_layer(cb, config, arch, layer, batch_size, seq_len, cache.cache_position, &cache);
        return cb;
    }
    // Lo mismo por tramos y con caché, para repartir un modelo entre dos GPUs: la entrada
    // y las capas [first, end) de cada motor, y la cabeza. Ajustan la forma activa de sus
    // scratch, como build_forward. Encadenados dan build_forward_cached.
    CommandBuffer build_span_input(Engine& engine, const ArchDescriptor& arch, const std::string& input_tokens,
                                   uint32_t batch_size, uint32_t seq_len) {
        set_active_scratch_shape(engine, batch_size, seq_len);
        return build_embedding_only(arch, input_tokens);
    }
    CommandBuffer build_span_layers(Engine& engine, const ModelConfig& config, const ArchDescriptor& arch,
                                    uint32_t first, uint32_t end, uint32_t batch_size, uint32_t seq_len,
                                    const KVCacheParams& cache) {
        set_active_scratch_shape(engine, batch_size, seq_len);
        CommandBuffer cb;
        for (uint32_t layer = first; layer < end; ++layer) {
            build_layer(cb, config, arch, layer, batch_size, seq_len, cache.cache_position, &cache);
        }
        return cb;
    }
    CommandBuffer build_head_only(const ModelConfig& config, const ArchDescriptor& arch, uint32_t seq_len) {
        CommandBuffer cb;
        if (arch.has_hc()) build_hc_mixer(cb, config, arch, WG(arch, "hc_out."), false, seq_len);
        else cb.add_rmsnorm(S("normed"), S("hidden"), WG(arch, arch.final_norm_name), config.rms_norm_eps());
        cb.add_matmul(S("logits"), S("normed"), WG(arch, arch.lm_head_name.empty() ? arch.embedding_name : arch.lm_head_name));
        cb.commands().back().set("seq_len", (uint32_t)1);
        if (seq_len > 1) cb.commands().back().set("row_offset", seq_len - 1);
        return cb;
    }

    // Qwen3.5: cómo se llaman, en el registro de tensores, el estado recurrente y el de la
    // convolución de una capa lineal. Los reserva quien sea dueño de la sesión, como la caché.
    // Los tensores de la caché de expertos de una capa: gate_up, down, map y record.
    static std::string expert_cache_name(const ArchDescriptor& arch, uint32_t layer, const std::string& part) {
        return arch.prefix + ".layer" + std::to_string(layer) + ".moe.cache." + part;
    }
    static std::string linear_state_name(const std::string& kv_prefix, uint32_t layer);
    static std::string linear_conv_name(const std::string& kv_prefix, uint32_t layer);
    // Qwen4: el estado de la PLE de su capa, la convolución y la historia de los n-gramas.
    static std::string ple_conv_name(const std::string& kv_prefix, uint32_t layer);
    static std::string ple_history_name(const std::string& kv_prefix, uint32_t layer);

    // ========================================================================
    // BACKWARD COMPAT WRAPPER
    // ========================================================================
    
    // Forward con cache (old signature → delegates to unified build_forward)
    CommandBuffer build_forward_cached(
        Engine& engine,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        const std::string& input_tokens,
        uint32_t batch_size,
        uint32_t seq_len,
        const std::string& kv_prefix,
        uint32_t cache_position,
        uint32_t max_cache_len
    ) {
        KVCacheParams cache{kv_prefix, cache_position, max_cache_len};
        return build_forward(engine, config, arch, input_tokens,
                           batch_size, seq_len, cache_position, &cache);
    }
    
    // ========================================================================
    // OUTPUT ACCESS
    // ========================================================================
    
    // HELIOS_FUSE_KV_ROPE=1: qk_norm_rope escribe tambien el KV cache y se
    // ahorra un lanzamiento por capa. Medido en 151 us/token sobre Qwen3-4B.
    bool fuse_kv_into_rope_ = [] {
        const char* e = getenv("HELIOS_FUSE_KV_ROPE");
        return e && e[0] == '1';
    }();
    bool flash_decode_ = false;          // workspace reserved by allocate_scratch
    uint32_t flash_decode_min_seq_ = 0;

    TensorInfo* get_logits(Engine& engine) const;
    
    // ========================================================================
    // VALIDATION
    // ========================================================================
    
    /// `gemma` es opcional: cuando se pasa, las capas con attention_k_eq_v
    /// dejan de exigir v_proj (no lo tienen, reutilizan k_proj).  Sin el, el
    /// comportamiento es exactamente el de siempre.
    std::string validate_weights(
        const Engine& engine,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        const Gemma4Config* gemma = nullptr
    ) const;
    
    void print_scratch_info(const Engine& engine) const;

private:
    // ========================================================================
    // LAYER BUILDERS (un solo path, polimórfico)
    // ========================================================================
    
    // Attention block: norm → QKV → RoPE → [cache?] → attention → o_proj → residual
    // cache puede ser nullptr (no-cache) o apuntar a KVCacheParams (autoregresivo)
    void build_attention_block(
        CommandBuffer& cb,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len,
        uint32_t position_offset,
        const KVCacheParams* cache
    );
    
    // Capa Gated DeltaNet (Qwen3.5): norm → proyecciones → convolución → regla delta → out.
    // Deja `attn_proj`, como la de atención. Necesita `cache`: el estado es de la sesión.
    void build_linear_block(
        CommandBuffer& cb,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t seq_len,
        const KVCacheParams* cache
    );

    // MLP block: norm → MLP variant → residual
    void build_mlp_block(
        CommandBuffer& cb,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len
    );

    // Una capa entera: su bloque (atención o lineal) y la MLP, con el residual sumado. Con
    // hyper-connections (Qwen4) añade los mezcladores, las inyecciones y la PLE de su capa.
    void build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                     uint32_t batch_size, uint32_t seq_len, uint32_t position_offset, const KVCacheParams* cache);
    // Qwen4: un mezclador de las corrientes de `hc` con los pesos `base` + norm, down, up (e
    // inject). Deja la entrada del bloque en `normed` y, con `inject`, el peso de cada
    // corriente en `hc_inj`.
    void build_hc_mixer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                        const std::string& base, bool inject, uint32_t seq_len);
    // Qwen4: suma a cada corriente de `hc` la salida `block` del bloque por su peso.
    void build_hc_inject(CommandBuffer& cb, const ArchDescriptor& arch, const std::string& block);
    // Qwen4: la PLE de n-gramas de su capa, sumada a `hc` antes del primer mezclador.
    void build_ple(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                   uint32_t batch_size, uint32_t seq_len, const KVCacheParams* cache);
    // Qwen4 (graph_qwen4.cpp): lo que leen detect_architecture y allocate_scratch.
    static void detect_qwen4(const Engine& engine, const std::string& prefix, const ModelConfig& config,
                             ArchDescriptor& arch);
    void allocate_qwen4_scratch(Engine& engine, const ArchDescriptor& arch, uint32_t batch, uint32_t seq);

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
    
    // ========================================================================
    // ACTIVATION (polimórfico dispatch)
    // ========================================================================
    
    void add_activation(
        CommandBuffer& cb,
        const std::string& dst,
        const std::string& src,
        ActivationType type
    );
    
    // Fused activation × mul: act(gate) * up → dst
    void add_gated_activation(
        CommandBuffer& cb,
        const std::string& dst,
        const std::string& gate,
        const std::string& up,
        ActivationType type
    );
    
    // ========================================================================
    // NAMING (basado en arch descriptor, no hardcoded)
    // ========================================================================
    
    std::string W(const ArchDescriptor& arch, uint32_t layer, 
                  const std::string& component) const;
    std::string WG(const ArchDescriptor& arch, const std::string& name) const;
    static std::string S(const std::string& name);
    static std::string G4(uint32_t layer, const std::string& name);
    void set_active_scratch_shape(Engine& engine, uint32_t batch_size,
                                  uint32_t seq_len);
    
    // ========================================================================
    // STATE
    // ========================================================================
    
    bool scratch_allocated_ = false;
    // Gemma 4 layers whose q|k|v or gate|up the loader fused (HELIOS_FUSE_QKV).
    std::vector<char> g4_fused_qkv_, g4_fused_gate_up_;
    uint32_t alloc_batch_ = 0;
    uint32_t alloc_seq_ = 0;
    // Los ids del paso, para la PLE del Qwen4 (que los vuelve a leer en su capa).
    std::string input_tokens_ = "input_tokens";
    std::vector<std::string> scratch_names_;
    std::vector<std::string> scratch_view_names_;
    
    // Decode cache para CommandBuffer reuse
    CachedDecode cached_decode_;
};

} // namespace helios
