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
//   graph_scratch.cpp       allocate_scratch, free_scratch,
//                           set_active_scratch_shape
//   graph_blocks.cpp        bloques de atención, lineal (Qwen3.5) y MLP
//   Gemma 4 va en su clase, Gemma4GraphBuilder (graph_gemma4.hpp).
//   graph_qwen4.cpp         Qwen4GraphBuilder: hyper-connections y PLE de n-gramas del Qwen4
//   graph_fuse.cpp          fuse_weights

class Gemma4GraphBuilder;
class Qwen4GraphBuilder;

// Los tensores que mira la detección: los de un motor o, con el modelo repartido entre dos
// GPUs, los de los dos juntos. Cada motor solo carga sus capas; mirar solo la principal daba
// por densas las MoE de la otra tarjeta (2026-12-10) y no veía las capas que caen allí.
class TensorLookup {
public:
    explicit TensorLookup(const Engine& primary, const Engine* secondary = nullptr)
        : primary_(primary), secondary_(secondary) {}
    const TensorInfo* get(const std::string& name) const;
    bool exists(const std::string& name) const { return get(name) != nullptr; }
    // Si hay algún tensor cuyo nombre empiece por `prefix`.
    bool any_with_prefix(const std::string& prefix) const;
private:
    const Engine& primary_;
    const Engine* secondary_;
};

class GraphBuilder {
    friend class Gemma4GraphBuilder;
    friend class Qwen4GraphBuilder;
public:
    GraphBuilder() = default;
    
    // ========================================================================
    // ARCHITECTURE DETECTION
    // ========================================================================
    
    // Detectar arquitectura desde tensores cargados + enriquecer con config
    // Llamar DESPUÉS de load_block()
    // Con el modelo repartido entre dos GPUs se le pasa también el motor de la segunda
    // (`secondary`): cada uno tiene solo sus capas y se detecta sobre los dos juntos.
    ArchDescriptor detect_architecture(
        const Engine& engine,
        const std::string& prefix,
        const ModelConfig& config = ModelConfig{},
        const Engine* secondary = nullptr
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

    // Gemma 4 tiene su propio constructor de grafos (graph_gemma4.hpp) sobre este GraphBuilder.
    Gemma4GraphBuilder gemma4();
    // El Qwen4 (graph_qwen4.hpp): su capa y su cabeza.
    Qwen4GraphBuilder qwen4();
    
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
    // La cabeza sobre todas las filas, para medir (herramientas de logits): la norma final deja
    // `normed` [seq_len, H]; después, por tandas, las filas [first, first + rows) a `out` [1, rows, V].
    CommandBuffer build_final_norm_only(const ModelConfig& config, const ArchDescriptor& arch, uint32_t seq_len) {
        CommandBuffer cb;
        build_final_norm(cb, config, arch, seq_len);
        return cb;
    }
    CommandBuffer build_logits_rows(const ArchDescriptor& arch, uint32_t first, uint32_t rows, const std::string& out) {
        CommandBuffer cb;
        cb.add_matmul(out, S("normed"), WG(arch, arch.lm_head_name.empty() ? arch.embedding_name : arch.lm_head_name));
        cb.commands().back().set("seq_len", rows);
        cb.commands().back().set("row_offset", first);
        return cb;
    }
    CommandBuffer build_head_only(const ModelConfig& config, const ArchDescriptor& arch, uint32_t seq_len) {
        CommandBuffer cb;
        build_final_norm(cb, config, arch, seq_len);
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
    
    // Un paso de la capa MTP del Qwen4 en `cache_position`, tras el del modelo (o tras otro del
    // MTP), con el token siguiente en `_s.mtp_tokens`. Deja la propuesta en los logits.
    CommandBuffer build_mtp(Engine& engine, const ModelConfig& config, const ArchDescriptor& arch,
                            const std::string& kv_prefix, uint32_t cache_position, uint32_t max_cache_len,
                            uint32_t seq_len = 1);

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
    
    // Attention block: QKV (de `normed`) → RoPE → [cache?] → attention → o_proj (`attn_proj`)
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
    
    // Capa Gated DeltaNet (Qwen3.5): proyecciones de `normed` → convolución → regla delta → out.
    // Deja `attn_proj`, como la de atención. Necesita `cache`: el estado es de la sesión.
    void build_linear_block(
        CommandBuffer& cb,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t seq_len,
        const KVCacheParams* cache
    );

    // MLP block: de `normed` a `mlp_out`, según la variante
    void build_mlp_block(
        CommandBuffer& cb,
        const ModelConfig& config,
        const ArchDescriptor& arch,
        uint32_t layer_idx,
        uint32_t batch_size,
        uint32_t seq_len
    );

    // Una capa entera: norma, su bloque (atención o lineal), norma con el residual, la MLP y el
    // residual. Los bloques no llevan norma ni residual: el Qwen4 los compone a su manera
    // (Qwen4GraphBuilder::build_layer, que es a quien pasa la capa si el modelo lo es).
    //
    // Con `next_norm`, el residual del final va en el mismo kernel que esa norma (la de entrada
    // de la capa siguiente, o la final): deja `hidden` y también `normed`. Con `normed_ready`, la
    // capa se salta su norma de entrada porque la anterior ya la dejó hecha.
    void build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                     uint32_t batch_size, uint32_t seq_len, uint32_t position_offset, const KVCacheParams* cache,
                     const std::string* next_norm = nullptr, bool normed_ready = false);
    // El nombre de la norma que fusionaría el residual de la capa `layer_idx` (la de entrada de
    // la siguiente o la final), o vacío si esta arquitectura no lo admite.
    std::string fused_norm_after(const ArchDescriptor& arch, uint32_t layer_idx) const;
    // La norma final, de `hidden` a `normed` (en el Qwen4, su último mezclador).
    void build_final_norm(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t seq_len);

    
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
    // El indexador QSA del Qwen4 en una capa de atención (graph_blocks.cpp).
    void build_qsa(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                   uint32_t seq_len, const KVCacheParams& cache);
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

#include "graph_gemma4.hpp"
#include "graph_qwen4.hpp"
