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
#include <string>
#include <vector>
#include <functional>

namespace helios {

// ============================================================================
// ACTIVATION TYPE (polimórfico - leído de ModelConfig, no hardcoded)
// ============================================================================

enum class ActivationType : uint8_t {
    SILU = 0,       // SwiGLU default
    GELU,           // Standard GELU
    GELU_NEW,       // Approximate GELU (tanh)
    RELU,           // ReLU
};

// ============================================================================
// ROPE TYPE (polimórfico - leído de ModelConfig)
// ============================================================================

enum class RoPEType : uint8_t {
    DEFAULT = 0,    // Standard rotary
    LLAMA3,         // LLaMA-3 scaled
    LINEAR,         // Linear scaling
    DYNAMIC,        // Dynamic NTK
    YARN,           // YaRN
    LONGROPE,       // LongRoPE (Phi-4)
    SU,             // SuRoPE
    NONE,           // No positional encoding
};

// ============================================================================
// KV CACHE PARAMS (optional, passed to forward builder)
// ============================================================================

struct KVCacheParams {
    std::string kv_prefix;       // "_kv" → "_kv.layer{N}.k/v"
    uint32_t cache_position;     // Current write position
    uint32_t max_cache_len;      // Maximum cache length
    // > 0: en el prefill ninguna query ve claves desde esta posición. Es la máscara de relleno
    // de un codificador (FLUX.2): los rellenos atienden solo al prompt real.
    uint32_t key_limit = 0;
};

// External tensors required only by Gemma 4 multimodal prefill. Token tensors
// are INT32 [batch, sequence], image embeddings are FP16 [soft_tokens, hidden]
// and image_positions is INT32 [soft_tokens].
// Chunk-relative [begin, end) of one image's soft tokens. Gemma 4 12B lets
// them attend to each other in both directions on sliding layers only (global
// layers stay causal, unlike Gemma 3). Empty: plain causal prefill.
struct Gemma4BidirectionalBlock {
    uint32_t begin = 0;
    uint32_t end = 0;
    bool empty() const { return end <= begin; }
};

struct Gemma4MultimodalInputNames {
    std::string embedding_tokens;
    std::string ple_identity_tokens;
    std::string image_embeddings;
    std::string image_positions;
};

// ============================================================================
// ARCHITECTURE DESCRIPTOR
// ============================================================================
// Detectado automáticamente desde los nombres de tensores en el HNF,
// enriquecido con semántica de ModelConfig.
// El GraphBuilder NO asume nada - lee lo que hay.

struct ArchDescriptor {
    std::string prefix;              // "text", "code", "vision", "cortex"
    uint32_t num_layers = 0;
    
    // --- Detectado de tensores (ground truth) ---
    
    // Attention layout
    bool has_qkv_bias = false;       // ¿Tiene q_proj.bias?
    bool has_fused_qkv = false;      // ¿Usa qkv_proj en vez de q/k/v separados?
    bool has_o_proj_bias = false;     // ¿Tiene o_proj.bias?
    bool use_qk_norm = false;        // ¿RMSNorm por-head en Q/K antes de RoPE? (Qwen3)

    // MLP layout
    bool has_gate = false;           // ¿Tiene mlp.gate? (SwiGLU)
    bool has_fused_gate_up = false;  // ¿Usa gate_up fusionado?
    bool has_mlp_bias = false;       // ¿Tiene bias en capas MLP?
    std::string mlp_up_name;         // "up" o "fc1"
    std::string mlp_down_name;       // "down" o "fc2"
    std::string mlp_gate_name;       // "gate" o "gate_up" o ""
    
    // Norm layout
    std::string pre_attn_norm;       // "ln_attn_in" o "ln1"
    std::string post_attn_norm;      // "ln_attn_out" o "ln2"
    bool norm_has_bias = false;      // LayerNorm vs RMSNorm
    
    // Global tensors (detectados, no inventados)
    std::string embedding_name;      // "token_embedding.weight" o "embed_tokens.weight"
    std::string final_norm_name;     // "final_norm.weight" o "norm.weight"
    std::string final_norm_bias;     // "final_norm.bias" o "" si no existe
    std::string lm_head_name;        // "" si tie_embeddings, "lm_head.weight" si no
    
    // --- Enriquecido desde ModelConfig ---
    
    // Activación MLP (default: SiLU para gated, GELU para non-gated)
    ActivationType activation = ActivationType::SILU;
    
    // RoPE config
    RoPEType rope_type = RoPEType::DEFAULT;
    float rope_theta = 10000.0f;
    float rope_scaling_factor = 1.0f;      // Linear/Dynamic scaling (DeepSeek=4.0)
    float partial_rotary_factor = 1.0f;    // < 1.0 para Phi-4 LongRoPE
    
    // DType para scratch tensors (match modelo)
    DTypeID compute_dtype = 0;       // 0 = auto-detect from weights

    // Familia Qwen3.5: capas de dos tipos. `layer_types` trae una letra por capa, `l` para
    // Gated DeltaNet (atención lineal con estado) y `a` para atención. Vacía = todas atención.
    std::string layer_types;
    uint32_t lin_key_heads = 0, lin_value_heads = 0, lin_key_dim = 0, lin_value_dim = 0, lin_kernel = 0;
    bool attn_output_gate = false;   // q_proj saca consulta y puerta; la salida va por su sigmoide
    bool is_linear(uint32_t layer) const { return layer < layer_types.size() && layer_types[layer] == 'l'; }
    bool has_linear() const { return layer_types.find('l') != std::string::npos; }
    // MoE por el camino general (Qwen): la MLP densa de la capa es el experto compartido.
    uint32_t moe_experts = 0, moe_top_k = 0, moe_intermediate = 0;
    bool has_moe() const { return moe_experts != 0; }
    // Qwen3.5 con torre visual: la rotación del texto usa posiciones en tres ejes, que la
    // sesión deja en _s.rope3. Con una imagen en el contexto, posición y puesto en la
    // caché dejan de coincidir.
    bool rope_axes3 = false;
    // Qwen3-VL (el codificador de Qwen-Image-2.1): las frecuencias desde este índice van al eje
    // del tiempo (3 · la sección de alto de text_mrope_section); Qwen3.5 las reparte todas.
    uint32_t rope_axes3_limit = 1u << 30;
    // Huecos por capa de la caché de expertos (expert_cache.hpp); 0 si no se usa.
    uint32_t moe_cache_slots = 0;
    uint32_t lin_channels() const { return 2 * lin_key_heads * lin_key_dim + lin_value_heads * lin_value_dim; }
    // La puerta de la norma de salida de la DeltaNet: SiLU (Qwen3.5) o sigmoide (Qwen4).
    bool lin_gate_sigmoid = false;

    // Qwen4 MoE: hyper-connections. El residual son hc_count corrientes de hc_width (el ancho
    // del modelo) y cada bloque lee una mezcla de ellas (hc_attn.*, hc_mlp.*); no hay normas de
    // capa ni norma final, que hace el último mezclador (hc_out.*). hc_lowrank es el rango de
    // la proyección que decide la mezcla.
    uint32_t hc_count = 0, hc_width = 0, hc_lowrank = 0;
    bool has_hc() const { return hc_count > 1; }
    // La PLE de n-gramas, en una sola capa lineal: el hash de los ngram-1 tokens anteriores da
    // ple_heads filas de ple_row de la tabla `ple.token_embedding`, que juntas son ple_dim.
    // ple_params son los enteros del hash, como los lee el kernel (kernels::PleParams).
    int32_t ple_layer = -1;
    uint32_t ple_ngram = 0, ple_heads = 0, ple_row = 0, ple_kernel = 0;
    std::vector<int32_t> ple_params;
    bool has_ple() const { return ple_layer >= 0; }
    uint32_t ple_dim() const { return ple_heads * ple_row; }
    // Muestras que recuerda la convolución de la PLE: (núcleo - 1) · dilatación, que es ngram.
    uint32_t ple_conv_len() const { return (ple_kernel - 1) * ple_ngram; }
};

// ============================================================================
// CACHED DECODE STATE
// ============================================================================
// Almacena el CommandBuffer del primer decode token para reutilizarlo.
// Solo se actualizan los params que cambian (cache_pos, rope_offset, seq_len).

struct CachedDecode {
    CommandBuffer cb;
    uint32_t batch_size = 0;
    uint32_t seq_len = 0;
    bool valid = false;
    
    // Índices de los commands que contienen params dependientes de cache_pos.
    // Pre-calculados en la primera build para O(K) update donde K << total commands.
    struct CachePosRef {
        size_t cmd_idx;          // Índice en cb.commands()
        std::string param_name;  // "offset", "position", "seq_len"
        enum Kind { DIRECT, PLUS_SEQ } kind;  // DIRECT=cache_pos, PLUS_SEQ=cache_pos+seq_len
    };
    std::vector<CachePosRef> refs;
    
    void invalidate() { valid = false; refs.clear(); }
};

// ============================================================================
// GRAPH BUILDER
// ============================================================================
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
