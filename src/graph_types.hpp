// src/graph_types.hpp
// Los tipos que describen un modelo para GraphBuilder: la arquitectura detectada desde el HNF
// (ArchDescriptor), los parámetros de la caché KV, las entradas multimodales de Gemma 4 y el
// decode reutilizable. Van aparte para que graph_builder.hpp sea solo la clase.

#pragma once

#include "command.hpp"
#include "dtype.hpp"
#include <cstdint>
#include <string>
#include <vector>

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
    // MiniCPM5: las primeras capas llevan una MLP densa en vez del MoE (`moe_layers`, una por capa;
    // vacío = todas MoE), el experto compartido entra sin puerta y es más estrecho que esa MLP (sus
    // propios búferes, `sh_*`), y el enrutador es el sigmoide con sesgo de Inkling 2.
    std::vector<bool> moe_layers;
    bool moe_shared_gate = true;
    bool moe_shared_scratch = false;
    uint32_t moe_shared_intermediate = 0;
    bool moe_sigmoid = false;
    float moe_route_scale = 1.0f;
    bool layer_has_moe(uint32_t layer) const {
        if (has_mtp() && layer == mtp_layer) return has_moe();
        return has_moe() && (moe_layers.empty() || (layer < moe_layers.size() && moe_layers[layer]));
    }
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
    // Qwen4: el indexador QSA de las capas de atención (kernels/qsa.cu). Cada consulta mira
    // qsa_budget tokens en grupos de qsa_ratio, elegidos por qsa_heads cabezas de qsa_dim.
    // qsa_budget 0: sin QSA (o apagado con HELIOS_QSA=no).
    uint32_t qsa_budget = 0, qsa_ratio = 0, qsa_heads = 0, qsa_dim = 0;
    bool has_qsa() const { return qsa_budget > 0; }
    // Qwen4: la capa MTP (pesos `mtp.*`), que propone el token después del siguiente. En el grafo
    // es la capa `mtp_layer` (= num_layers): su KV y su estado QSA van con ese número, y W() da
    // sus pesos. 0: el HNF no la trae (o HELIOS_MTP=no).
    uint32_t mtp_layer = 0;
    bool has_mtp() const { return mtp_layer > 0; }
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

}  // namespace helios
