// hnf_gemma4_config.hpp
// Extensiones de Gemma 4 en la configuración binaria (GM4X de texto, GM4V de visión)
// y la configuración ya leída que usa el motor. Las lee hnf_loader_gemma4.cpp.

#pragma once

#include "hnf_format.hpp"

#include <cstdint>
#include <vector>

namespace helios {

#pragma pack(push, 1)

// Fixed Gemma 4 vision extension. ExecutionHintsBin.reserved[12..16] stores
// its offset and reserved[16..20] its size. It intentionally does not reuse
// the GM4X text-extension pointer.
struct Gemma4VisionExtensionBin {
    char     magic[4];
    uint16_t version;
    uint16_t record_size;
    uint32_t flags;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t position_embedding_size;
    uint32_t pooling_kernel_size;
    uint32_t max_soft_tokens;
    uint32_t projection_dim;
    uint32_t patch_size;
    int32_t  image_token_id;
    int32_t  boi_token_id;
    int32_t  eoi_token_id;
    int32_t  pad_token_id;
    float    rope_theta;
    float    attention_scale;
    float    rms_norm_eps;
    float    rescale_factor;
    uint32_t resize_multiple;
    uint32_t resample;
    uint32_t activation;
    uint32_t patch_order;
    uint32_t position_order;
    uint32_t reserved;
};
static_assert(sizeof(Gemma4VisionExtensionBin) == 96,
              "Gemma4VisionExtensionBin must be 96 bytes");

// Gemma 4 extension stored inside block 0xB. The parent hint header points to
// this structure through reserved[0..8] and carries a second "GM4X" marker in
// reserved[8..12]. All fields are little-endian on disk.
struct Gemma4ExtensionHeaderBin {
    char     magic[4];
    uint16_t version;
    uint16_t layer_record_size;
    uint32_t layer_count;
    uint32_t flags;
    uint32_t global_head_dim;
    uint32_t ple_hidden_size;
    uint32_t num_kv_shared_layers;
    uint32_t reserved;
};
static_assert(sizeof(Gemma4ExtensionHeaderBin) == 32,
              "Gemma4ExtensionHeaderBin must be 32 bytes");

struct Gemma4LayerConfigBin {
    uint32_t attention_kind;         // 0=sliding, 1=full
    uint32_t sliding_window;
    uint32_t head_dim;
    uint32_t intermediate_size;
    uint32_t rope_type;              // ExecRoPEType
    uint32_t flags;
    float    rope_theta;
    float    partial_rotary_factor;
    int32_t  kv_share_group;         // -1 until sharing groups are assigned
    // KV heads DE ESTA CAPA.  Gemma 4 «unified» mezcla GQA en las deslizantes
    // con una sola KV head en las globales.  0 = el HNF es anterior a este
    // campo y manda el valor global del TextModelConfig.
    uint32_t num_kv_heads;
};
static_assert(sizeof(Gemma4LayerConfigBin) == 40,
              "Gemma4LayerConfigBin must be 40 bytes");

// GM4X v2 describes the MoE experts. The v1 header is kept as a prefix, with
// base.reserved holding the size of this header.
struct Gemma4ExtensionV2HeaderBin {
    Gemma4ExtensionHeaderBin base;
    uint32_t descriptor_size;
    uint32_t descriptors_per_layer;
    uint64_t extension_size;
    uint32_t expert_order;           // 1 = packed by expert
    uint32_t gate_up_order;          // 1 = gate before up inside each expert
    uint64_t reserved;
};
static_assert(sizeof(Gemma4ExtensionV2HeaderBin) == 64,
              "Gemma4ExtensionV2HeaderBin must be 64 bytes");

// Physical columns are the logical ones rounded up to 256; the extra columns
// are zeros and the engine must feed zeros in the matching input tail.
struct Gemma4MoeMatrixBin {
    uint32_t role;                   // Gemma4MoeRole
    uint32_t storage;                // Gemma4MoeStorage
    uint32_t rows;
    uint32_t logical_cols;
    uint32_t physical_rows;
    uint32_t physical_cols;
    uint32_t experts;
    uint32_t layout;                 // 0=float, 1=HQ44, 2=HQ8, 3=HQ52
    uint64_t row_bytes;
    uint64_t expert_stride;
};
static_assert(sizeof(Gemma4MoeMatrixBin) == 48,
              "Gemma4MoeMatrixBin must be 48 bytes");

struct Gemma4LayerConfigV2Bin {
    Gemma4LayerConfigBin base;
    uint32_t experts;
    uint32_t top_k;
    uint32_t intermediate_size;
    uint32_t descriptor_mask;        // Bit (role - 1) set per matrix present
    uint32_t descriptor_count;
    uint32_t reserved;
    Gemma4MoeMatrixBin gate_up;
    Gemma4MoeMatrixBin down;
    Gemma4MoeMatrixBin shared_down;
};
static_assert(sizeof(Gemma4LayerConfigV2Bin) == 208,
              "Gemma4LayerConfigV2Bin must be 208 bytes");

#pragma pack(pop)

enum Gemma4MoeRole : uint32_t {
    GEMMA4_MOE_ROLE_GATE_UP = 1,
    GEMMA4_MOE_ROLE_DOWN = 2,
    GEMMA4_MOE_ROLE_SHARED_DOWN = 3,
};

enum Gemma4MoeStorage : uint32_t {
    GEMMA4_MOE_STORAGE_FP16 = 0,
    GEMMA4_MOE_STORAGE_BF16 = 1,
    GEMMA4_MOE_STORAGE_FP32 = 2,
    GEMMA4_MOE_STORAGE_HQ44 = 3,
    GEMMA4_MOE_STORAGE_HQ8 = 4,     // solo down compartido: los kernels MoE leen FP16, HQ44 o HQ52
    GEMMA4_MOE_STORAGE_HQ52 = 5,    // 184 B por 256 columnas, como el hq52 denso
};

constexpr uint32_t GEMMA4_EXT_FLAG_PLE              = (1u << 0);
constexpr uint32_t GEMMA4_EXT_FLAG_LAYER_SCALAR     = (1u << 1);
constexpr uint32_t GEMMA4_EXT_FLAG_LOGIT_SOFTCAP    = (1u << 2);
constexpr uint32_t GEMMA4_EXT_FLAG_SHARED_KV        = (1u << 3);
constexpr uint32_t GEMMA4_EXT_FLAG_DOUBLE_WIDE_MLP  = (1u << 4);
constexpr uint32_t GEMMA4_EXT_FLAG_FOUR_NORM_BLOCK  = (1u << 5);
constexpr uint32_t GEMMA4_EXT_FLAG_MOE              = (1u << 6);

// Flags de Gemma4LayerConfigBin.flags (por CAPA, no confundir con los EXT del
// modelo).  Bit 0: la capa no tiene v_proj y reutiliza la proyeccion K como V
// (`attention_k_eq_v`).
constexpr uint32_t GEMMA4_LAYER_FLAG_K_EQ_V = (1u << 0);

constexpr uint32_t GEMMA4_VISION_FLAG_CLIPPED_LINEARS  = (1u << 0);
constexpr uint32_t GEMMA4_VISION_FLAG_STANDARDIZE      = (1u << 1);
constexpr uint32_t GEMMA4_VISION_FLAG_DYNAMIC_TOKENS   = (1u << 2);
constexpr uint32_t GEMMA4_VISION_FLAG_LEARNED_XY_POS   = (1u << 3);
constexpr uint32_t GEMMA4_VISION_FLAG_ROPE_2D          = (1u << 4);
constexpr uint32_t GEMMA4_VISION_FLAG_NONCAUSAL        = (1u << 5);
constexpr uint32_t GEMMA4_VISION_FLAG_CONVERT_RGB      = (1u << 6);
constexpr uint32_t GEMMA4_VISION_FLAG_RESCALE          = (1u << 7);
constexpr uint32_t GEMMA4_VISION_FLAG_RESIZE           = (1u << 8);
constexpr uint32_t GEMMA4_VISION_FLAG_NORMALIZE        = (1u << 9);
constexpr uint32_t GEMMA4_VISION_FLAG_ANTIALIAS        = (1u << 10);
constexpr uint32_t GEMMA4_VISION_FLAG_QK_NORM_WEIGHTED = (1u << 11);
constexpr uint32_t GEMMA4_VISION_FLAG_V_NORM_WEIGHTLESS = (1u << 12);
constexpr uint32_t GEMMA4_VISION_FLAG_POOL_NORM_WEIGHTLESS = (1u << 13);
constexpr uint32_t GEMMA4_VISION_FLAG_POOL_FP32_SQRT_HIDDEN = (1u << 14);
constexpr uint32_t GEMMA4_VISION_FLAG_INPUT_MINUS_ONE_ONE = (1u << 15);

struct Gemma4MoeMatrix {
    uint32_t storage = GEMMA4_MOE_STORAGE_FP16;
    uint32_t rows = 0;
    uint32_t logical_cols = 0;
    uint32_t physical_cols = 0;
    uint32_t experts = 0;
    uint64_t row_bytes = 0;
    uint64_t expert_stride = 0;

    uint64_t expert_offset(uint32_t expert) const {
        return uint64_t{expert} * expert_stride;
    }
};

struct Gemma4LayerConfig {
    uint32_t attention_kind = 0;
    uint32_t sliding_window = 0;
    uint32_t head_dim = 0;
    uint32_t intermediate_size = 0;
    uint32_t rope_type = ROPE_DEFAULT;
    uint32_t flags = 0;
    float rope_theta = 10000.0f;
    float partial_rotary_factor = 1.0f;
    int32_t kv_share_group = -1;
    uint32_t num_kv_heads = 0;   // 0 = usar el valor global del modelo
    // Solo con GM4X v2.
    Gemma4MoeMatrix moe_gate_up;
    Gemma4MoeMatrix moe_down;
    Gemma4MoeMatrix moe_shared_down;

    bool is_global_attention() const { return attention_kind == 1; }
    bool k_eq_v() const { return (flags & GEMMA4_LAYER_FLAG_K_EQ_V) != 0; }
    /// KV heads efectivos: los de la capa si el HNF los trae, si no el global.
    uint32_t kv_heads_or(uint32_t global) const {
        return num_kv_heads != 0 ? num_kv_heads : global;
    }
};

struct Gemma4Config {
    uint16_t version = 0;
    uint32_t flags = 0;
    uint32_t global_head_dim = 0;
    uint32_t ple_hidden_size = 0;
    uint32_t num_kv_shared_layers = 0;
    // Expertos por capa, expertos usados por token y filas de la matriz gate/up.
    uint32_t moe_experts = 0;
    uint32_t moe_top_k = 0;
    uint32_t moe_intermediate_size = 0;
    std::vector<Gemma4LayerConfig> layers;

    bool has_flag(uint32_t flag) const { return (flags & flag) != 0; }
};

struct Gemma4VisionConfig {
    uint16_t version = 0;
    uint32_t flags = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t position_embedding_size = 0;
    uint32_t pooling_kernel_size = 0;
    uint32_t max_soft_tokens = 0;
    uint32_t projection_dim = 0;
    uint32_t patch_size = 0;
    int32_t image_token_id = -1;
    int32_t boi_token_id = -1;
    int32_t eoi_token_id = -1;
    int32_t pad_token_id = -1;
    float rope_theta = 0.0f;
    float attention_scale = 0.0f;
    float rms_norm_eps = 0.0f;
    float rescale_factor = 0.0f;
    uint32_t resize_multiple = 0;
    uint32_t resample = 0;
    uint32_t activation = 0;
    uint32_t patch_order = 0;
    uint32_t position_order = 0;

    bool has_flag(uint32_t flag) const { return (flags & flag) != 0; }
    uint32_t max_patches() const {
        return max_soft_tokens * pooling_kernel_size * pooling_kernel_size;
    }
};

} // namespace helios
