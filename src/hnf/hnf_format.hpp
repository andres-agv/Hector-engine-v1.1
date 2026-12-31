// hnf_format.hpp
// Formato binario de la configuración de un HNF: ranuras internas de bloque y
// registros de ejecución (TNIH). Lo propio de Gemma 4 está en hnf_gemma4_config.hpp.

#pragma once

#include <cstdint>

namespace helios {

// ============================================================================
// HNF CONSTANTS
// ============================================================================

// El contenedor es HNFv10 (src/hnf/hnf10.hpp). Sus componentes se colocan en estas ranuras
// internas de bloque, que ya no corresponden a ninguna tabla del fichero.
constexpr uint32_t HNF_BLOCK_COUNT = 16;
constexpr uint32_t HNF_ALIGNMENT = 32;

// ============================================================================
// RANURAS INTERNAS DE BLOQUE
// ============================================================================

enum BlockID : uint32_t {
    BLOCK_TEXT_MODEL      = 0x0,
    BLOCK_VISION          = 0x1,
    BLOCK_AUDIO           = 0x2,
    BLOCK_VIDEO           = 0x3,
    BLOCK_SPATIAL_3D      = 0x4,
    BLOCK_DIFFUSION       = 0x5,   // transformer de difusión (FLUX.2, `dit.*`)
    BLOCK_AUTOENCODER     = 0x6,   // VAE de imagen (`vae.*`)
    BLOCK_CORTEX          = 0x7,
    BLOCK_CODE_EXEC       = 0x8,
    BLOCK_TOKENIZER       = 0x9,   // HTF multi-domain
    BLOCK_EXEC_HINTS      = 0xA,   // hints JSON de HNFv9: ya no existe
    BLOCK_EXEC_HINTS_BIN  = 0xB,   // Binario (preferido) ← NUEVO
    BLOCK_TOOLS           = 0xC,
    BLOCK_EXPERT_ROUTER   = 0xD,
    BLOCK_DRAFT           = 0xE,   // borrador especulativo (`draft.*`)
    BLOCK_RESERVED_1      = 0xF,
};

inline const char* block_name(uint32_t id) {
    static const char* names[16] = {
        "text_model", "vision", "audio", "video",
        "spatial_3d", "diffusion", "autoencoder", "cortex",
        "code_exec", "tokenizer", "execution_hints", "exec_hints_bin",
        "tools", "expert_router", "draft", "reserved_1"
    };
    return (id < 16) ? names[id] : "unknown";
}

// ============================================================================
// BINARY STRUCTURES (packed, little-endian)
// ============================================================================

#pragma pack(push, 1)

// Dónde está un componente en el fichero; `checksum` ya no se usa (los hashes son de HNFv10).
struct BlockEntry {
    uint32_t block_id;
    uint32_t block_type;
    uint64_t offset;
    uint64_t size;
    uint64_t checksum;              // XXH3-64
};
static_assert(sizeof(BlockEntry) == 32, "BlockEntry must be 32 bytes");

// ============================================================================
// EXECUTION HINTS BINARY STRUCTURES (block 0xB)
// ============================================================================
// La configuración binaria es la única fuente de configuración.

constexpr uint32_t HINTS_MAGIC = 0x48494E54;  // "HINT"

// Arch enum
enum ExecArch : uint32_t {
    ARCH_UNKNOWN = 0,
    ARCH_LLAMA = 1, ARCH_LLAMA2 = 2, ARCH_LLAMA3 = 3,
    ARCH_QWEN = 4, ARCH_QWEN2 = 5,
    ARCH_PHI3 = 6, ARCH_PHI4 = 7,
    ARCH_GEMMA = 8, ARCH_GEMMA2 = 9,
    ARCH_MISTRAL = 10, ARCH_MIXTRAL = 11,
    ARCH_DEEPSEEK = 12,
    ARCH_CLIP = 13, ARCH_SIGLIP = 14,
    ARCH_GEMMA4 = 15,
};

// DType enum
enum ExecDType : uint32_t {
    DTYPE_FP16 = 0, DTYPE_BF16 = 1, DTYPE_FP32 = 2,
};

// AttentionType enum
enum ExecAttnType : uint32_t {
    ATTN_MHA = 0, ATTN_GQA = 1, ATTN_MQA = 2,
};

// MLPType enum
enum ExecMLPType : uint32_t {
    MLP_SWIGLU = 0, MLP_SWIGLU_FUSED = 1, MLP_GEGLU = 2, MLP_GATED = 3, MLP_STANDARD = 4,
};

// NormType enum
enum ExecNormType : uint32_t {
    NORM_RMSNORM = 0, NORM_LAYERNORM = 1,
};

// RoPEType enum
enum ExecRoPEType : uint32_t {
    ROPE_DEFAULT = 0, ROPE_LLAMA3 = 1, ROPE_LINEAR = 2, ROPE_DYNAMIC = 3,
    ROPE_YARN = 4, ROPE_LONGROPE = 5, ROPE_SU = 6, ROPE_NONE = 7,
    ROPE_PROPORTIONAL = 8,
};

// Flags for TextModelConfigBin
constexpr uint32_t CFG_FLAG_ATTENTION_BIAS     = 0x0001;
constexpr uint32_t CFG_FLAG_MLP_BIAS           = 0x0002;
constexpr uint32_t CFG_FLAG_NORM_BIAS          = 0x0004;
constexpr uint32_t CFG_FLAG_USE_QK_NORM        = 0x0008;
constexpr uint32_t CFG_FLAG_PARALLEL_ATTENTION = 0x0010;
constexpr uint32_t CFG_FLAG_TIE_EMBEDDINGS     = 0x0020;

struct ExecutionHintsBin {
    uint32_t magic;                  // 0x48494E54 = "HINT"
    uint16_t version_major;
    uint16_t version_minor;
    
    uint32_t text_offset;            // Offset a TextModelConfigBin
    uint32_t vision_offset;
    uint32_t audio_offset;
    uint32_t code_offset;
    uint32_t cortex_offset;
    uint32_t spatial_offset;
    
    uint16_t num_text_models;
    uint16_t num_vision_models;
    uint16_t num_audio_models;
    uint16_t num_code_models;
    
    uint32_t flags;
    uint8_t  reserved[20];
};
static_assert(sizeof(ExecutionHintsBin) == 64, "ExecutionHintsBin must be 64 bytes");

struct TextModelConfigBin {
    // Floats (24 bytes)
    float rope_theta;
    float rope_scaling_factor;
    float partial_rotary_factor;
    float rms_norm_eps;
    float layer_norm_eps;
    float reserved_float;
    
    // Dimensions (24 bytes)
    uint32_t num_hidden_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t vocab_size;
    uint32_t max_position_embeddings;
    uint32_t rope_dim;
    
    // Attention (20 bytes)
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t attention_type;         // ExecAttnType
    uint32_t qkv_layout;             // 0=separate, 1=fused
    
    // Identity + Types (16 bytes)
    uint32_t arch;                   // ExecArch
    uint32_t dtype;                  // ExecDType
    uint32_t mlp_type;               // ExecMLPType
    uint32_t mlp_activation;         // 0=silu, 1=gelu, etc.
    
    // More types (8 bytes)
    uint32_t norm_type;              // ExecNormType
    uint32_t rope_type;              // ExecRoPEType
    
    // Flags (4 bytes)
    uint32_t flags;
    
    // Reserved (32 bytes) - para total 128 bytes
    uint8_t reserved[32];
};
static_assert(sizeof(TextModelConfigBin) == 128, "TextModelConfigBin must be 128 bytes");

struct VisionModelConfigBin {
    uint32_t encoder_type;
    uint32_t image_size;
    uint32_t patch_size;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t intermediate_size;
    uint32_t num_channels;
    float    layer_norm_eps;
    uint32_t projection_dim;
    uint32_t projector_type;
    uint32_t num_image_tokens;
    int32_t  image_token_id;
    uint32_t flags;
    uint8_t  reserved[8];
};
static_assert(sizeof(VisionModelConfigBin) == 64, "VisionModelConfigBin must be 64 bytes");

#pragma pack(pop)

enum VisionEncoderType : uint32_t {
    VISION_ENCODER_CLIP = 0,
    VISION_ENCODER_SIGLIP = 1,
    VISION_ENCODER_VIT = 2,
    VISION_ENCODER_EVA = 3,
    VISION_ENCODER_GEMMA4 = 4,
};

} // namespace helios
