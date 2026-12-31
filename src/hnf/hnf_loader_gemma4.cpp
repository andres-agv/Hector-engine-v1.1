// hnf_loader_gemma4.cpp
// Extensiones de Gemma 4 en la configuración binaria: GM4X (geometría por capa y
// expertos MoE) y GM4V (torre visual).

#include "hnf_loader.hpp"
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace helios {

static bool parse_gemma4_moe_matrix(const Gemma4MoeMatrixBin& bin, uint32_t role,
                                    uint64_t rows, uint64_t cols, uint32_t experts,
                                    Gemma4MoeMatrix& matrix) {
    constexpr uint64_t limit = std::numeric_limits<uint64_t>::max();
    const bool hq44 = bin.storage == GEMMA4_MOE_STORAGE_HQ44;
    const bool hq8 = bin.storage == GEMMA4_MOE_STORAGE_HQ8;
    const bool hq52 = bin.storage == GEMMA4_MOE_STORAGE_HQ52;
    if (bin.role != role || bin.storage > GEMMA4_MOE_STORAGE_HQ52 ||
        (hq8 && role != GEMMA4_MOE_ROLE_SHARED_DOWN) ||
        bin.layout != (hq44 ? 1u : hq8 ? 2u : hq52 ? 3u : 0u) || bin.rows != rows || bin.logical_cols != cols ||
        bin.physical_rows != rows || bin.physical_cols != (cols + 255) / 256 * 256 ||
        bin.experts != experts) {
        return false;
    }
    if (role == GEMMA4_MOE_ROLE_GATE_UP && rows % 2 != 0) {
        return false;
    }

    uint64_t row_bytes = 0;
    switch (bin.storage) {
        case GEMMA4_MOE_STORAGE_FP32: row_bytes = uint64_t{bin.physical_cols} * 4; break;
        case GEMMA4_MOE_STORAGE_HQ44: row_bytes = uint64_t{bin.physical_cols} / 256 * 152; break;
        case GEMMA4_MOE_STORAGE_HQ8:  row_bytes = uint64_t{bin.physical_cols} / 256 * 272; break;
        case GEMMA4_MOE_STORAGE_HQ52: row_bytes = uint64_t{bin.physical_cols} / 256 * 184; break;
        default:                      row_bytes = uint64_t{bin.physical_cols} * 2; break;
    }
    if (bin.row_bytes != row_bytes || rows > limit / row_bytes ||
        bin.expert_stride != row_bytes * rows || bin.expert_stride > limit / experts) {
        return false;
    }

    matrix.storage = bin.storage;
    matrix.rows = bin.rows;
    matrix.logical_cols = bin.logical_cols;
    matrix.physical_cols = bin.physical_cols;
    matrix.experts = bin.experts;
    matrix.row_bytes = bin.row_bytes;
    matrix.expert_stride = bin.expert_stride;
    return true;
}

bool HnfLoader::parse_gemma4_extension(const uint8_t* data, size_t size,
                                       const ExecutionHintsBin& hints,
                                       const TextModelConfigBin& text_config) {
    if (std::memcmp(hints.reserved + 8, "GM4X", 4) != 0) {
        last_error_ = "Gemma 4 binary hints are missing the GM4X marker";
        return false;
    }

    uint32_t extension_offset = 0;
    uint32_t extension_size = 0;
    std::memcpy(&extension_offset, hints.reserved, sizeof(extension_offset));
    std::memcpy(&extension_size, hints.reserved + 4, sizeof(extension_size));

    const size_t start = static_cast<size_t>(extension_offset);
    const size_t bytes = static_cast<size_t>(extension_size);
    if (start > size || bytes > size - start || bytes < sizeof(Gemma4ExtensionHeaderBin)) {
        last_error_ = "GM4X extension is outside the binary hints block";
        return false;
    }

    Gemma4ExtensionHeaderBin header{};
    std::memcpy(&header, data + start, sizeof(header));
    if (std::memcmp(header.magic, "GM4X", 4) != 0) {
        last_error_ = "GM4X extension has invalid magic";
        return false;
    }
    if (header.version != 1 && header.version != 2) {
        last_error_ = "unsupported GM4X version";
        return false;
    }
    const bool has_moe = header.version == 2;
    const size_t header_size =
        has_moe ? sizeof(Gemma4ExtensionV2HeaderBin) : sizeof(header);
    const size_t record_size =
        has_moe ? sizeof(Gemma4LayerConfigV2Bin) : sizeof(Gemma4LayerConfigBin);
    if (header.layer_record_size != record_size) {
        last_error_ = "unsupported GM4X layer record size";
        return false;
    }
    if (((header.flags & GEMMA4_EXT_FLAG_MOE) != 0) != has_moe) {
        last_error_ = "GM4X MoE flag does not match its version";
        return false;
    }
    if (header.layer_count == 0 || header.layer_count != text_config.num_hidden_layers) {
        last_error_ = "GM4X layer count does not match the text config";
        return false;
    }
    if (bytes < header_size) {
        last_error_ = "GM4X extension header is truncated";
        return false;
    }

    const size_t record_count = static_cast<size_t>(header.layer_count);
    if (record_count > (bytes - header_size) / record_size) {
        last_error_ = "GM4X layer records are truncated";
        return false;
    }
    const size_t required_size = header_size + record_count * record_size;
    if (required_size != bytes) {
        last_error_ = "GM4X extension size does not match its layer records";
        return false;
    }
    if (has_moe) {
        Gemma4ExtensionV2HeaderBin v2{};
        std::memcpy(&v2, data + start, sizeof(v2));
        if (v2.base.reserved != sizeof(v2) ||
            v2.descriptor_size != sizeof(Gemma4MoeMatrixBin) ||
            v2.descriptors_per_layer != 3 || v2.extension_size != bytes ||
            v2.expert_order != 1 || v2.gate_up_order != 1 || v2.reserved != 0) {
            last_error_ = "GM4X v2 header has invalid fields";
            return false;
        }
    }

    Gemma4Config parsed{};
    parsed.version = header.version;
    parsed.flags = header.flags;
    parsed.global_head_dim = header.global_head_dim;
    parsed.ple_hidden_size = header.ple_hidden_size;
    parsed.num_kv_shared_layers = header.num_kv_shared_layers;
    parsed.layers.reserve(record_count);

    for (size_t i = 0; i < record_count; ++i) {
        Gemma4LayerConfigBin record{};
        const size_t record_offset = start + header_size + i * record_size;
        std::memcpy(&record, data + record_offset, sizeof(record));

        if (record.attention_kind > 1 || record.rope_type > ROPE_PROPORTIONAL ||
            record.head_dim == 0 || record.intermediate_size == 0 ||
            !std::isfinite(record.rope_theta) || record.rope_theta <= 0.0f ||
            !std::isfinite(record.partial_rotary_factor) ||
            record.partial_rotary_factor <= 0.0f) {
            last_error_ = "GM4X layer " + std::to_string(i) + " has invalid fields";
            return false;
        }

        Gemma4LayerConfig layer{};
        layer.attention_kind = record.attention_kind;
        layer.sliding_window = record.sliding_window;
        layer.head_dim = record.head_dim;
        layer.intermediate_size = record.intermediate_size;
        layer.rope_type = record.rope_type;
        layer.flags = record.flags;
        layer.rope_theta = record.rope_theta;
        layer.partial_rotary_factor = record.partial_rotary_factor;
        layer.kv_share_group = record.kv_share_group;
        layer.num_kv_heads = record.num_kv_heads;

        if (has_moe) {
            Gemma4LayerConfigV2Bin moe{};
            std::memcpy(&moe, data + record_offset, sizeof(moe));
            if (i == 0) {
                parsed.moe_experts = moe.experts;
                parsed.moe_top_k = moe.top_k;
                parsed.moe_intermediate_size = moe.intermediate_size;
            }
            const bool valid =
                moe.experts != 0 && moe.top_k != 0 && moe.top_k <= moe.experts &&
                moe.intermediate_size != 0 && moe.descriptor_mask == 7 &&
                moe.descriptor_count == 3 && moe.reserved == 0 &&
                moe.experts == parsed.moe_experts &&
                moe.top_k == parsed.moe_top_k &&
                moe.intermediate_size == parsed.moe_intermediate_size &&
                parse_gemma4_moe_matrix(moe.gate_up, GEMMA4_MOE_ROLE_GATE_UP,
                                        moe.intermediate_size * uint64_t{2},
                                        text_config.hidden_size, moe.experts,
                                        layer.moe_gate_up) &&
                parse_gemma4_moe_matrix(moe.down, GEMMA4_MOE_ROLE_DOWN,
                                        text_config.hidden_size,
                                        moe.intermediate_size, moe.experts,
                                        layer.moe_down) &&
                parse_gemma4_moe_matrix(moe.shared_down, GEMMA4_MOE_ROLE_SHARED_DOWN,
                                        text_config.hidden_size,
                                        record.intermediate_size, 1,
                                        layer.moe_shared_down);
            if (!valid) {
                last_error_ = "GM4X layer " + std::to_string(i) + " has invalid MoE fields";
                return false;
            }
        }
        parsed.layers.push_back(layer);
    }

    gemma4_config_ = std::move(parsed);
    has_gemma4_config_ = true;
    return true;
}

bool HnfLoader::parse_gemma4_vision_extension(
    const uint8_t* data, size_t size, const ExecutionHintsBin& hints,
    const VisionModelConfigBin& vision_config) {
    uint32_t extension_offset = 0;
    uint32_t extension_size = 0;
    std::memcpy(&extension_offset, hints.reserved + 12, sizeof(extension_offset));
    std::memcpy(&extension_size, hints.reserved + 16, sizeof(extension_size));

    const size_t start = static_cast<size_t>(extension_offset);
    const size_t bytes = static_cast<size_t>(extension_size);
    if (start > size || bytes > size - start ||
        bytes != sizeof(Gemma4VisionExtensionBin)) {
        last_error_ = "GM4V extension is missing, truncated, or has the wrong size";
        return false;
    }

    const auto overlaps = [](size_t a_start, size_t a_size,
                             size_t b_start, size_t b_size) {
        return a_start < b_start + b_size && b_start < a_start + a_size;
    };
    if (overlaps(start, bytes, 0, sizeof(ExecutionHintsBin)) ||
        overlaps(start, bytes, hints.vision_offset,
                 sizeof(VisionModelConfigBin)) ||
        (hints.text_offset > 0 &&
         overlaps(start, bytes, hints.text_offset, sizeof(TextModelConfigBin)))) {
        last_error_ = "GM4V extension overlaps a binary hints record";
        return false;
    }
    if (std::memcmp(hints.reserved + 8, "GM4X", 4) == 0) {
        uint32_t text_extension_offset = 0;
        uint32_t text_extension_size = 0;
        std::memcpy(&text_extension_offset, hints.reserved,
                    sizeof(text_extension_offset));
        std::memcpy(&text_extension_size, hints.reserved + 4,
                    sizeof(text_extension_size));
        if (overlaps(start, bytes, text_extension_offset,
                     text_extension_size)) {
            last_error_ = "GM4V extension overlaps the GM4X extension";
            return false;
        }
    }

    Gemma4VisionExtensionBin extension{};
    std::memcpy(&extension, data + start, sizeof(extension));
    if (std::memcmp(extension.magic, "GM4V", 4) != 0) {
        last_error_ = "GM4V extension has invalid magic";
        return false;
    }
    if (extension.version != 1 ||
        extension.record_size != sizeof(Gemma4VisionExtensionBin)) {
        last_error_ = "unsupported GM4V version or record size";
        return false;
    }

    // Clamps aprendidos (E2B/E4B) y standardize (26B) dependen de la torre; el
    // resto del contrato es común.
    constexpr uint32_t required_flags =
        GEMMA4_VISION_FLAG_DYNAMIC_TOKENS |
        GEMMA4_VISION_FLAG_LEARNED_XY_POS |
        GEMMA4_VISION_FLAG_ROPE_2D |
        GEMMA4_VISION_FLAG_NONCAUSAL |
        GEMMA4_VISION_FLAG_CONVERT_RGB |
        GEMMA4_VISION_FLAG_RESCALE |
        GEMMA4_VISION_FLAG_RESIZE |
        GEMMA4_VISION_FLAG_ANTIALIAS |
        GEMMA4_VISION_FLAG_QK_NORM_WEIGHTED |
        GEMMA4_VISION_FLAG_V_NORM_WEIGHTLESS |
        GEMMA4_VISION_FLAG_POOL_NORM_WEIGHTLESS |
        GEMMA4_VISION_FLAG_POOL_FP32_SQRT_HIDDEN |
        GEMMA4_VISION_FLAG_INPUT_MINUS_ONE_ONE;
    constexpr uint32_t supported_flags = required_flags |
        GEMMA4_VISION_FLAG_CLIPPED_LINEARS | GEMMA4_VISION_FLAG_STANDARDIZE;
    if ((extension.flags & required_flags) != required_flags ||
        (extension.flags & ~supported_flags) != 0) {
        last_error_ = "GM4V flags request an unsupported vision contract";
        return false;
    }

    const auto finite_positive = [](float value) {
        return std::isfinite(value) && value > 0.0f;
    };
    const uint64_t attention_width =
        static_cast<uint64_t>(vision_config.num_attention_heads) * extension.head_dim;
    if (vision_config.hidden_size == 0 || vision_config.num_hidden_layers == 0 ||
        vision_config.num_attention_heads == 0 || vision_config.intermediate_size == 0 ||
        vision_config.num_channels != 3 || vision_config.projector_type != 0 ||
        extension.num_key_value_heads != vision_config.num_attention_heads ||
        attention_width != vision_config.hidden_size ||
        extension.position_embedding_size == 0 || extension.pooling_kernel_size == 0 ||
        extension.max_soft_tokens == 0 || extension.projection_dim == 0 ||
        extension.patch_size == 0 || extension.patch_size != vision_config.patch_size ||
        extension.projection_dim != vision_config.projection_dim ||
        extension.max_soft_tokens != vision_config.num_image_tokens ||
        extension.image_token_id != vision_config.image_token_id ||
        extension.image_token_id < 0 || extension.boi_token_id < 0 ||
        extension.eoi_token_id < 0 || extension.pad_token_id < 0 ||
        !finite_positive(extension.rope_theta) ||
        !finite_positive(extension.attention_scale) ||
        !finite_positive(extension.rms_norm_eps) ||
        !finite_positive(extension.rescale_factor) ||
        std::fabs(extension.rms_norm_eps - vision_config.layer_norm_eps) > 1.0e-12f ||
        std::fabs(extension.attention_scale - 1.0f) > 1.0e-6f ||
        extension.resize_multiple != extension.patch_size * extension.pooling_kernel_size ||
        extension.resample != 3 || extension.activation != 1 ||
        extension.patch_order != 1 ||
        extension.position_order != 1 || extension.reserved != 0) {
        last_error_ = "GM4V fields are inconsistent or unsupported";
        return false;
    }

    Gemma4VisionConfig parsed{};
    parsed.version = extension.version;
    parsed.flags = extension.flags;
    parsed.num_key_value_heads = extension.num_key_value_heads;
    parsed.head_dim = extension.head_dim;
    parsed.position_embedding_size = extension.position_embedding_size;
    parsed.pooling_kernel_size = extension.pooling_kernel_size;
    parsed.max_soft_tokens = extension.max_soft_tokens;
    parsed.projection_dim = extension.projection_dim;
    parsed.patch_size = extension.patch_size;
    parsed.image_token_id = extension.image_token_id;
    parsed.boi_token_id = extension.boi_token_id;
    parsed.eoi_token_id = extension.eoi_token_id;
    parsed.pad_token_id = extension.pad_token_id;
    parsed.rope_theta = extension.rope_theta;
    parsed.attention_scale = extension.attention_scale;
    parsed.rms_norm_eps = extension.rms_norm_eps;
    parsed.rescale_factor = extension.rescale_factor;
    parsed.resize_multiple = extension.resize_multiple;
    parsed.resample = extension.resample;
    parsed.activation = extension.activation;
    parsed.patch_order = extension.patch_order;
    parsed.position_order = extension.position_order;
    gemma4_vision_config_ = parsed;
    has_gemma4_vision_config_ = true;
    return true;
}

} // namespace helios
