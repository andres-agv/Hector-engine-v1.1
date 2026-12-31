// dtype.cpp
// HELIOS ENGINE - DType Registry Implementation
// ==============================================

#include "dtype.hpp"
#include <stdexcept>
#include <tuple>

namespace helios {

// ============================================================================
// DTYPE REGISTRY
// ============================================================================

DTypeRegistry& DTypeRegistry::instance() {
    static DTypeRegistry instance;
    return instance;
}

DTypeRegistry::DTypeRegistry() {
    register_builtins();
}

void DTypeRegistry::register_builtins() {
    // Usar register_dtype directamente para evitar recursión via instance()
    DTypeInfo info;
    
    // FP32
    info = DTypeInfo{};
    info.name = "fp32";
    info.element_bits = 32;
    info.is_floating = true;
    info.is_signed = true;
    register_dtype(info);
    
    // FP16
    info = DTypeInfo{};
    info.name = "fp16";
    info.element_bits = 16;
    info.is_floating = true;
    info.is_signed = true;
    register_dtype(info);
    
    // BF16
    info = DTypeInfo{};
    info.name = "bf16";
    info.element_bits = 16;
    info.is_floating = true;
    info.is_signed = true;
    register_dtype(info);
    
    // FP8
    info = DTypeInfo{};
    info.name = "fp8";
    info.element_bits = 8;
    info.is_floating = true;
    info.is_signed = true;
    register_dtype(info);
    
    // INT8
    info = DTypeInfo{};
    info.name = "int8";
    info.element_bits = 8;
    info.is_signed = true;
    register_dtype(info);
    
    // INT32
    info = DTypeInfo{};
    info.name = "int32";
    info.element_bits = 32;
    info.is_signed = true;
    register_dtype(info);
    
    // HQ3.1 - HELIOS Quant 3-bit compact header
    info = DTypeInfo{};
    info.name = "hq31";
    info.block_elements = 256;
    info.block_bytes = 136;
    info.is_quantized = true;
    info.calc_size = [](size_t n) -> size_t {
        size_t num_blocks = (n + 255) / 256;
        return num_blocks * 136;
    };
    register_dtype(info);

    // HQ4.1 - HELIOS Quant 4-bit compact header
    info = DTypeInfo{};
    info.name = "hq41";
    info.block_elements = 256;
    info.block_bytes = 168;
    info.is_quantized = true;
    info.calc_size = [](size_t n) -> size_t {
        size_t num_blocks = (n + 255) / 256;
        return num_blocks * 168;
    };
    register_dtype(info);
    
    // HQ5.1 - HELIOS Quant 5-bit compact header
    info = DTypeInfo{};
    info.name = "hq51";
    info.block_elements = 256;
    info.block_bytes = 200;
    info.is_quantized = true;
    info.calc_size = [](size_t n) -> size_t {
        size_t num_blocks = (n + 255) / 256;
        return num_blocks * 200;
    };
    register_dtype(info);

    // HQ6.2 - 6-bit payload with byte-aligned 8-bit group metadata.
    // This experimental dtype is lookup-only until a matmul kernel exists.
    info = DTypeInfo{};
    info.name = "hq62";
    info.block_elements = 256;
    info.block_bytes = 264;
    info.is_quantized = true;
    info.calc_size = [](size_t n) -> size_t {
        size_t num_blocks = (n + 255) / 256;
        return num_blocks * 264;
    };
    register_dtype(info);

    // HQ4.2/HQ5.2 - symmetric groups, 5-bit step metadata in a 24 B header.
    info = DTypeInfo{};
    info.name = "hq42";
    info.block_elements = 256;
    info.block_bytes = 152;
    info.is_quantized = true;
    info.is_signed = true;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 152; };
    register_dtype(info);

    info = DTypeInfo{};
    info.name = "hq52";
    info.block_elements = 256;
    info.block_bytes = 184;
    info.is_quantized = true;
    info.is_signed = true;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 184; };
    register_dtype(info);
    // Experimental x.3 layouts. Register after existing types to preserve IDs.
    for (int bits : {3,4,5}) for (int group : {16,32}) {
        info = DTypeInfo{};
        info.name = "hq" + std::to_string(bits) + "3_g" + std::to_string(group);
        info.element_bits = bits;
        info.block_elements = 256;
        const size_t bytes = (group == 16 ? 12 : 8) + bits * 32;
        info.block_bytes = bytes;
        info.is_quantized = true;
        info.is_signed = true;
        info.calc_size = [bytes](size_t n) { return ((n + 255) / 256) * bytes; };
        register_dtype(info);
    }
    // HQS v4: affine, d/dmin FP16 + 16x(5-bit scale, 5-bit min) + 4-bit codes.
    info = DTypeInfo{};
    info.name = "hq44";
    info.element_bits = 4;
    info.block_elements = 256;
    info.block_bytes = 152;
    info.is_quantized = true;
    info.is_signed = false;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 152; };
    register_dtype(info);
    // HQ8: symmetric 8-bit, FP16 step, u8 step per 32 weights, int8 codes.
    info = DTypeInfo{};
    info.name = "hq8";
    info.element_bits = 8;
    info.block_elements = 256;
    info.block_bytes = 272;
    info.is_quantized = true;
    info.is_signed = true;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 272; };
    register_dtype(info);
    // kv8: the 8-bit KV cache (kv_format.hpp), same size with an FP16 step per 32 values.
    info.name = "kv8";
    register_dtype(info);
    // Por bloques de 32, para tablas que se leen fila a fila (kernels/models/hyper_conn.cu):
    // q8_b32 es Q8_0 (d FP16 y 32 códigos i8) e iq4nl_b32, IQ4_NL (d FP16 y 32 nibbles).
    for (const auto& [name, bits, bytes] : {std::tuple<const char*, size_t, size_t>{"q8_b32", 8, 34},
                                            std::tuple<const char*, size_t, size_t>{"iq4nl_b32", 4, 18}}) {
        info = DTypeInfo{};
        info.name = name;
        info.element_bits = bits;
        info.block_elements = 32;
        info.block_bytes = bytes;
        info.is_quantized = true;
        info.is_signed = true;
        const size_t block_bytes = bytes;
        info.calc_size = [block_bytes](size_t n) -> size_t { return ((n + 31) / 32) * block_bytes; };
        register_dtype(info);
    }
    // HQ3.1 con grupos de 16 (3,75 bits): la misma fórmula y los mismos códigos que hq31,
    // con 16 escalas y 16 mínimos de 4 bits en una cabecera de 24 B. Al final, para no
    // mover los ids de los demás.
    info = DTypeInfo{};
    info.name = "hq31_g16";
    info.element_bits = 3;
    info.block_elements = 256;
    info.block_bytes = 120;
    info.is_quantized = true;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 120; };
    register_dtype(info);
    // Los expertos tal como los publica su autor (kernels/moe/moe_fp4.cu): cada fila, sus códigos y detrás
    // sus escalas. nvfp4, E2M1 y una escala E4M3 por 16 (18 B por 32 pesos, con un factor FP32 por
    // experto aparte); mxfp8, E4M3 y una escala E8M0 por 32 (33 B). Al final, para no mover los ids.
    for (const auto& [name, bits, bytes] : {std::tuple<const char*, size_t, size_t>{"nvfp4", 4, 18},
                                            std::tuple<const char*, size_t, size_t>{"mxfp8", 8, 33}}) {
        info = DTypeInfo{};
        info.name = name;
        info.element_bits = bits;
        info.block_elements = 32;
        info.block_bytes = bytes;
        info.is_quantized = true;
        info.is_signed = true;
        const size_t block_bytes = bytes;
        info.calc_size = [block_bytes](size_t n) -> size_t { return ((n + 31) / 32) * block_bytes; };
        register_dtype(info);
    }
    // Muse Glimmer 1.5 (kernels/matmul/matmul_fq4.cu): códigos de 4 bits de toda la matriz y detrás, por fila
    // y grupo de 256, escala y desplazamiento FP16. Al final, para no mover los ids.
    info = DTypeInfo{};
    info.name = "fq4_g256";
    info.element_bits = 4;
    info.block_elements = 256;
    info.block_bytes = 132;
    info.is_quantized = true;
    info.is_signed = false;
    info.calc_size = [](size_t n) -> size_t { return ((n + 255) / 256) * 132; };
    register_dtype(info);
}

DTypeID DTypeRegistry::register_dtype(const DTypeInfo& info) {
    if (info.name.empty()) {
        throw std::runtime_error("DType name cannot be empty");
    }
    
    // Check for duplicate name
    if (by_name_.count(info.name)) {
        throw std::runtime_error("DType already registered: " + info.name);
    }
    
    DTypeID id = next_id_++;
    
    DTypeInfo stored = info;
    stored.id = id;
    
    by_id_[id] = stored;
    by_name_[info.name] = id;
    
    return id;
}

const DTypeInfo* DTypeRegistry::get(DTypeID id) const {
    auto it = by_id_.find(id);
    return (it != by_id_.end()) ? &it->second : nullptr;
}

const DTypeInfo* DTypeRegistry::get(const std::string& name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) return nullptr;
    return get(it->second);
}

std::string DTypeRegistry::canonical_name(const std::string& name) {
    // hqNNk -> hqNN y hqNNk_gMM -> hqNN_gMM; hq44k_g16 -> hq44, el único HQ44. Los de una
    // cifra (hq4k, hq5k) son formatos retirados con otro diseño: se dejan como están.
    if (name.size() < 4 || name.compare(0, 2, "hq") != 0) return name;
    size_t k = 2;
    while (k < name.size() && name[k] >= '0' && name[k] <= '9') ++k;
    if (k - 2 < 2 && name.compare(2, k - 2, "8") != 0) return name;
    if (k == name.size() || name[k] != 'k' || (k + 1 < name.size() && name[k + 1] != '_')) return name;
    std::string out = name.substr(0, k) + name.substr(k + 1);
    return out == "hq44_g16" ? "hq44" : out;
}

DTypeID DTypeRegistry::get_id(const std::string& name) const {
    auto it = by_name_.find(name);
    return (it != by_name_.end()) ? it->second : DTYPE_INVALID;
}

} // namespace helios
