// src/core/kv_format.hpp
// Cómo guarda una capa su K y su V. Lo dice el tipo de sus tensores (fp16 o kv8) y cada operación elige su
// kernel por él; aquí están la elección y las cuentas de memoria, que comparten el plan de carga y la sesión.
//
// kv8 (kernels/attention/kv8.cuh): enteros de 8 bits con un paso FP16 por cada 32 valores. 272 bytes por 256
// valores, el 53 % de FP16. Es el tamaño del HQ8 de los pesos, con los pasos exactos en vez de en dos niveles.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace helios {

enum class KvFormat { Fp16, Kv8 };

// HELIOS_KV=fp16|kv8. Sin nada, 8 bits: la calidad es la de FP16 (medida en cinco modelos, 2026-12-31).
inline KvFormat requested_kv_format() {
    const char* value = std::getenv("HELIOS_KV");
    const std::string name = value ? value : "";
    if (name == "fp16") return KvFormat::Fp16;
    if (name.empty() || name == "kv8") return KvFormat::Kv8;
    throw std::runtime_error("HELIOS_KV solo admite fp16 o kv8, no '" + name + "'");
}

// El que se pide, si vale para una capa con esa geometría; si no, FP16. kv8 pide filas (todas las cabezas de una
// posición) de bloques enteros de 256 y las cabezas que conocen sus kernels.
inline KvFormat kv_format_for(uint32_t kv_heads, uint32_t head_dim, KvFormat wanted) {
    const bool fits = (head_dim == 128 || head_dim == 256 || head_dim == 512) && kv_heads * head_dim % 256 == 0;
    return fits ? wanted : KvFormat::Fp16;
}

// Lo que ocupa la K (o la V) de una posición.
inline uint64_t kv_row_bytes(KvFormat format, uint32_t kv_heads, uint32_t head_dim) {
    const uint64_t values = uint64_t(kv_heads) * head_dim;
    return format == KvFormat::Kv8 ? values / 256 * 272 : values * 2;
}

}  // namespace helios
