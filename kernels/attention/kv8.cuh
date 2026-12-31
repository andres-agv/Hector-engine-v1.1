// kv8: K y V en 8 bits. Bloques de 256 valores en 272 bytes, los de una posición seguidos (todas sus cabezas):
//   [0..16)    8 pasos FP16, uno por cada 32 valores
//   [16..272)  256 códigos u8 en [1, 255]; valor = (código - 128) · paso
// Con cabezas de 128 van dos por bloque, y con 512 una en dos; los pasos nunca se comparten entre cabezas.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace helios {
namespace kernels {
namespace kv8 {

constexpr int GROUP = 32;
constexpr int BLOCK = 256;
constexpr int HEADER = 16;
constexpr int BYTES = HEADER + BLOCK;

__host__ __device__ __forceinline__ size_t row_bytes(int values) { return size_t(values / BLOCK) * BYTES; }

// Dónde están, dentro de una fila, el código y el paso de su valor `e`.
__host__ __device__ __forceinline__ int code_at(int e) { return e / BLOCK * BYTES + HEADER + e % BLOCK; }
__host__ __device__ __forceinline__ int step_at(int e) { return e / BLOCK * BYTES + e % BLOCK / GROUP * 2; }

__device__ __forceinline__ half load_step(const uint8_t* row, int e) {
    return *reinterpret_cast<const half*>(row + step_at(e));
}

// Cuatro códigos a FP32, exactos. Se montan sobre 2^23: convertir enteros va a menos velocidad que esto.
__device__ __forceinline__ float4 codes_to_float(uint32_t codes) {
    constexpr uint32_t base = 0x4B000000u;
    constexpr float zero = 8388608.0f + 128.0f;
    return make_float4(__uint_as_float(__byte_perm(codes, base, 0x7440)) - zero, __uint_as_float(__byte_perm(codes, base, 0x7441)) - zero,
                       __uint_as_float(__byte_perm(codes, base, 0x7442)) - zero, __uint_as_float(__byte_perm(codes, base, 0x7443)) - zero);
}

// Cuatro códigos a FP16 por su paso, con un solo redondeo. Se montan sobre 1024, donde FP16 va de uno en uno.
__device__ __forceinline__ uint2 codes_to_half(uint32_t codes, half2 step) {
    const uint32_t lo = __byte_perm(codes, 0x64646464u, 0x4140), hi = __byte_perm(codes, 0x64646464u, 0x4342);
    const half2 zero = __float2half2_rn(1024.0f + 128.0f);
    const half2 a = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&lo), zero), step);
    const half2 b = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&hi), zero), step);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

}  // namespace kv8
}  // namespace kernels
}  // namespace helios
