// GEMV de decode de hq43_g32: superbloques de 256 pesos en 136 bytes, 4 bits simétricos.
//   [0..1] d (FP16)  [2..6] escala de 5 bits del grupo g de 32 en el bit 5g  [7] relleno
//   [8..135] códigos de 4 bits: peso k en el byte k/2, el par en el nibble alto
// peso = (código - 8) · d · escala / 31.
// El GEMV genérico de hqs_v3 copia la entrada entera a memoria compartida en cada bloque. En la
// cabeza del Qwen 3.5 9B (248 320 filas) iba a ~160 GB/s. Este sigue el esquema de
// hq31_g16_gemv.cuh:
// - Un warp por fila; cada lane lleva 8 pesos y lee sus 4 bytes de códigos de una vez.
// - La cabecera la leen dos lanes por superbloque y se reparte con shuffles.
// - Varios superbloques en vuelo, entrada leída de global.
// - Σ(código·x) y Σx por separado; los códigos pasan a float sin I2F.
// Cada lane suma sus superbloques en orden y el warp reduce igual en todas las geometrías, así
// que todas dan el mismo resultado bit a bit.
#pragma once
#include "hqs_common.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace helios { namespace kernels { namespace hq43_g32 {

constexpr int BLOCK_BYTES = 136;
constexpr int HEADER_BYTES = 8;

// Un código de 4 bits a float sin I2F (ver code_at en hq31_g16_gemv.cuh).
__device__ __forceinline__ float nibble_at(uint32_t bits, int shift) {
    return __uint_as_float(((bits >> shift) & 15u) | 0x4B000000u) - 8388608.0f;
}

// Aporte de un lane a un superbloque. `header` lleva las dos palabras de la cabecera en los
// lanes base y base+1; `codes` son los 4 bytes de códigos del lane (pesos 8·lane..8·lane+7).
__device__ __forceinline__ float lane_dot(uint32_t header, int base, uint32_t codes, const half* x, int lane) {
    const uint32_t w0 = __shfl_sync(0xffffffffu, header, base);
    const uint32_t w1 = __shfl_sync(0xffffffffu, header, base + 1);
    const int bit = 16 + (lane >> 2) * 5;   // escala del grupo lane/4, contada desde el byte 0
    const uint32_t scale = (bit < 32 ? __funnelshift_r(w0, w1, bit) : (w1 >> (bit - 32))) & 31u;
    const float d = __half2float(__ushort_as_half(uint16_t(w0 & 0xffffu)));
    const float step = d * float(scale) * (1.0f / 31.0f);

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + lane * 8));
    const half2* in = reinterpret_cast<const half2*>(&raw);
    float sq = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(in[i]);
        sq = fmaf(nibble_at(codes, i * 8 + 4), v.x, sq);
        sq = fmaf(nibble_at(codes, i * 8), v.y, sq);
        sx += v.x + v.y;
    }
    return step * fmaf(-8.0f, sx, sq);
}

// RPB filas (warps) por bloque, U superbloques en vuelo. K múltiplo de 256, entrada alineada a 16.
template<int RPB, int U>
__global__ void gemv_kernel(const half* __restrict__ input, const uint8_t* __restrict__ weights,
                            half* __restrict__ output, int K, int N) {
    static_assert(U <= 16, "dos lanes de cabecera por superbloque");
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (threadIdx.x >> 5);
    if (row >= N) return;
    const int total_sb = K / hqs::SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = weights + size_t(row) * total_sb * BLOCK_BYTES;
    float acc = 0.0f;
    for (int first = 0; first < total_sb; first += U) {
        uint32_t header = 0, codes[U];
        {
            const int sb = first + (lane >> 1);
            if ((lane >> 1) < U && sb < total_sb)
                header = reinterpret_cast<const uint32_t*>(row_weights + size_t(sb) * BLOCK_BYTES)[lane & 1];
        }
        #pragma unroll
        for (int j = 0; j < U; ++j)
            codes[j] = first + j < total_sb
                ? *reinterpret_cast<const uint32_t*>(row_weights + size_t(first + j) * BLOCK_BYTES + HEADER_BYTES + lane * 4)
                : 0u;
        #pragma unroll
        for (int j = 0; j < U; ++j)
            if (first + j < total_sb)   // igual en todo el warp
                acc += lane_dot(header, 2 * j, codes[j], input + size_t(first + j) * hqs::SUPER_BLOCK_SIZE, lane);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (lane == 0) output[row] = __float2half(acc);
}

template<int RPB, int U>
void launch_gemv(const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    gemv_kernel<RPB, U><<<(N + RPB - 1) / RPB, RPB * 32, 0, stream>>>(input, weights, output, K, N);
}

inline bool fits(const half* input, int K) {
    return K % hqs::SUPER_BLOCK_SIZE == 0 && (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
}

} } } // helios::kernels::hq43_g32
