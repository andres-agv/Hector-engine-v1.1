// GEMV de decode de hq31_g16 (superbloques de 256 pesos en 120 bytes; formato en matmul_hq31.cu).
// - Cada lane lleva un grupo entero (16 pesos) y medio warp un superbloque: la cabecera se lee
//   con 6 lanes y se reparte con 4 shuffles entre 16 pesos, y los códigos del grupo salen de dos
//   palabras alineadas sin shuffles.
// - Varios superbloques en vuelo por warp: todas sus lecturas salen antes de las cuentas.
// - La entrada se lee de memoria global (cabe en L1), sin copiarla a memoria compartida.
// - Por lane, scoeff·Σq·x + min_f·Σx; los códigos pasan a float sin I2F (code_at).
// En el portátil el GEMV de 3 bits depende del reloj del núcleo más que el de hq44: con la
// gráfica fuera de P0 la conversión de los códigos limitaba antes que la memoria.
//
// El orden de la suma no depende de la geometría (lo exige test_hq31_orden). El superbloque sb
// va a la cadena sb % 4 y el k-ésimo superbloque de una cadena al medio warp k % 2. Cada lane
// suma lo suyo en orden creciente, cada cadena se reduce entre los 32 lanes y las cadenas se
// juntan como (c0 + c2) + (c1 + c3).
#pragma once
#include "hqs_common.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace helios { namespace kernels { namespace hq31_g16 {

constexpr int BLOCK_BYTES = 120;
constexpr int HEADER_BYTES = 24;
constexpr int CHAINS = 4;

// Un código de 3 bits a float sin I2F, que va a un cuarto de ritmo: con el código en la mantisa
// de 2^23 la resta da el entero exacto, con dos operaciones de ritmo completo.
__device__ __forceinline__ float code_at(uint32_t bits, int shift) {
    return __uint_as_float(((bits >> shift) & 7u) | 0x4B000000u) - 8388608.0f;
}

// Aporte de un lane a un superbloque: el grupo g entero (16 pesos), por sus 16 entradas `x`.
// `header` lleva en los lanes base..base+5 del medio warp las 6 palabras de la cabecera; `a` y
// `b` son las dos palabras de códigos donde caen los 48 bits del grupo.
__device__ __forceinline__ float group_dot(uint32_t header, int half_warp, uint32_t a, uint32_t b,
                                           const half* x, int g) {
    const int base = half_warp * 16;
    const uint32_t w0 = __shfl_sync(0xffffffffu, header, base);
    const uint32_t w1 = __shfl_sync(0xffffffffu, header, base + 1);
    const int byte = g >> 1;
    const uint32_t sw = __shfl_sync(0xffffffffu, header, base + 2 + (byte >> 2));
    const uint32_t mw = __shfl_sync(0xffffffffu, header, base + 4 + (byte >> 2));
    const int shift = (byte & 3) * 8 + ((g & 1) ? 0 : 4);
    const float d_scale = __half2float(__ushort_as_half(uint16_t(w0 & 0xffffu)));
    const float d_min = __half2float(__ushort_as_half(uint16_t(w0 >> 16)));
    const float min_base = __half2float(__ushort_as_half(uint16_t(w1 & 0xffffu)));
    const float scoeff = d_scale * float((sw >> shift) & 15u) * (1.0f / 15.0f) * (1.0f / hqs::Q_MAX_3BIT);
    const float min_f = fmaf(d_min, float((mw >> shift) & 15u) * (1.0f / 15.0f), min_base);
    // Los 48 bits del grupo empiezan en el byte 6g de los códigos: en `a` (desde el byte 0 o el 2) y `b`.
    const uint32_t lo = __funnelshift_r(a, b, (g & 1) * 16);
    const uint32_t hi = (g & 1) ? (b >> 8) : __funnelshift_r(a, b, 24);
    const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(x + g * 16));
    const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(x + g * 16 + 8));
    const half2* in0 = reinterpret_cast<const half2*>(&r0);
    const half2* in1 = reinterpret_cast<const half2*>(&r1);
    float sq = 0.0f, sx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(in0[i]);
        sq = fmaf(code_at(lo, i * 6), v.x, sq);
        sq = fmaf(code_at(lo, i * 6 + 3), v.y, sq);
        sx += v.x + v.y;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __half22float2(in1[i]);
        sq = fmaf(code_at(hi, i * 6), v.x, sq);
        sq = fmaf(code_at(hi, i * 6 + 3), v.y, sq);
        sx += v.x + v.y;
    }
    return fmaf(scoeff, sq, min_f * sx);
}

template<int WPR, int RPB, int U>
__global__ void gemv_kernel(const half* __restrict__ input, const uint8_t* __restrict__ weights,
                                  half* __restrict__ output, int K, int N) {
    constexpr int PER_WARP = CHAINS / WPR;
    constexpr int SLOTS = PER_WARP * U;      // parejas de superbloques en vuelo por warp
    static_assert(PER_WARP * WPR == CHAINS, "WPR tiene que dividir a 4");
    __shared__ float partial[RPB * WPR];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_group = warp / WPR, warp_in_group = warp % WPR;
    const int row = blockIdx.x * RPB + row_group;
    const bool live = row < N;
    const int total_sb = K / hqs::SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = weights + size_t(live ? row : 0) * total_sb * BLOCK_BYTES;
    const int half_warp = lane >> 4, g = lane & 15;
    // Pareja j = u·PER_WARP + c: superbloques 2u y 2u+1 de la vuelta en la cadena warp_in_group + c·WPR.
    const auto superblock_of = [&](int round, int j) {
        return round + (2 * (j / PER_WARP) + half_warp) * CHAINS + warp_in_group + (j % PER_WARP) * WPR;
    };
    float acc[PER_WARP];
    #pragma unroll
    for (int c = 0; c < PER_WARP; ++c) acc[c] = 0.0f;

    for (int round = 0; live && round < total_sb; round += 2 * CHAINS * U) {
        uint32_t header[SLOTS], a[SLOTS], b[SLOTS];
        #pragma unroll
        for (int j = 0; j < SLOTS; ++j) {
            const int sb = superblock_of(round, j);
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row_weights + size_t(sb) * BLOCK_BYTES);
            const bool in = sb < total_sb;
            header[j] = in && g < 6 ? words[g] : 0u;
            a[j] = in ? words[6 + ((3 * g) >> 1)] : 0u;
            b[j] = in ? words[7 + ((3 * g) >> 1)] : 0u;
        }
        #pragma unroll
        for (int j = 0; j < SLOTS; ++j) {
            const int sb = superblock_of(round, j);
            // Un medio warp puede quedarse sin superbloque: aporta cero, pero entra en los shuffles.
            const float part = group_dot(header[j], half_warp, a[j], b[j],
                                         input + size_t(sb < total_sb ? sb : 0) * hqs::SUPER_BLOCK_SIZE, g);
            if (sb < total_sb) acc[j % PER_WARP] += part;
        }
    }

    #pragma unroll
    for (int c = 0; c < PER_WARP; ++c) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) acc[c] += __shfl_down_sync(0xffffffffu, acc[c], offset);
    }
    float joined = acc[0];
    if constexpr (PER_WARP == 2) joined = acc[0] + acc[1];
    if constexpr (PER_WARP == 4) joined = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    if (lane == 0) partial[row_group * WPR + warp_in_group] = joined;
    __syncthreads();
    if (warp_in_group == 0 && lane < WPR) {
        float value = partial[row_group * WPR + lane];
        constexpr unsigned mask = WPR >= 32 ? 0xffffffffu : ((1u << WPR) - 1u);
        #pragma unroll
        for (int offset = WPR / 2; offset > 0; offset >>= 1) value += __shfl_down_sync(mask, value, offset);
        if (lane == 0 && live) output[row] = __float2half(value);
    }
}

template<int WPR, int RPB, int U>
void launch_gemv(const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    gemv_kernel<WPR, RPB, U><<<(N + RPB - 1) / RPB, WPR * RPB * 32, 0, stream>>>(input, weights, output, K, N);
}

inline bool input_ok(const half* input) { return (reinterpret_cast<uintptr_t>(input) & 15u) == 0; }

} } } // helios::kernels::hq31_g16
