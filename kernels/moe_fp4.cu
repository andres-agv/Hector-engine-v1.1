// kernels/moe_fp4.cu
// Expertos en los formatos en que los publica su autor, sin recuantizar (Inkling 2: NVFP4 y, en las
// últimas capas, MXFP8). Se descomprimen con aritmética normal, así que valen en todas las series RTX;
// los tensor cores FP4 de Blackwell no hacen falta.
//
// Cada fila va como en el checkpoint: sus códigos y detrás sus escalas, sin relleno (las columnas,
// múltiplo de 32):
//   nvfp4 (18 B por 32 pesos): K/2 B de códigos E2M1 (dos por byte, el par en el nibble bajo) y K/16
//         escalas E4M3, una por cada 16 pesos. Valor = e2m1 · e4m3 · factor del experto (amax /
//         denominador del checkpoint), que va aparte en FP32 y se aplica a la salida en FP32.
//   mxfp8 (33 B por 32 pesos): K B de códigos E4M3 y K/32 escalas E8M0. Valor = e4m3 · 2^(e8m0-127).
// Con las columnas múltiplo de 128 las filas quedan alineadas a 8 B (NVFP4) o 4 B (MXFP8) y los códigos
// se leen de 8 en 8 o de 4 en 4 (1.152 columnas en NVFP4 son 648 B); con otro múltiplo de 32, byte a
// byte.
//
// El producto código · escala es exacto en FP16 (a lo sumo 5 bits significativos y dentro del rango), así
// que la descompresión para el prefill no pierde nada. Sin el factor, los pesos NVFP4 llegan a 6·448, y una
// GEMM en FP16 desbordaría: el factor entra como alpha de cuBLAS, que se aplica en FP32.

#include "kernels_moe.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {
namespace {

constexpr int kRowsPerBlock = 4;   // un warp por fila

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("MoE FP4/FP8 ") + where + ": " + cudaGetErrorString(error));
}

__device__ __forceinline__ float e2m1(uint32_t code) {
    // 0, 0,5, 1, 1,5, 2, 3, 4, 6 y sus negativos: exponente de 2 bits (sesgo 1) y mantisa de 1.
    const uint32_t e = (code >> 1) & 3u, m = code & 1u;
    const float v = e == 0 ? 0.5f * float(m) : float(2u + m) * float(1u << e) * 0.25f;
    return (code & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 0xFu, m = b & 7u;
    const float v = e == 0 ? float(m) * 0.001953125f   // subnormales: m/8 · 2^-6
                           : __uint_as_float(((e + 120u) << 23) | (m << 20));   // (1 + m/8) · 2^(e-7)
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ float e8m0(uint32_t b) { return b == 0 ? 0.0f : __uint_as_float(b << 23); }

// Bytes de una fila de K columnas.
template <MoeWeights F> __host__ __device__ constexpr size_t row_bytes(int K) {
    return F == MoeWeights::NVFP4 ? size_t(K) / 32 * 18 : size_t(K) / 32 * 33;
}

// Una palabra de 4 bytes de `p`, alineada (`kAligned`) o leída byte a byte.
template <bool kAligned>
__device__ __forceinline__ uint32_t word_at(const uint8_t* p) {
    if constexpr (kAligned) return *reinterpret_cast<const uint32_t*>(p);
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Los 32 pesos del tramo `chunk` de una fila de K columnas, multiplicados por la entrada.
template <MoeWeights F, bool kAligned>
__device__ __forceinline__ float chunk_dot(const uint8_t* row, int chunk, int K, const half* x) {
    const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(chunk) * 32);
    float acc = 0.0f;
    if constexpr (F == MoeWeights::NVFP4) {
        uint32_t words[4];
        const uint8_t* at = row + size_t(chunk) * 16;
        if constexpr (kAligned) {
            const uint2 c0 = reinterpret_cast<const uint2*>(at)[0], c1 = reinterpret_cast<const uint2*>(at)[1];
            words[0] = c0.x; words[1] = c0.y; words[2] = c1.x; words[3] = c1.y;
        } else {
#pragma unroll
            for (int w = 0; w < 4; ++w) words[w] = word_at<false>(at + 4 * w);
        }
        const uint8_t* scales = row + size_t(K) / 2 + size_t(chunk) * 2;
        const float s0 = e4m3(scales[0]), s1 = e4m3(scales[1]);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xs = __ldg(xv + w);
            const half2* h = reinterpret_cast<const half2*>(&xs);
            float part = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(h[j]);
                const uint32_t byte = (words[w] >> (8 * j)) & 0xFFu;
                part += xf.x * e2m1(byte & 0xFu) + xf.y * e2m1(byte >> 4);
            }
            acc += part * (w < 2 ? s0 : s1);
        }
    } else {
        const uint8_t* codes = row + size_t(chunk) * 32;
        const float s = e8m0(row[size_t(K) + chunk]);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 xs = __ldg(xv + w);
            const half2* h = reinterpret_cast<const half2*>(&xs);
            const uint32_t words[2] = {word_at<kAligned>(codes + 8 * w), word_at<kAligned>(codes + 8 * w + 4)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __half22float2(h[j]);
                const uint32_t pair = (words[j / 2] >> (16 * (j % 2))) & 0xFFFFu;
                acc += xf.x * e4m3(pair & 0xFFu) + xf.y * e4m3(pair >> 8);
            }
        }
        acc *= s;
    }
    return acc;
}

// Un GEMV por experto elegido, como gemv_hq44_indexed_kernel: el bloque mira el experto en `indices` al
// ejecutarse y, con caché, su hueco de VRAM o su sitio en la copia de RAM.
template <MoeWeights F, bool kAligned>
__global__ void gemv_fp4_indexed_kernel(const half* __restrict__ input, const int32_t* __restrict__ indices,
                                        const uint8_t* __restrict__ weights, half* __restrict__ output,
                                        size_t expert_stride, int input_stride, int K, int N,
                                        const int32_t* __restrict__ slot_map, const uint8_t* __restrict__ cache,
                                        const float* __restrict__ factor) {
    const int blocks_per_expert = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    const int slot = blockIdx.x / blocks_per_expert;
    const int row = (blockIdx.x % blocks_per_expert) * kRowsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= N) return;
    const int expert = indices[slot];
    const uint8_t* matrix = weights + size_t(expert) * expert_stride;
    if (slot_map) {
        const int cached = slot_map[expert];
        matrix = cached >= 0 ? cache + size_t(cached) * expert_stride : weights + size_t(-1 - cached) * expert_stride;
    }
    const uint8_t* bytes = matrix + size_t(row) * row_bytes<F>(K);
    const half* x = input + size_t(slot) * input_stride;
    float acc = 0.0f;
    for (int chunk = lane; chunk < K / 32; chunk += 32) acc += chunk_dot<F, kAligned>(bytes, chunk, K, x);
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
    if (lane == 0) output[size_t(slot) * N + row] = __float2half(factor ? acc * factor[expert] : acc);
}

// [rows, K] a FP16, sin el factor (exacto). Un hilo por tramo de 32 pesos.
template <MoeWeights F>
__global__ void dequant_fp4_kernel(const uint8_t* __restrict__ matrix, half* __restrict__ out, int rows, int K) {
    const size_t chunks = size_t(rows) * (K / 32);
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < chunks; i += size_t(gridDim.x) * blockDim.x) {
        const int row = int(i / (K / 32)), chunk = int(i % (K / 32));
        const uint8_t* bytes = matrix + size_t(row) * row_bytes<F>(K);
        half* o = out + size_t(row) * K + size_t(chunk) * 32;
        if constexpr (F == MoeWeights::NVFP4) {
            for (int j = 0; j < 16; ++j) {
                const uint32_t byte = bytes[size_t(chunk) * 16 + j];
                const float s = e4m3(bytes[size_t(K) / 2 + size_t(chunk) * 2 + j / 8]);
                o[2 * j] = __float2half(e2m1(byte & 0xFu) * s);
                o[2 * j + 1] = __float2half(e2m1(byte >> 4) * s);
            }
        } else {
            const float s = e8m0(bytes[size_t(K) + chunk]);
            for (int j = 0; j < 32; ++j) o[j] = __float2half(e4m3(bytes[size_t(chunk) * 32 + j]) * s);
        }
    }
}

}  // namespace

bool moe_fp4_format(MoeWeights format) { return format == MoeWeights::NVFP4 || format == MoeWeights::MXFP8; }

size_t moe_fp4_block_bytes(MoeWeights format) { return format == MoeWeights::NVFP4 ? 18 : 33; }

void launch_gemv_fp4_indexed(const half* input, const int32_t* indices, const void* matrix, MoeWeights format, half* output,
                             size_t expert_stride, int input_stride, int slots, int K, int N, cudaStream_t stream,
                             const int32_t* slot_map, const void* cache, const float* factor) {
    if (K % 32) throw std::invalid_argument("MoE FP4/FP8: las columnas tienen que ser múltiplo de 32");
    if ((reinterpret_cast<uintptr_t>(input) & 15u) || (input_stride % 8)) {
        throw std::invalid_argument("MoE FP4/FP8: la entrada tiene que estar alineada a 16 bytes");
    }
    const int blocks = slots * ((N + kRowsPerBlock - 1) / kRowsPerBlock);
    const auto* m = static_cast<const uint8_t*>(matrix);
    const auto* c = static_cast<const uint8_t*>(cache);
    // Con las columnas múltiplo de 128 cada fila (y cada experto) queda alineada para leer palabras.
    const bool aligned = K % 128 == 0;
    const auto launch = [&](auto kernel) {
        kernel<<<blocks, kRowsPerBlock * 32, 0, stream>>>(input, indices, m, output, expert_stride, input_stride, K, N,
                                                          slot_map, c, factor);
    };
    if (format == MoeWeights::NVFP4) {
        if (aligned) launch(gemv_fp4_indexed_kernel<MoeWeights::NVFP4, true>);
        else launch(gemv_fp4_indexed_kernel<MoeWeights::NVFP4, false>);
    } else {
        if (aligned) launch(gemv_fp4_indexed_kernel<MoeWeights::MXFP8, true>);
        else launch(gemv_fp4_indexed_kernel<MoeWeights::MXFP8, false>);
    }
    check(cudaGetLastError(), "GEMV indexado");
}

void launch_dequant_fp4(const void* matrix, MoeWeights format, half* out, int rows, int K, cudaStream_t stream) {
    if (K % 32) throw std::invalid_argument("MoE FP4/FP8: las columnas tienen que ser múltiplo de 32");
    const size_t chunks = size_t(rows) * (K / 32);
    const int blocks = int(std::min<size_t>((chunks + 255) / 256, 8192));
    if (format == MoeWeights::NVFP4) {
        dequant_fp4_kernel<MoeWeights::NVFP4><<<blocks, 256, 0, stream>>>(static_cast<const uint8_t*>(matrix), out, rows, K);
    } else {
        dequant_fp4_kernel<MoeWeights::MXFP8><<<blocks, 256, 0, stream>>>(static_cast<const uint8_t*>(matrix), out, rows, K);
    }
    check(cudaGetLastError(), "descomprimir");
}

}  // namespace kernels
}  // namespace helios
