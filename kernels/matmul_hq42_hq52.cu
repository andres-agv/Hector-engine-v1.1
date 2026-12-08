// kernels/matmul_hq42_hq52.cu
// ============================================================================
// MATMUL HQS SYMMETRIC — GEMV for HQ4.2 and HQ5.2 (24-byte symmetric header)
// ============================================================================

#include "hqs_common.cuh"
#include "hqs_compact_common.cuh"
#include "hqs_tune.hpp"
#include <algorithm>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace helios {
namespace kernels {

void launch_matmul_hq42_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);
void launch_matmul_hq52_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);

// ============================================================================
// GEMV HQ4.2 / HQ5.2 — header simétrico de 24 bytes
// ============================================================================

template<int BITS, int BLOCK_BYTES, int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq_symmetric_kernel(
    const half* __restrict__ input,
    const uint8_t* __restrict__ weights,
    half* __restrict__ output,
    int K, int N
) {
    using namespace hqs;
    extern __shared__ half s_input[];
    const int staged_k = K < COMPACT_INPUT_CHUNK ? K : COMPACT_INPUT_CHUNK;
    float* s_partial = reinterpret_cast<float*>(s_input + staged_k);
    const int threads_per_row = WARPS_PER_ROW * 32;
    const int row_group = threadIdx.x / threads_per_row;
    const int local_tid = threadIdx.x % threads_per_row;
    const int warp_in_group = local_tid / 32;
    const int lane = local_tid % 32;
    const int row = blockIdx.x * ROWS_PER_BLOCK + row_group;
    const int total_sb = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = row < N
        ? weights + size_t(row) * total_sb * BLOCK_BYTES : weights;
    float acc = 0.0f;
    float acc_odd = 0.0f;

    for (int chunk_base = 0; chunk_base < K; chunk_base += COMPACT_INPUT_CHUNK) {
        const int chunk_len = min(COMPACT_INPUT_CHUNK, K - chunk_base);
        const int BS = WARPS_PER_ROW * ROWS_PER_BLOCK * 32;
        const float4* src = reinterpret_cast<const float4*>(input + chunk_base);
        float4* dst = reinterpret_cast<float4*>(s_input);
        const int n_vec = chunk_len / 8;
        for (int i = threadIdx.x; i < n_vec; i += BS) dst[i] = src[i];
        for (int i = n_vec * 8 + threadIdx.x; i < chunk_len; i += BS)
            s_input[i] = input[chunk_base + i];
        __syncthreads();

        const int sb_begin = chunk_base / SUPER_BLOCK_SIZE;
        const int sb_end = (chunk_base + chunk_len + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
        for (int sb = sb_begin + warp_in_group;
             row < N && sb < sb_end; sb += WARPS_PER_ROW, rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd)) {
            const int sb_base = sb * SUPER_BLOCK_SIZE;
            const uint8_t* block = row_weights + size_t(sb) * BLOCK_BYTES;
            const float step = decode_symmetric_step(block, lane);
            const int global_k = sb_base + lane * GROUP_SIZE;
            const int local_k = global_k - chunk_base;
            if constexpr (BITS == 4) {
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    block + SYMMETRIC_HEADER_SIZE + lane * 4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint8_t byte = (packed >> (i * 8)) & 0xff;
                    const float w0 = float(int(byte >> 4) - 8) * step;
                    const float w1 = float(int(byte & 0x0f) - 8) * step;
                    const int k0 = global_k + i * 2;
                    if (k0 < K) acc = fmaf(w0, __half2float(s_input[local_k + i * 2]), acc);
                    if (k0 + 1 < K) acc = fmaf(w1, __half2float(s_input[local_k + i * 2 + 1]), acc);
                }
            } else {
                const int offset = SYMMETRIC_HEADER_SIZE + lane * 5;
                uint64_t packed = 0;
                #pragma unroll
                for (int byte = 0; byte < 5; ++byte)
                    packed |= uint64_t(block[offset + byte]) << (byte * 8);
                #pragma unroll
                for (int i = 0; i < GROUP_SIZE; ++i) {
                    const float w = float(int((packed >> (i * 5)) & 0x1f) - 16) * step;
                    const int k = global_k + i;
                    if (k < K) acc = fmaf(w, __half2float(s_input[local_k + i]), acc);
                }
            }
        }
        __syncthreads();
    }

    // Chunks hold an even number of superblocks; an odd total leaves them swapped.
    if (((K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE) & 1) rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
        if constexpr (WARPS_PER_ROW == 1) acc_odd += __shfl_down_sync(0xffffffff, acc_odd, offset);
    }
    if constexpr (WARPS_PER_ROW == 1) acc += acc_odd;
    if (lane == 0) s_partial[row_group * WARPS_PER_ROW + warp_in_group] = acc;
    __syncthreads();
    if (warp_in_group == 0 && lane < WARPS_PER_ROW) {
        float value = s_partial[row_group * WARPS_PER_ROW + lane];
        constexpr unsigned mask = WARPS_PER_ROW >= 32 ? 0xffffffffu : ((1u << WARPS_PER_ROW) - 1u);
        #pragma unroll
        for (int offset = WARPS_PER_ROW / 2; offset > 0; offset >>= 1)
            value += __shfl_down_sync(mask, value, offset);
        if (lane == 0 && row < N) output[row] = __float2half(value);
    }
}

// Una fila por warp, sin pasar la entrada por memoria compartida: cada lane lleva el
// grupo de 8 pesos `lane` de cada superbloque. Suma los superbloques pares en acc y
// los nones en acc_odd, como la geometría A, y devuelve el total en el lane 0.
// VEC lee la entrada en palabras de 16 bytes (hace falta alinearla a 16); sin VEC la
// lee half a half, con los mismos fmaf en el mismo orden.
// Exige K % 256 == 0 y la fila alineada a 4 bytes.
template<int BITS, int BLOCK_BYTES, bool VEC>
__device__ __forceinline__ float symmetric_row_dot(
    const half* __restrict__ input, const uint8_t* __restrict__ row_weights, int total_sb, int lane
) {
    using namespace hqs;
    const uint4* input4 = reinterpret_cast<const uint4*>(input);
    // q_step del grupo `lane`: 5 bits a partir del bit lane*5 de los bytes 4..24.
    const int q_word = 1 + (lane * 5) / 32;
    const int q_shift = (lane * 5) % 32;
    float acc = 0.0f;
    float acc_odd = 0.0f;

    #pragma unroll 2
    for (int sb = 0; sb < total_sb; ++sb) {
        const uint32_t* block32 = reinterpret_cast<const uint32_t*>(row_weights + size_t(sb) * BLOCK_BYTES);
        uint4 x4;
        if constexpr (VEC) {
            x4 = __ldg(input4 + sb * (SUPER_BLOCK_SIZE / 8) + lane);
        } else {
            half* staged = reinterpret_cast<half*>(&x4);
            #pragma unroll
            for (int i = 0; i < GROUP_SIZE; ++i) staged[i] = input[sb * SUPER_BLOCK_SIZE + lane * GROUP_SIZE + i];
        }
        const uint32_t h0 = __ldg(block32);
        const uint32_t q_step = __funnelshift_r(__ldg(block32 + q_word), __ldg(block32 + q_word + 1), q_shift) & 0x1f;
        const float d_step = __half2float(__ushort_as_half(uint16_t(h0 & 0xffff)));
        const float step = d_step * float(q_step) * (1.0f / 31.0f);
        const half* x = reinterpret_cast<const half*>(&x4);
        float& a = (sb & 1) ? acc_odd : acc;
        if constexpr (BITS == 4) {
            const uint32_t packed = __ldg(block32 + SYMMETRIC_HEADER_SIZE / 4 + lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t byte = (packed >> (i * 8)) & 0xff;
                const float w0 = float(int(byte >> 4) - 8) * step;
                const float w1 = float(int(byte & 0x0f) - 8) * step;
                a = fmaf(w0, __half2float(x[i * 2]), a);
                a = fmaf(w1, __half2float(x[i * 2 + 1]), a);
            }
        } else {
            const int offset = SYMMETRIC_HEADER_SIZE + lane * 5;
            const uint32_t lo = __ldg(block32 + offset / 4);
            const uint32_t hi = __ldg(block32 + offset / 4 + 1);
            const uint64_t packed = ((uint64_t(hi) << 32) | lo) >> ((offset % 4) * 8);
            #pragma unroll
            for (int i = 0; i < GROUP_SIZE; ++i) {
                const float w = float(int((packed >> (i * 5)) & 0x1f) - 16) * step;
                a = fmaf(w, __half2float(x[i]), a);
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
        acc_odd += __shfl_down_sync(0xffffffff, acc_odd, offset);
    }
    return acc + acc_odd;
}

// La geometría A (un warp por fila) sin pasar la entrada por memoria compartida.
// En el lm_head del E4B (K=2560, N=262144) el kernel de arriba lanza 65.536
// bloques de 4 filas, y cada uno copia los 5 KB de entrada y espera en un
// __syncthreads antes de leer un solo peso: ~335 MB de tráfico extra frente a
// 482 MB de pesos. Aquí cada lane lee sus 8 halves de entrada con __ldg (la
// entrada entera cabe en L1) y los pesos con palabras de 32 bits.
//
// Bits idénticos a A: los mismos fmaf en el mismo orden, superbloques pares en
// acc y nones en acc_odd, y la misma reducción. Así una decisión «A» guardada en
// tune.cache sigue certificando la misma trayectoria greedy.
// Exige K % 256 == 0, entrada alineada a 16 bytes y pesos a 4.
template<int BITS, int BLOCK_BYTES, int RPB>
__global__ void gemv_hq_symmetric_rowwarp_kernel(
    const half* __restrict__ input,
    const uint8_t* __restrict__ weights,
    half* __restrict__ output,
    int K, int N
) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * RPB + threadIdx.x / 32;
    if (row >= N) return;
    const int total_sb = K / hqs::SUPER_BLOCK_SIZE;
    const float sum = symmetric_row_dot<BITS, BLOCK_BYTES, true>(
        input, weights + size_t(row) * total_sb * BLOCK_BYTES, total_sb, lane);
    if (lane == 0) output[row] = __float2half(sum);
}

// Expertos MoE en HQ5.2: un GEMV por experto elegido, con la dirección calculada aquí
// dentro para que valga en un CUDA Graph (`indices` se lee en cada ejecución). La salida
// de cada fila es la de la geometría A del GEMV de siempre, bit a bit.
// Con caché de expertos, `weights` es la copia en RAM y `cache` los huecos de VRAM: el
// mapa da el hueco (>= 0) o el sitio en la copia en RAM (-1 - sitio).
template<int BITS, int BLOCK_BYTES, int RPB, bool VEC>
__global__ void gemv_hq_symmetric_indexed_kernel(
    const half* __restrict__ input, const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ weights, half* __restrict__ output,
    size_t expert_stride, int input_stride, int K, int N,
    const int32_t* __restrict__ slot_map, const uint8_t* __restrict__ cache
) {
    const int blocks_per_expert = (N + RPB - 1) / RPB;
    const int slot = blockIdx.x / blocks_per_expert;
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x % blocks_per_expert) * RPB + threadIdx.x / 32;
    if (row >= N) return;
    const int expert = indices[slot];
    const uint8_t* matrix = weights + size_t(expert) * expert_stride;
    if (slot_map) {
        const int cached = slot_map[expert];
        matrix = cached >= 0 ? cache + size_t(cached) * expert_stride
                             : weights + size_t(-1 - cached) * expert_stride;
    }
    const int total_sb = K / hqs::SUPER_BLOCK_SIZE;
    const float sum = symmetric_row_dot<BITS, BLOCK_BYTES, VEC>(
        input + size_t(slot) * input_stride, matrix + size_t(row) * total_sb * BLOCK_BYTES, total_sb, lane);
    if (lane == 0) output[size_t(slot) * N + row] = __float2half(sum);
}

template<int BITS, int BLOCK_BYTES, int WPR, int RPB>
static void launch_symmetric(const half* in, const uint8_t* weights, half* out,
                             int K, int N, cudaStream_t stream) {
    if constexpr (WPR == 1) {
        if (K % hqs::SUPER_BLOCK_SIZE == 0 &&
            (reinterpret_cast<uintptr_t>(in) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(weights) & 3u) == 0) {
            constexpr int ROWS = 8;
            gemv_hq_symmetric_rowwarp_kernel<BITS, BLOCK_BYTES, ROWS>
                <<<(N + ROWS - 1) / ROWS, ROWS * 32, 0, stream>>>(in, weights, out, K, N);
            return;
        }
    }
    const int threads = WPR * RPB * 32;
    const int blocks = (N + RPB - 1) / RPB;
    const size_t shared = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) +
                          RPB * WPR * sizeof(float);
    gemv_hq_symmetric_kernel<BITS, BLOCK_BYTES, WPR, RPB>
        <<<blocks, threads, shared, stream>>>(in, weights, out, K, N);
}

// ============================================================================
// LAUNCHERS
// ============================================================================

static void launch_hq42_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42_BLOCK_SIZE, CCA_WPR, CCA_RPB>(in, w, out, K, N, s);
}
static void launch_hq42_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42_BLOCK_SIZE, CCB_WPR, CCB_RPB>(in, w, out, K, N, s);
}
static void launch_hq42_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42_BLOCK_SIZE, CCC_WPR, CCC_RPB>(in, w, out, K, N, s);
}
static void launch_hq52_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52_BLOCK_SIZE, CCA_WPR, CCA_RPB>(in, w, out, K, N, s);
}
static void launch_hq52_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52_BLOCK_SIZE, CCB_WPR, CCB_RPB>(in, w, out, K, N, s);
}
static void launch_hq52_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52_BLOCK_SIZE, CCC_WPR, CCC_RPB>(in, w, out, K, N, s);
}

void launch_gemv_hq52_indexed(
    const half* input, const int32_t* indices, const uint8_t* weights, half* output,
    size_t expert_stride, int input_stride, int slots, int K, int N, cudaStream_t stream,
    const int32_t* slot_map, const uint8_t* cache
) {
    constexpr int ROWS = 8;
    if (K % hqs::SUPER_BLOCK_SIZE != 0 || expert_stride % 4 != 0 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0 || (reinterpret_cast<uintptr_t>(cache) & 3u) != 0) {
        throw std::invalid_argument("MoE HQ5.2: hacen falta columnas múltiplo de 256 y pesos alineados a 4 bytes");
    }
    const int blocks = slots * ((N + ROWS - 1) / ROWS);
    // Cada experto lee su entrada en input + slot * input_stride: el paso también cuenta.
    if ((reinterpret_cast<uintptr_t>(input) & 15u) == 0 && input_stride % 8 == 0) {
        gemv_hq_symmetric_indexed_kernel<5, hqs::HQ52_BLOCK_SIZE, ROWS, true><<<blocks, ROWS * 32, 0, stream>>>(
            input, indices, weights, output, expert_stride, input_stride, K, N, slot_map, cache);
    } else {
        gemv_hq_symmetric_indexed_kernel<5, hqs::HQ52_BLOCK_SIZE, ROWS, false><<<blocks, ROWS * 32, 0, stream>>>(
            input, indices, weights, output, expert_stride, input_stride, K, N, slot_map, cache);
    }
}

// ============================================================================
// DISPATCH
// ============================================================================

void launch_matmul_hq42(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        const uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq42.find(key);
        if (it == s_tune_cache_hq42.end()) {
            const float ms_a = benchmark_compact_kernel(launch_hq42_A, input, weights, output, K, N, stream);
            const float ms_b = benchmark_compact_kernel(launch_hq42_B, input, weights, output, K, N, stream);
            const float ms_c = benchmark_compact_kernel(launch_hq42_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; }
            s_tune_cache_hq42[key] = best;
            tune_sidecar_append("hq42", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG"))
                fprintf(stderr, "[tune] hq42 K=%d N=%d A=%.1fus B=%.1fus C=%.1fus -> %c\n",
                        K, N, ms_a * 1000, ms_b * 1000, ms_c * 1000, 'A' + best);
            it = s_tune_cache_hq42.find(key);
        }
        switch (it->second) {
            case 0: launch_hq42_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq42_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq42_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq42_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; ++m)
            launch_matmul_hq42(input + m * K, weights, output + m * N, 1, K, N, stream);
    }
}

void launch_matmul_hq52(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        const uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq52.find(key);
        if (it == s_tune_cache_hq52.end()) {
            const float ms_a = benchmark_compact_kernel(launch_hq52_A, input, weights, output, K, N, stream);
            const float ms_b = benchmark_compact_kernel(launch_hq52_B, input, weights, output, K, N, stream);
            const float ms_c = benchmark_compact_kernel(launch_hq52_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; }
            s_tune_cache_hq52[key] = best;
            tune_sidecar_append("hq52", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG"))
                fprintf(stderr, "[tune] hq52 K=%d N=%d A=%.1fus B=%.1fus C=%.1fus -> %c\n",
                        K, N, ms_a * 1000, ms_b * 1000, ms_c * 1000, 'A' + best);
            it = s_tune_cache_hq52.find(key);
        }
        switch (it->second) {
            case 0: launch_hq52_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq52_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq52_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq52_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; ++m)
            launch_matmul_hq52(input + m * K, weights, output + m * N, 1, K, N, stream);
    }
}

} // namespace kernels
} // namespace helios
