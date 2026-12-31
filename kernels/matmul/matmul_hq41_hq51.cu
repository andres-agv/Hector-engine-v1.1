// kernels/matmul/matmul_hq41_hq51.cu
// ============================================================================
// MATMUL HQS COMPACT — GEMV for HQ4.1 and HQ5.1 (compact 40-byte header)
// ============================================================================
//
// Los kernels, las tres geometrías A/B/C y el despacho con autoajuste. Los
// simétricos hq42/hq52 están en matmul_hq42_hq52.cu y el autoajuste en hqs_tune.cu.
//
// Separated from matmul_hqs.cu to prevent nvcc register pressure spillover
// that degrades HQ4.1/HQ5.1 kernel performance.
//

#include "hqs_common.cuh"
#include "hqs_compact_common.cuh"
#include "hqs_tune.hpp"
#include <algorithm>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace helios {
namespace kernels {

void launch_matmul_hq41_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);
void launch_matmul_hq51_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);

// ============================================================================
// GEMV HQ4.1 KERNEL
// ============================================================================

// Lecturas globales directas y coalescibles; camino rápido sin bounds-check y
// lecturas half2 del input.
template<int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq41_kernel(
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
    const int lane_id = local_tid % 32;
    const int row = blockIdx.x * ROWS_PER_BLOCK + row_group;
    const int total_sb = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = row < N
        ? weights + (size_t)row * total_sb * HQ41_BLOCK_SIZE
        : weights;
    float acc = 0.0f;
    float acc_odd = 0.0f;

    // K puede superar la capacidad de shared (Qwen2.5-Coder: 18944). Cada
    // ventana se copia una vez por bloque y conserva el mismo orden de suma
    // por warp que el camino de una sola ventana.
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
        const int sb_end = (chunk_base + chunk_len + SUPER_BLOCK_SIZE - 1) /
                           SUPER_BLOCK_SIZE;
        for (int sb = sb_begin + warp_in_group;
             row < N && sb < sb_end; sb += WARPS_PER_ROW, rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd)) {
            const int sb_base_k = sb * SUPER_BLOCK_SIZE;
            const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(
                row_weights + (size_t)sb * HQ41_BLOCK_SIZE);

        uint32_t h0 = blk32[0];
        uint32_t h1 = blk32[1];
        float d_scale  = __half2float(__ushort_as_half(h0 & 0xFFFF));
        float d_min    = __half2float(__ushort_as_half(h0 >> 16));
        float min_base = __half2float(__ushort_as_half(h1 & 0xFFFF));

        const uint8_t* sb8 = reinterpret_cast<const uint8_t*>(blk32);
        uint8_t s_packed = sb8[8 + (lane_id >> 1)];
        uint8_t q_s = (lane_id & 1) ? (s_packed & 0x0F) : (s_packed >> 4);
        uint8_t m_packed = sb8[24 + (lane_id >> 1)];
        uint8_t q_m = (lane_id & 1) ? (m_packed & 0x0F) : (m_packed >> 4);

        float scoeff = d_scale * float(q_s) * (1.0f / 15.0f) * (1.0f / Q_MAX_4BIT);
        float min_f  = fmaf(d_min, float(q_m) * (1.0f / 15.0f), min_base);

        // Payload: word 10 + lane (bytes 40..168)
        uint32_t packed = blk32[10 + lane_id];
        const int global_k_base = sb_base_k + lane_id * GROUP_SIZE;
        const int local_k_base = global_k_base - chunk_base;
        if (global_k_base + GROUP_SIZE <= K) {
            const half2* in2 = reinterpret_cast<const half2*>(s_input + local_k_base);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint8_t byte_val = (packed >> (i * 8)) & 0xFF;
                float w0 = fmaf(float((byte_val >> 4) & 0x0F), scoeff, min_f);
                float w1 = fmaf(float(byte_val & 0x0F), scoeff, min_f);
                float2 x = __half22float2(in2[i]);
                acc = fmaf(w0, x.x, acc);
                acc = fmaf(w1, x.y, acc);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint8_t byte_val = (packed >> (i * 8)) & 0xFF;
                float w0 = fmaf(float((byte_val >> 4) & 0x0F), scoeff, min_f);
                float w1 = fmaf(float(byte_val & 0x0F), scoeff, min_f);
                const int k0 = global_k_base + i * 2;
                const int k1 = k0 + 1;
                if (k0 < K) acc = fmaf(w0, __half2float(s_input[k0 - chunk_base]), acc);
                if (k1 < K) acc = fmaf(w1, __half2float(s_input[k1 - chunk_base]), acc);
            }
        }
        }
        __syncthreads();
    }

    // Chunks hold an even number of superblocks; an odd total leaves them swapped.
    if (((K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE) & 1) rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
        if constexpr (WARPS_PER_ROW == 1) acc_odd += __shfl_down_sync(0xFFFFFFFF, acc_odd, offset);
    }
    if constexpr (WARPS_PER_ROW == 1) acc += acc_odd;
    if (lane_id == 0) s_partial[row_group * WARPS_PER_ROW + warp_in_group] = acc;
    __syncthreads();
    if (warp_in_group == 0 && lane_id < WARPS_PER_ROW) {
        float val = s_partial[row_group * WARPS_PER_ROW + lane_id];
        // La mascara debe nombrar SOLO los lanes que entran en la rama. Con
        // 0xFFFFFFFF el shfl espera a 32 lanes de los que solo llegan
        // WARPS_PER_ROW: es UB en Volta+ y hoy funciona de milagro, porque
        // justo despues el kernel termina y el warp se retira. Con cualquier
        // __syncthreads() detras se cuelga en seco (comprobado).
        constexpr unsigned RED_MASK =
            (WARPS_PER_ROW >= 32) ? 0xFFFFFFFFu : ((1u << WARPS_PER_ROW) - 1u);
        #pragma unroll
        for (int offset = WARPS_PER_ROW / 2; offset > 0; offset >>= 1)
            val += __shfl_down_sync(RED_MASK, val, offset);
        if (lane_id == 0 && row < N) output[row] = __float2half(val);
    }
}

// ============================================================================
// GEMV HQ5.1 KERNEL
// ============================================================================

// Lecturas directas y coalescibles desde global. El staging completo del bloque
// añadía sincronizaciones y en lm_head quedaba por debajo del ancho de banda que
// alcanza esta ruta. El decode usa __funnelshift_r para evitar shifts de 64 bit.
template<int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq51_kernel(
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
    const int lane_id = local_tid % 32;
    const int row = blockIdx.x * ROWS_PER_BLOCK + row_group;
    const int total_sb = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = row < N
        ? weights + (size_t)row * total_sb * HQ51_BLOCK_SIZE
        : weights;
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
        const int sb_end = (chunk_base + chunk_len + SUPER_BLOCK_SIZE - 1) /
                           SUPER_BLOCK_SIZE;
        for (int sb = sb_begin + warp_in_group;
             row < N && sb < sb_end; sb += WARPS_PER_ROW, rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd)) {
            const int sb_base_k = sb * SUPER_BLOCK_SIZE;
            const uint32_t* blk32 = reinterpret_cast<const uint32_t*>(
                row_weights + (size_t)sb * HQ51_BLOCK_SIZE);

        uint32_t h0 = blk32[0];
        uint32_t h1 = blk32[1];
        float d_scale  = __half2float(__ushort_as_half(h0 & 0xFFFF));
        float d_min    = __half2float(__ushort_as_half(h0 >> 16));
        float min_base = __half2float(__ushort_as_half(h1 & 0xFFFF));

        const uint8_t* sb8 = reinterpret_cast<const uint8_t*>(blk32);
        uint8_t s_packed = sb8[8 + (lane_id >> 1)];
        uint8_t q_s = (lane_id & 1) ? (s_packed & 0x0F) : (s_packed >> 4);
        uint8_t m_packed = sb8[24 + (lane_id >> 1)];
        uint8_t q_m = (lane_id & 1) ? (m_packed & 0x0F) : (m_packed >> 4);

        float scoeff = d_scale * float(q_s) * (1.0f / 15.0f) * (1.0f / Q_MAX_5BIT);
        float min_f  = fmaf(d_min, float(q_m) * (1.0f / 15.0f), min_base);

        // 5 bytes del lane: payload empieza en byte 40 → offset 40 + 5*lane
        const int byte_off = COMPACT_HEADER_SIZE + lane_id * 5;
        const int w0 = byte_off >> 2;
        const int sh = (byte_off & 3) * 8;
        uint32_t pw0 = blk32[w0];
        uint32_t pw1 = blk32[w0 + 1];
        uint32_t lo = __funnelshift_r(pw0, pw1, sh);  // bits 0..31 del paquete
        uint32_t hi = pw1 >> sh;                      // bits 32..39

        const int global_k_base = sb_base_k + lane_id * GROUP_SIZE;
        const int local_k_base = global_k_base - chunk_base;
        if (global_k_base + GROUP_SIZE <= K) {
            #pragma unroll
            for (int i = 0; i < 7; i++) {
                uint32_t q = __funnelshift_r(lo, hi, i * 5) & 0x1F;
                acc = fmaf(fmaf(float(q), scoeff, min_f),
                           __half2float(s_input[local_k_base + i]), acc);
            }
            uint32_t q7 = (hi >> 3) & 0x1F;
            acc = fmaf(fmaf(float(q7), scoeff, min_f),
                       __half2float(s_input[local_k_base + 7]), acc);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t q = (i < 7) ? (__funnelshift_r(lo, hi, i * 5) & 0x1F)
                                     : ((hi >> 3) & 0x1F);
                int k_idx = global_k_base + i;
                if (k_idx < K) {
                    acc = fmaf(fmaf(float(q), scoeff, min_f),
                               __half2float(s_input[k_idx - chunk_base]), acc);
                }
            }
        }
        }
        __syncthreads();
    }

    // Chunks hold an even number of superblocks; an odd total leaves them swapped.
    if (((K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE) & 1) rotate_single_warp<WARPS_PER_ROW>(acc, acc_odd);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
        if constexpr (WARPS_PER_ROW == 1) acc_odd += __shfl_down_sync(0xFFFFFFFF, acc_odd, offset);
    }
    if constexpr (WARPS_PER_ROW == 1) acc += acc_odd;
    if (lane_id == 0) s_partial[row_group * WARPS_PER_ROW + warp_in_group] = acc;
    __syncthreads();
    if (warp_in_group == 0 && lane_id < WARPS_PER_ROW) {
        float val = s_partial[row_group * WARPS_PER_ROW + lane_id];
        // La mascara debe nombrar SOLO los lanes que entran en la rama. Con
        // 0xFFFFFFFF el shfl espera a 32 lanes de los que solo llegan
        // WARPS_PER_ROW: es UB en Volta+ y hoy funciona de milagro, porque
        // justo despues el kernel termina y el warp se retira. Con cualquier
        // __syncthreads() detras se cuelga en seco (comprobado).
        constexpr unsigned RED_MASK =
            (WARPS_PER_ROW >= 32) ? 0xFFFFFFFFu : ((1u << WARPS_PER_ROW) - 1u);
        #pragma unroll
        for (int offset = WARPS_PER_ROW / 2; offset > 0; offset >>= 1)
            val += __shfl_down_sync(RED_MASK, val, offset);
        if (lane_id == 0 && row < N) output[row] = __float2half(val);
    }
}

// ============================================================================
// LAUNCHERS
// ============================================================================

// smem: input y parciales de la reducción entre warps.
static void launch_hq41_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCA_RPB - 1) / CCA_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCA_RPB * CCA_WPR * sizeof(float);
    gemv_hq41_kernel<CCA_WPR, CCA_RPB><<<nb, CCA_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq41_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCB_RPB - 1) / CCB_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCB_RPB * CCB_WPR * sizeof(float);
    gemv_hq41_kernel<CCB_WPR, CCB_RPB><<<nb, CCB_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq41_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCC_RPB - 1) / CCC_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCC_RPB * CCC_WPR * sizeof(float);
    gemv_hq41_kernel<CCC_WPR, CCC_RPB><<<nb, CCC_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCA_RPB - 1) / CCA_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCA_RPB * CCA_WPR * sizeof(float);
    gemv_hq51_kernel<CCA_WPR, CCA_RPB><<<nb, CCA_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCB_RPB - 1) / CCB_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCB_RPB * CCB_WPR * sizeof(float);
    gemv_hq51_kernel<CCB_WPR, CCB_RPB><<<nb, CCB_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCC_RPB - 1) / CCC_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCC_RPB * CCC_WPR * sizeof(float);
    gemv_hq51_kernel<CCC_WPR, CCC_RPB><<<nb, CCC_BLOCK, smem, s>>>(in, w, out, K, N);
}

// ============================================================================
// DISPATCH
// ============================================================================

void launch_matmul_hq41(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq41.find(key);
        if (it == s_tune_cache_hq41.end()) {
            float ms_a = benchmark_compact_kernel(launch_hq41_A, input, weights, output, K, N, stream);
            float ms_b = benchmark_compact_kernel(launch_hq41_B, input, weights, output, K, N, stream);
            float ms_c = benchmark_compact_kernel(launch_hq41_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; best_ms = ms_c; }
            s_tune_cache_hq41[key] = best;
            tune_sidecar_append("hq41", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG")) {
                // ¿Gana algo el autoajuste? Si A/B/C quedan a menos de un 2%,
                // no compensa el coste del primer run.
                float peor = fmaxf(ms_a, fmaxf(ms_b, ms_c));
                fprintf(stderr, "[tune] hq41 K=%d N=%d  A=%.1fus B=%.1fus C=%.1fus"
                        "  -> %c  (mejor vs peor: %.1f%%)\n",
                        K, N, ms_a*1000, ms_b*1000, ms_c*1000, 'A'+best,
                        100.0f*(peor/best_ms - 1.0f));
            }
            it = s_tune_cache_hq41.find(key);
        }
        switch (it->second) {
            case 0: launch_hq41_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq41_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq41_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        // Batch real: dequant una vez + tensor cores. Decode (M=1), incluso
        // con K ancho, nunca materializa la matriz completa en fp16.
        launch_matmul_hq41_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; m++) {
            launch_matmul_hq41(input + m * K, weights, output + m * N, 1, K, N, stream);
        }
    }
}

void launch_matmul_hq51(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq51.find(key);
        if (it == s_tune_cache_hq51.end()) {
            float ms_a = benchmark_compact_kernel(launch_hq51_A, input, weights, output, K, N, stream);
            float ms_b = benchmark_compact_kernel(launch_hq51_B, input, weights, output, K, N, stream);
            float ms_c = benchmark_compact_kernel(launch_hq51_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; best_ms = ms_c; }
            s_tune_cache_hq51[key] = best;
            tune_sidecar_append("hq51", K, N, best);
            it = s_tune_cache_hq51.find(key);
        }
        switch (it->second) {
            case 0: launch_hq51_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq51_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq51_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq51_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; m++) {
            launch_matmul_hq51(input + m * K, weights, output + m * N, 1, K, N, stream);
        }
    }
}

} // namespace kernels
} // namespace helios
