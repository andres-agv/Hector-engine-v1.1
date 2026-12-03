// kernels/matmul_hqs_compact.cu
// ============================================================================
// MATMUL HQS COMPACT — GEMV for HQ4.1K and HQ5.1K (compact 40-byte header)
// ============================================================================
//
// Separated from matmul_hqs.cu to prevent nvcc register pressure spillover
// that degrades HQ4.1K/HQ5.1K kernel performance.
//

#include "hqs_common.cuh"
#include "per_device.hpp"
#include "hqs_v3_gemv.cuh"
#include "hqs_v4_gemv.cuh"
#include "hq8_gemv.cuh"
#include <stdexcept>
#include <cuda_fp16.h>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include "platform.hpp"

namespace helios {
namespace kernels {

// Same configs as matmul_hqs.cu — must match
// Ventana maxima del vector de entrada que se aloja en shared. Las matrices
// mas anchas se recorren en varias ventanas; el acumulador permanece en fp32.
// Debe ser multiplo de SUPER_BLOCK_SIZE y de 8 (copia vectorizada float4).
constexpr int COMPACT_INPUT_CHUNK = 16384;
static_assert((COMPACT_INPUT_CHUNK / hqs::SUPER_BLOCK_SIZE) % 2 == 0,
              "GEMV variant A alternates accumulators per superblock pair within a chunk");

// Batch (M>1): a partir de este M compensa dequant completo + cuBLAS GEMM
// frente al bucle de M GEMVs (el dequant lee el peso UNA vez; el bucle M veces)
constexpr int COMPACT_GEMM_THRESHOLD = 9;  // medido: el dequant cuesta ~420us fijos, el GEMV 48,8us cada uno -> equilibrio en 9, no en 4

void launch_matmul_hq41k_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);
void launch_matmul_hq51k_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);
void launch_matmul_hq42k_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);
void launch_matmul_hq52k_cublas(const half*, const uint8_t*, half*, int, int, int, cudaStream_t);

// Candidatos del autoajuste (warps por fila x filas por bloque).
//
// Elegidos barriendo las 14 combinaciones legales sobre ocho formas reales de
// Qwen3-4B, Qwen3-8B y Gemma 4. Los anteriores eran 4x4, 2x8 y 4x1: los dos
// primeros no ganaban en NINGUNA forma y el 4x1 llegaba a tardar el doble que
// el mejor en down_proj (211,9 frente a 95,7 us en el 8B). Todo lo bueno vive
// en warps_por_fila de 1 o 2 con 4 u 8 filas por bloque; 1x1 y 8x4 son
// desastrosos en todas.
constexpr int CCA_WPR = 1, CCA_RPB = 4, CCA_BLOCK = CCA_WPR * CCA_RPB * 32;
constexpr int CCB_WPR = 2, CCB_RPB = 8, CCB_BLOCK = CCB_WPR * CCB_RPB * 32;
constexpr int CCC_WPR = 2, CCC_RPB = 4, CCC_BLOCK = CCC_WPR * CCC_RPB * 32;

// ============================================================================
// GEMV HQ4.1K KERNEL
// ============================================================================

// Lecturas globales directas y coalescibles; camino rápido sin bounds-check y
// lecturas half2 del input.
// One warp per row (variant A) keeps two accumulators and alternates them per
// superblock, reducing each like the two warps of B/C and adding them in the
// same order: the tuned variant then changes speed, never the result.
template<int WARPS_PER_ROW>
__device__ __forceinline__ void rotate_single_warp(float& a, float& b) {
    if constexpr (WARPS_PER_ROW == 1) { const float t = a; a = b; b = t; }
}

template<int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq41k_kernel(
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
        ? weights + (size_t)row * total_sb * HQ41K_BLOCK_SIZE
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
                row_weights + (size_t)sb * HQ41K_BLOCK_SIZE);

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
// GEMV HQ5.1K KERNEL
// ============================================================================

// Lecturas directas y coalescibles desde global. El staging completo del bloque
// añadía sincronizaciones y en lm_head quedaba por debajo del ancho de banda que
// alcanza esta ruta. El decode usa __funnelshift_r para evitar shifts de 64 bit.
template<int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq51k_kernel(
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
        ? weights + (size_t)row * total_sb * HQ51K_BLOCK_SIZE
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
                row_weights + (size_t)sb * HQ51K_BLOCK_SIZE);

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
// GEMV HQ4.2K / HQ5.2K — header simétrico de 24 bytes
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
    using namespace hqs;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * RPB + threadIdx.x / 32;
    if (row >= N) return;
    const int total_sb = K / SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = weights + size_t(row) * total_sb * BLOCK_BYTES;
    const uint4* input4 = reinterpret_cast<const uint4*>(input);
    // q_step del grupo `lane`: 5 bits a partir del bit lane*5 de los bytes 4..24.
    const int q_word = 1 + (lane * 5) / 32;
    const int q_shift = (lane * 5) % 32;
    float acc = 0.0f;
    float acc_odd = 0.0f;

    #pragma unroll 2
    for (int sb = 0; sb < total_sb; ++sb) {
        const uint32_t* block32 = reinterpret_cast<const uint32_t*>(row_weights + size_t(sb) * BLOCK_BYTES);
        const uint4 x4 = __ldg(input4 + sb * (SUPER_BLOCK_SIZE / 8) + lane);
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
    if (lane == 0) output[row] = __float2half(acc + acc_odd);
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

// smem: input y parciales de la reducción entre warps.
static void launch_hq41k_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCA_RPB - 1) / CCA_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCA_RPB * CCA_WPR * sizeof(float);
    gemv_hq41k_kernel<CCA_WPR, CCA_RPB><<<nb, CCA_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq41k_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCB_RPB - 1) / CCB_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCB_RPB * CCB_WPR * sizeof(float);
    gemv_hq41k_kernel<CCB_WPR, CCB_RPB><<<nb, CCB_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq41k_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCC_RPB - 1) / CCC_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCC_RPB * CCC_WPR * sizeof(float);
    gemv_hq41k_kernel<CCC_WPR, CCC_RPB><<<nb, CCC_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51k_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCA_RPB - 1) / CCA_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCA_RPB * CCA_WPR * sizeof(float);
    gemv_hq51k_kernel<CCA_WPR, CCA_RPB><<<nb, CCA_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51k_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCB_RPB - 1) / CCB_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCB_RPB * CCB_WPR * sizeof(float);
    gemv_hq51k_kernel<CCB_WPR, CCB_RPB><<<nb, CCB_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq51k_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    int nb = (N + CCC_RPB - 1) / CCC_RPB;
    size_t smem = std::min(K, COMPACT_INPUT_CHUNK) * sizeof(half) + CCC_RPB * CCC_WPR * sizeof(float);
    gemv_hq51k_kernel<CCC_WPR, CCC_RPB><<<nb, CCC_BLOCK, smem, s>>>(in, w, out, K, N);
}
static void launch_hq42k_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42K_BLOCK_SIZE, CCA_WPR, CCA_RPB>(in, w, out, K, N, s);
}
static void launch_hq42k_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42K_BLOCK_SIZE, CCB_WPR, CCB_RPB>(in, w, out, K, N, s);
}
static void launch_hq42k_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<4, hqs::HQ42K_BLOCK_SIZE, CCC_WPR, CCC_RPB>(in, w, out, K, N, s);
}
static void launch_hq52k_A(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52K_BLOCK_SIZE, CCA_WPR, CCA_RPB>(in, w, out, K, N, s);
}
static void launch_hq52k_B(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52K_BLOCK_SIZE, CCB_WPR, CCB_RPB>(in, w, out, K, N, s);
}
static void launch_hq52k_C(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t s) {
    launch_symmetric<5, hqs::HQ52K_BLOCK_SIZE, CCC_WPR, CCC_RPB>(in, w, out, K, N, s);
}

// ============================================================================
// AUTO-TUNE BENCHMARK (local copy to keep TU independent)
// ============================================================================

static float benchmark_compact_kernel(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output,
    int K, int N, cudaStream_t stream
) {
    for (int i = 0; i < 3; i++) launcher(input, weights, output, K, N, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    for (int i = 0; i < 10; i++) launcher(input, weights, output, K, N, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / 10.0f;
}

// ============================================================================
// DISPATCH
// ============================================================================

// Cada GPU elige su layout: la forma sola no basta para reutilizar una decisión.
static uint64_t tune_key(int K, int N) {
    return (uint64_t(PerDevice<int>::current_device()) << 58) | (uint64_t(K) << 32) | uint64_t(N);
}

static std::unordered_map<uint64_t, int> s_tune_cache_hq41k;
static std::unordered_map<uint64_t, int> s_tune_cache_hq51k;
static std::unordered_map<uint64_t, int> s_tune_cache_hq42k;
static std::unordered_map<uint64_t, int> s_tune_cache_hq52k;
static std::unordered_map<std::string, std::unordered_map<uint64_t,int>> s_tune_cache_v3;
static std::unordered_map<uint64_t, int> s_tune_cache_hq44k;
// Sidecar tag for hq44k: bump the suffix whenever the candidate list changes, so
// decisions recorded for another variant set are ignored and re-timed.
static constexpr const char* HQ44K_TUNE_TAG = "hq44k_g16.v2";
static constexpr int HQ44K_TUNE_VARIANTS = 4;
static std::unordered_map<uint64_t, int> s_tune_cache_hq8k;
static constexpr const char* HQ8K_TUNE_TAG = "hq8k.v1";
static constexpr int HQ8K_TUNE_VARIANTS = 4;

// ----------------------------------------------------------------------------
// Sidecar del auto-tune: ~/.helios/tune.cache (o $HELIOS_HOME/.helios)
// ----------------------------------------------------------------------------
// El benchmark del primer uso decide A/B/C por forma, y entre candidatas
// empatadas el ganador depende del ruido del cronómetro: el mismo binario
// podía elegir distinto en cada arranque. B y C comparten WARPS_PER_ROW=2
// (mismo árbol de reducción, bits idénticos), pero A parte la suma distinto:
// un cruce A<->B/C cambia la trayectoria greedy certificada. El sidecar
// persiste la primera decisión por forma y por GPU; borrar el fichero fuerza
// re-tune. HELIOS_TUNE_NOCACHE=1 desactiva lectura y escritura. Cada GPU tiene
// sus secciones en el fichero: con dos tarjetas ninguna borra lo de la otra.

static PerDevice<bool> s_tune_sidecar_loaded;
static std::string s_tune_sidecar_tail_device;  // GPU de la ultima seccion del fichero
static std::string s_tune_sidecar_path;

static std::string tune_device_name() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "unknown";
    return prop.name;
}

static void tune_sidecar_load_once() {
    bool& loaded_here = s_tune_sidecar_loaded.current();
    if (loaded_here) return;
    loaded_here = true;
    if (getenv("HELIOS_TUNE_NOCACHE")) return;
    // Misma semántica que helios_chat: HELIOS_HOME es el directorio de perfil
    // completo; sin él, ~/.helios.
    const char* custom = getenv("HELIOS_HOME");
    std::string dir;
    if (custom && *custom) {
        dir = custom;
    } else {
        const std::string home = platform::home_dir();
        if (home.empty()) return;
        dir = home + "/.helios";
    }
    platform::make_dir(dir, 0700);  // que ya exista es lo normal
    s_tune_sidecar_path = dir + "/tune.cache";
    FILE* f = fopen(s_tune_sidecar_path.c_str(), "r");
    if (!f) return;
    const std::string device = tune_device_name();
    bool device_ok = false;
    int loaded = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') {
            // Cabecera "# helios tune.cache v1 <GPU>": solo cuentan las
            // secciones de esta GPU.
            device_ok = strstr(line, device.c_str()) != nullptr;
            std::string tail(line);
            while (!tail.empty() && tail.back() == '\n') tail.pop_back();
            s_tune_sidecar_tail_device = tail;
            continue;
        }
        if (!device_ok) continue;
        char fmt[16]; int K, N; char choice;
        if (sscanf(line, "%15s %d %d %c", fmt, &K, &N, &choice) != 4) continue;
        int best = choice - 'A';
        // hq44k has four candidates; the older formats keep A-C.
        const int variants = strcmp(fmt, HQ44K_TUNE_TAG) == 0 ? HQ44K_TUNE_VARIANTS :
                             strcmp(fmt, HQ8K_TUNE_TAG) == 0 ? HQ8K_TUNE_VARIANTS : 3;
        if (best < 0 || best >= variants) continue;
        uint64_t key = tune_key(K, N);
        if      (strcmp(fmt, "hq41k") == 0) s_tune_cache_hq41k[key] = best;
        else if (strcmp(fmt, "hq51k") == 0) s_tune_cache_hq51k[key] = best;
        else if (strcmp(fmt, "hq42k") == 0) s_tune_cache_hq42k[key] = best;
        else if (strcmp(fmt, "hq52k") == 0) s_tune_cache_hq52k[key] = best;
        else if (strcmp(fmt,"hq33k_g16")==0 || strcmp(fmt,"hq33k_g32")==0 ||
                 strcmp(fmt,"hq43k_g16")==0 || strcmp(fmt,"hq43k_g32")==0 ||
                 strcmp(fmt,"hq53k_g16")==0 || strcmp(fmt,"hq53k_g32")==0)
            s_tune_cache_v3[fmt][key] = best;
        else if (strcmp(fmt, HQ44K_TUNE_TAG) == 0) s_tune_cache_hq44k[key] = best;
        else if (strcmp(fmt, HQ8K_TUNE_TAG) == 0) s_tune_cache_hq8k[key] = best;
        loaded++;
    }
    fclose(f);
    if (getenv("HELIOS_TUNE_DEBUG"))
        fprintf(stderr, "[tune] sidecar: %d decisiones cargadas de %s\n",
                loaded, s_tune_sidecar_path.c_str());
}

static void tune_sidecar_append(const char* fmt, int K, int N, int best) {
    if (s_tune_sidecar_path.empty() || getenv("HELIOS_TUNE_NOCACHE")) return;
    FILE* f = fopen(s_tune_sidecar_path.c_str(), "a");
    if (!f) return;
    const std::string header = "# helios tune.cache v1 " + tune_device_name();
    if (s_tune_sidecar_tail_device != header) {
        fprintf(f, "%s\n", header.c_str());
        s_tune_sidecar_tail_device = header;
    }
    fprintf(f, "%s %d %d %c\n", fmt, K, N, (char)('A' + best));
    fclose(f);
}

void launch_matmul_hq41k(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq41k.find(key);
        if (it == s_tune_cache_hq41k.end()) {
            float ms_a = benchmark_compact_kernel(launch_hq41k_A, input, weights, output, K, N, stream);
            float ms_b = benchmark_compact_kernel(launch_hq41k_B, input, weights, output, K, N, stream);
            float ms_c = benchmark_compact_kernel(launch_hq41k_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; best_ms = ms_c; }
            s_tune_cache_hq41k[key] = best;
            tune_sidecar_append("hq41k", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG")) {
                // ¿Gana algo el autoajuste? Si A/B/C quedan a menos de un 2%,
                // no compensa el coste del primer run.
                float peor = fmaxf(ms_a, fmaxf(ms_b, ms_c));
                fprintf(stderr, "[tune] hq41k K=%d N=%d  A=%.1fus B=%.1fus C=%.1fus"
                        "  -> %c  (mejor vs peor: %.1f%%)\n",
                        K, N, ms_a*1000, ms_b*1000, ms_c*1000, 'A'+best,
                        100.0f*(peor/best_ms - 1.0f));
            }
            it = s_tune_cache_hq41k.find(key);
        }
        switch (it->second) {
            case 0: launch_hq41k_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq41k_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq41k_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        // Batch real: dequant una vez + tensor cores. Decode (M=1), incluso
        // con K ancho, nunca materializa la matriz completa en fp16.
        launch_matmul_hq41k_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; m++) {
            launch_matmul_hq41k(input + m * K, weights, output + m * N, 1, K, N, stream);
        }
    }
}

void launch_matmul_hq51k(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq51k.find(key);
        if (it == s_tune_cache_hq51k.end()) {
            float ms_a = benchmark_compact_kernel(launch_hq51k_A, input, weights, output, K, N, stream);
            float ms_b = benchmark_compact_kernel(launch_hq51k_B, input, weights, output, K, N, stream);
            float ms_c = benchmark_compact_kernel(launch_hq51k_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; best_ms = ms_c; }
            s_tune_cache_hq51k[key] = best;
            tune_sidecar_append("hq51k", K, N, best);
            it = s_tune_cache_hq51k.find(key);
        }
        switch (it->second) {
            case 0: launch_hq51k_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq51k_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq51k_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq51k_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; m++) {
            launch_matmul_hq51k(input + m * K, weights, output + m * N, 1, K, N, stream);
        }
    }
}

void launch_matmul_hq42k(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        const uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq42k.find(key);
        if (it == s_tune_cache_hq42k.end()) {
            const float ms_a = benchmark_compact_kernel(launch_hq42k_A, input, weights, output, K, N, stream);
            const float ms_b = benchmark_compact_kernel(launch_hq42k_B, input, weights, output, K, N, stream);
            const float ms_c = benchmark_compact_kernel(launch_hq42k_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; }
            s_tune_cache_hq42k[key] = best;
            tune_sidecar_append("hq42k", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG"))
                fprintf(stderr, "[tune] hq42k K=%d N=%d A=%.1fus B=%.1fus C=%.1fus -> %c\n",
                        K, N, ms_a * 1000, ms_b * 1000, ms_c * 1000, 'A' + best);
            it = s_tune_cache_hq42k.find(key);
        }
        switch (it->second) {
            case 0: launch_hq42k_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq42k_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq42k_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq42k_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; ++m)
            launch_matmul_hq42k(input + m * K, weights, output + m * N, 1, K, N, stream);
    }
}

void launch_matmul_hq52k(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    if (M == 1) {
        const uint64_t key = tune_key(K, N);
        tune_sidecar_load_once();
        auto it = s_tune_cache_hq52k.find(key);
        if (it == s_tune_cache_hq52k.end()) {
            const float ms_a = benchmark_compact_kernel(launch_hq52k_A, input, weights, output, K, N, stream);
            const float ms_b = benchmark_compact_kernel(launch_hq52k_B, input, weights, output, K, N, stream);
            const float ms_c = benchmark_compact_kernel(launch_hq52k_C, input, weights, output, K, N, stream);
            int best = 0;
            float best_ms = ms_a;
            if (ms_b < best_ms) { best = 1; best_ms = ms_b; }
            if (ms_c < best_ms) { best = 2; }
            s_tune_cache_hq52k[key] = best;
            tune_sidecar_append("hq52k", K, N, best);
            if (getenv("HELIOS_TUNE_DEBUG"))
                fprintf(stderr, "[tune] hq52k K=%d N=%d A=%.1fus B=%.1fus C=%.1fus -> %c\n",
                        K, N, ms_a * 1000, ms_b * 1000, ms_c * 1000, 'A' + best);
            it = s_tune_cache_hq52k.find(key);
        }
        switch (it->second) {
            case 0: launch_hq52k_A(input, weights, output, K, N, stream); break;
            case 1: launch_hq52k_B(input, weights, output, K, N, stream); break;
            case 2: launch_hq52k_C(input, weights, output, K, N, stream); break;
        }
    } else if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq52k_cublas(input, weights, output, M, K, N, stream);
    } else {
        for (int m = 0; m < M; ++m)
            launch_matmul_hq52k(input + m * K, weights, output + m * N, 1, K, N, stream);
    }
}


void launch_matmul_hqs_v3_cublas(const half*,const uint8_t*,half*,int,int,int,int,int,cudaStream_t);
template<int Bits, int Group>
static void matmul_v3(const half* input,const uint8_t* weights,half* output,
                      int M,int K,int N,cudaStream_t stream) {
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hqs_v3_cublas(input,weights,output,M,K,N,Bits,Group,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    static const Fn functions[] = {hqs_v3::launch_symmetric<Bits,Group,1,4>,
        hqs_v3::launch_symmetric<Bits,Group,2,8>, hqs_v3::launch_symmetric<Bits,Group,2,4>};
    const std::string format = "hq" + std::to_string(Bits) + "3k_g" + std::to_string(Group);
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto& cache = s_tune_cache_v3[format];
    auto it = cache.find(key);
    if (it == cache.end()) {
        int best = 0; float times[3];
        for (int i=0;i<3;++i) times[i]=benchmark_compact_kernel(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<3;++i) if (times[i]<times[best]) best=i;
        cache[key]=best; tune_sidecar_append(format.c_str(),K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",format.c_str(),K,N,'A'+best);
        it=cache.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}
void launch_matmul_hqs_v3(const half* input,const uint8_t* weights,half* output,
                          int M,int K,int N,int bits,int group,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%8) throw std::runtime_error("x.3 GEMV requires K divisible by eight");
    if(bits==3 && group==16) return matmul_v3<3,16>(input,weights,output,M,K,N,stream);
    if(bits==3 && group==32) return matmul_v3<3,32>(input,weights,output,M,K,N,stream);
    if(bits==4 && group==16) return matmul_v3<4,16>(input,weights,output,M,K,N,stream);
    if(bits==4 && group==32) return matmul_v3<4,32>(input,weights,output,M,K,N,stream);
    if(bits==5 && group==16) return matmul_v3<5,16>(input,weights,output,M,K,N,stream);
    if(bits==5 && group==32) return matmul_v3<5,32>(input,weights,output,M,K,N,stream);
    throw std::runtime_error("Unsupported x.3 format");
}

void launch_matmul_hq44k_cublas(const half*,const uint8_t*,half*,int,int,int,cudaStream_t);

// Decode GEMVs stream weights from DRAM, but a single MLP matrix (~35 MB) fits in
// L2 (48 MB on the 4070 Ti), so a hot-cache benchmark picks the wrong layout.
// Evict L2 before each timed launch and time only the kernel.
static float benchmark_cold_l2(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream
) {
    struct Flush { void* data = nullptr; size_t bytes = 0; };
    static PerDevice<Flush> flushes;
    Flush& current = flushes.current();
    void*& flush = current.data;
    size_t& flush_bytes = current.bytes;
    if (!flush) {
        int device = 0, l2 = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device);
        flush_bytes = size_t(l2 > 0 ? l2 : (48 << 20)) * 2;
        if (cudaMalloc(&flush, flush_bytes) != cudaSuccess) { flush = nullptr; flush_bytes = 0; }
    }
    if (!flush) return benchmark_compact_kernel(launcher, input, weights, output, K, N, stream);
    for (int i = 0; i < 3; i++) launcher(input, weights, output, K, N, stream);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float total = 0;
    for (int i = 0; i < 10; i++) {
        cudaMemsetAsync(flush, i, flush_bytes, stream);
        cudaEventRecord(start, stream);
        launcher(input, weights, output, K, N, stream);
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        total += ms;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return total / 10.0f;
}
void launch_matmul_hq44k(const half* input,const uint8_t* weights,half* output,
                         int M,int K,int N,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%256) throw std::runtime_error("hq44k GEMV requires K divisible by 256");
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq44k_cublas(input,weights,output,M,K,N,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    // Unrolled v2 layouts; the best differ by shape (down: 1x8u4/2x8u2, gate/up: 4x2u2/2x4u2).
    static const Fn functions[] = {hqs_v4::launch_gemv2<1,8,4>, hqs_v4::launch_gemv2<2,8,2>,
        hqs_v4::launch_gemv2<2,4,2>, hqs_v4::launch_gemv2<4,2,2>};
    constexpr int count = sizeof(functions)/sizeof(functions[0]);
    static_assert(count == HQ44K_TUNE_VARIANTS, "update HQ44K_TUNE_TAG and HQ44K_TUNE_VARIANTS with the candidate list");
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto it = s_tune_cache_hq44k.find(key);
    if (it == s_tune_cache_hq44k.end() || it->second >= count) {
        int best = 0; float times[count];
        for (int i=0;i<count;++i) times[i]=benchmark_cold_l2(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<count;++i) if (times[i]<times[best]) best=i;
        s_tune_cache_hq44k[key]=best; tune_sidecar_append(HQ44K_TUNE_TAG,K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",HQ44K_TUNE_TAG,K,N,'A'+best);
        it=s_tune_cache_hq44k.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}

void launch_matmul_hq8k_cublas(const half*,const uint8_t*,half*,int,int,int,cudaStream_t);

// HQ8K: same tuner and layouts as hq44k. The cuBLAS path accumulates in FP32.
void launch_matmul_hq8k(const half* input,const uint8_t* weights,half* output,
                        int M,int K,int N,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%256) throw std::runtime_error("hq8k GEMV requires K divisible by 256");
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq8k_cublas(input,weights,output,M,K,N,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    static const Fn functions[] = {hq8::launch_gemv<1,8,4>, hq8::launch_gemv<2,8,2>,
        hq8::launch_gemv<2,4,2>, hq8::launch_gemv<4,2,2>};
    constexpr int count = sizeof(functions)/sizeof(functions[0]);
    static_assert(count == HQ8K_TUNE_VARIANTS, "update HQ8K_TUNE_TAG and HQ8K_TUNE_VARIANTS with the candidate list");
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto it = s_tune_cache_hq8k.find(key);
    if (it == s_tune_cache_hq8k.end() || it->second >= count) {
        int best = 0; float times[count];
        for (int i=0;i<count;++i) times[i]=benchmark_cold_l2(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<count;++i) if (times[i]<times[best]) best=i;
        s_tune_cache_hq8k[key]=best; tune_sidecar_append(HQ8K_TUNE_TAG,K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",HQ8K_TUNE_TAG,K,N,'A'+best);
        it=s_tune_cache_hq8k.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}

} // namespace kernels
} // namespace helios
