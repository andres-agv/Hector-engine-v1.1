// kernels/matmul/matmul_cublas.cu
// ============================================================================
// MATMUL via cuBLAS — Dequant HQ4.1/HQ5.1/HQ4.2/HQ5.2 → FP16 → HGEMM
// ============================================================================
//
// Strategy:
//   1. Dequant kernel: compact or symmetric HQS → FP16 scratch
//   2. cuBLAS cublasHgemm: FP16 × FP16 with tensor cores
//
// Dequantization cost depends on shape, cache and memory transactions. Symmetric
// formats use packed output stores when K is aligned; cuBLAS performs the GEMM.
//
// Memory: one persistent FP16 scratch buffer, allocated on first use.
// The buffer is sized for the largest weight matrix encountered.

#include "hqs_common.cuh"
#include "per_device.hpp"
#include "cublas_context.hpp"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

// ============================================================================
// GLOBAL STATE — cuBLAS handle + dequant buffer
// ============================================================================

struct CublasState {
    cublasHandle_t handle = nullptr;
    half* dequant_buffer = nullptr;
    size_t dequant_buffer_size = 0;  // in elements
};
// Ver dequant_scratch en cublas_context.hpp: este buffer es el de todos los formatos.
static PerDevice<CublasState> g_cublas;

static void ensure_cublas() {
    if (!g_cublas.current().handle) {
        cublasCreate(&g_cublas.current().handle);
        // Enable tensor cores explicitly
        cublasSetMathMode(g_cublas.current().handle, CUBLAS_DEFAULT_MATH);
    }
}

cublasHandle_t cublas_handle_for_stream(cudaStream_t stream) {
    ensure_cublas();
    if (!g_cublas.current().handle ||
        cublasSetStream(g_cublas.current().handle, stream) != CUBLAS_STATUS_SUCCESS) {
        return nullptr;
    }
    return g_cublas.current().handle;
}

half* dequant_scratch(size_t num_elements) {
    CublasState& state = g_cublas.current();
    if (num_elements > state.dequant_buffer_size) {
        if (state.dequant_buffer) cudaFree(state.dequant_buffer);
        state.dequant_buffer = nullptr;
        state.dequant_buffer_size = 0;
        // Round up to 1M elements for headroom
        const size_t alloc_elements = ((num_elements + 1048575) / 1048576) * 1048576;
        const cudaError_t error = cudaMalloc(&state.dequant_buffer, alloc_elements * sizeof(half));
        if (error != cudaSuccess) {
            (void)cudaGetLastError();
            state.dequant_buffer = nullptr;
            throw std::runtime_error("sin VRAM para descomprimir una matriz de " +
                                     std::to_string(alloc_elements * sizeof(half) >> 20) + " MiB: " +
                                     cudaGetErrorString(error));
        }
        state.dequant_buffer_size = alloc_elements;
    }
    return state.dequant_buffer;
}

size_t dequant_scratch_bytes() { return g_cublas.current().dequant_buffer_size * sizeof(half); }

static void ensure_dequant_buffer(size_t num_elements, cudaStream_t) { dequant_scratch(num_elements); }

// ============================================================================
// DEQUANT KERNELS — HQ4.1/HQ5.1 (header compacto de 40B) → FP16
// ============================================================================

__global__ void dequant_hq41_kernel(
    const uint8_t* __restrict__ weights,
    half* __restrict__ output,
    int K, int N
) {
    using namespace hqs;

    const int row = blockIdx.x;  /* filas en x: sin limite 65535 (lm_head: 152k filas) */
    const int group_global = blockIdx.y * blockDim.x + threadIdx.x;

    const int num_superblocks = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const int total_groups = num_superblocks * NUM_GROUPS;
    if (row >= N || group_global >= total_groups) return;

    const int sb = group_global / NUM_GROUPS;
    const int group_in_sb = group_global % NUM_GROUPS;

    const int sb_base_k = sb * SUPER_BLOCK_SIZE;
    const uint8_t* block_ptr = weights +
        ((size_t)row * num_superblocks + sb) * HQ41_BLOCK_SIZE;

    float min_f, scoeff;
    decode_compact_group(block_ptr, group_in_sb, min_f, scoeff, 1.0f / Q_MAX_4BIT);

    const uint32_t* payload32 = reinterpret_cast<const uint32_t*>(
        block_ptr + COMPACT_HEADER_SIZE);
    uint32_t packed = payload32[group_in_sb];

    const int k_base = sb_base_k + group_in_sb * GROUP_SIZE;
    half* out_ptr = output + (size_t)row * K + k_base;

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint8_t byte_val = (packed >> (i * 8)) & 0xFF;
        float w0 = fmaf(float((byte_val >> 4) & 0x0F), scoeff, min_f);
        float w1 = fmaf(float(byte_val & 0x0F), scoeff, min_f);
        const int k0 = k_base + i * 2;
        if (k0 < K)     out_ptr[i * 2]     = __float2half(w0);
        if (k0 + 1 < K) out_ptr[i * 2 + 1] = __float2half(w1);
    }
}

__global__ void dequant_hq51_kernel(
    const uint8_t* __restrict__ weights,
    half* __restrict__ output,
    int K, int N
) {
    using namespace hqs;

    const int row = blockIdx.x;  /* filas en x: sin limite 65535 (lm_head: 152k filas) */
    const int group_global = blockIdx.y * blockDim.x + threadIdx.x;

    const int num_superblocks = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const int total_groups = num_superblocks * NUM_GROUPS;
    if (row >= N || group_global >= total_groups) return;

    const int sb = group_global / NUM_GROUPS;
    const int group_in_sb = group_global % NUM_GROUPS;

    const int sb_base_k = sb * SUPER_BLOCK_SIZE;
    const uint8_t* block_ptr = weights +
        ((size_t)row * num_superblocks + sb) * HQ51_BLOCK_SIZE;

    float min_f, scoeff;
    decode_compact_group(block_ptr, group_in_sb, min_f, scoeff, 1.0f / Q_MAX_5BIT);

    const uint8_t* payload = block_ptr + COMPACT_HEADER_SIZE + group_in_sb * 5;
    uint64_t bits = uint64_t(payload[0])
                  | (uint64_t(payload[1]) << 8)
                  | (uint64_t(payload[2]) << 16)
                  | (uint64_t(payload[3]) << 24)
                  | (uint64_t(payload[4]) << 32);

    const int k_base = sb_base_k + group_in_sb * GROUP_SIZE;
    half* out_ptr = output + (size_t)row * K + k_base;

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        float w = fmaf(float((bits >> (i * 5)) & 0x1F), scoeff, min_f);
        const int k_idx = k_base + i;
        if (k_idx < K) out_ptr[i] = __float2half(w);
    }
}

template<int BITS, int BLOCK_BYTES, bool PackedStores = false>
__global__ void dequant_hq_symmetric_kernel(
    const uint8_t* __restrict__ weights,
    half* __restrict__ output,
    int K, int N
) {
    using namespace hqs;
    const int row = blockIdx.x;
    const int group_global = blockIdx.y * blockDim.x + threadIdx.x;
    const int total_groups = (K + GROUP_SIZE - 1) / GROUP_SIZE;
    if (row >= N || group_global >= total_groups) return;
    const int sb = group_global / NUM_GROUPS;
    const int group = group_global % NUM_GROUPS;
    const uint8_t* block = weights +
        (size_t(row) * ((K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE) + sb) * BLOCK_BYTES;
    const float step = decode_symmetric_step(block, group);
    const int k_base = sb * SUPER_BLOCK_SIZE + group * GROUP_SIZE;
    half values[GROUP_SIZE];
    half* dst = PackedStores ? values : output + size_t(row) * K + k_base;
    if constexpr (BITS == 4) {
        const uint8_t* payload = block + SYMMETRIC_HEADER_SIZE + group * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t byte = payload[i];
            if (k_base + i * 2 < K) dst[i * 2] = __float2half(float(int(byte >> 4) - 8) * step);
            if (k_base + i * 2 + 1 < K) dst[i * 2 + 1] = __float2half(float(int(byte & 15) - 8) * step);
        }
    } else {
        const uint8_t* payload = block + SYMMETRIC_HEADER_SIZE + group * 5;
        uint64_t packed = 0;
        #pragma unroll
        for (int i = 0; i < 5; ++i) packed |= uint64_t(payload[i]) << (i * 8);
        #pragma unroll
        for (int i = 0; i < GROUP_SIZE; ++i) {
            if (k_base + i < K)
                dst[i] = __float2half(float(int((packed >> (i * 5)) & 31) - 16) * step);
        }
    }
    if constexpr (PackedStores) {
        // K is a multiple of eight: every group is complete and every output
        // address is 16-byte aligned. Preserve each FP16 rounding, then issue
        // one packed store instead of eight strided scalar stores per thread.
        const uint4 packed = make_uint4(
            uint32_t(__half_as_ushort(values[0])) | (uint32_t(__half_as_ushort(values[1])) << 16),
            uint32_t(__half_as_ushort(values[2])) | (uint32_t(__half_as_ushort(values[3])) << 16),
            uint32_t(__half_as_ushort(values[4])) | (uint32_t(__half_as_ushort(values[5])) << 16),
            uint32_t(__half_as_ushort(values[6])) | (uint32_t(__half_as_ushort(values[7])) << 16));
        *reinterpret_cast<uint4*>(output + size_t(row) * K + k_base) = packed;
    }
}

// ============================================================================
// LAUNCH: Dequant → cuBLAS
// ============================================================================
// 
// Operation: output[M,N] = input[M,K] @ weights[N,K]^T
//
// cuBLAS uses column-major, but we store row-major.
// Trick: C = A × B^T in row-major = C^T = B × A^T in column-major
// So we call: cublasHgemm(N, M, K, B_dequant, A_input, C_output)
//   with B_dequant being [N, K] row-major = [K, N] column-major
//   and A_input being [M, K] row-major = [K, M] column-major
//   and C_output being [M, N] row-major = [N, M] column-major
//

void launch_matmul_hq41_cublas(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream
) {
    ensure_cublas();
    cublasSetStream(g_cublas.current().handle, stream);
    ensure_dequant_buffer((size_t)N * K, stream);

    const int num_superblocks = (K + 255) / 256;
    const int total_groups = num_superblocks * 32;
    dim3 grid_dq(N, (total_groups + 255) / 256);
    dequant_hq41_kernel<<<grid_dq, 256, 0, stream>>>(
        weights, g_cublas.current().dequant_buffer, K, N
    );

    // Hgemm (acumulacion fp16) A PROPOSITO, no por descuido. En las GeForce
    // NVIDIA capa a la MITAD el fp16 con acumulacion fp32 en los tensor cores
    // — segmentacion de producto: en datacenter va a velocidad plena. Este
    // camino solo se usa en PREFILL por lotes (M >= COMPACT_GEMM_THRESHOLD),
    // donde acumular en fp32 costaba 2x de tiempo sin ganancia de calidad
    // medible (ver tools/quant_bench/prefill_logits_gemma4.cu). El decode va
    // por los kernels propios de matmul_hq41_hq51.cu, que SI acumulan en
    // fp32 y no pasan por aqui.
    __half alpha_h = __float2half(1.0f);
    __half beta_h = __float2half(0.0f);
    cublasHgemm(g_cublas.current().handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha_h,
        g_cublas.current().dequant_buffer, K,
        input, K,
        &beta_h,
        output, N
    );
}

void launch_matmul_hq51_cublas(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream
) {
    ensure_cublas();
    cublasSetStream(g_cublas.current().handle, stream);
    ensure_dequant_buffer((size_t)N * K, stream);

    const int num_superblocks = (K + 255) / 256;
    const int total_groups = num_superblocks * 32;
    dim3 grid_dq(N, (total_groups + 255) / 256);
    dequant_hq51_kernel<<<grid_dq, 256, 0, stream>>>(
        weights, g_cublas.current().dequant_buffer, K, N
    );

    // Hgemm (acumulacion fp16) A PROPOSITO, no por descuido. En las GeForce
    // NVIDIA capa a la MITAD el fp16 con acumulacion fp32 en los tensor cores
    // — segmentacion de producto: en datacenter va a velocidad plena. Este
    // camino solo se usa en PREFILL por lotes (M >= COMPACT_GEMM_THRESHOLD),
    // donde acumular en fp32 costaba 2x de tiempo sin ganancia de calidad
    // medible (ver tools/quant_bench/prefill_logits_gemma4.cu). El decode va
    // por los kernels propios de matmul_hq41_hq51.cu, que SI acumulan en
    // fp32 y no pasan por aqui.
    __half alpha_h = __float2half(1.0f);
    __half beta_h = __float2half(0.0f);
    cublasHgemm(g_cublas.current().handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha_h,
        g_cublas.current().dequant_buffer, K,
        input, K,
        &beta_h,
        output, N
    );
}

template<int BITS, int BLOCK_BYTES>
static void launch_matmul_hq_symmetric_cublas(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    ensure_cublas();
    cublasSetStream(g_cublas.current().handle, stream);
    ensure_dequant_buffer(size_t(N) * K, stream);
    const int total_groups = (K + hqs::GROUP_SIZE - 1) / hqs::GROUP_SIZE;
    dim3 grid(N, (total_groups + 255) / 256);
    if (K % hqs::GROUP_SIZE == 0) {
        dequant_hq_symmetric_kernel<BITS, BLOCK_BYTES, true><<<grid, 256, 0, stream>>>(
            weights, g_cublas.current().dequant_buffer, K, N);
    } else {
        dequant_hq_symmetric_kernel<BITS, BLOCK_BYTES><<<grid, 256, 0, stream>>>(
            weights, g_cublas.current().dequant_buffer, K, N);
    }
    __half alpha = __float2half(1.0f);
    __half beta = __float2half(0.0f);
    cublasHgemm(g_cublas.current().handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha, g_cublas.current().dequant_buffer, K, input, K, &beta, output, N);
}

void launch_matmul_hq42_cublas(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    launch_matmul_hq_symmetric_cublas<4, hqs::HQ42_BLOCK_SIZE>(
        input, weights, output, M, K, N, stream);
}

void launch_matmul_hq52_cublas(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream
) {
    launch_matmul_hq_symmetric_cublas<5, hqs::HQ52_BLOCK_SIZE>(
        input, weights, output, M, K, N, stream);
}

// A un buffer propio: los expertos MoE multiplican luego con acumulación en FP32.
void launch_dequant_hq52(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    const int total_groups = (K + hqs::GROUP_SIZE - 1) / hqs::GROUP_SIZE;
    dim3 grid(N, (total_groups + 255) / 256);
    if (K % hqs::GROUP_SIZE == 0) {
        dequant_hq_symmetric_kernel<5, hqs::HQ52_BLOCK_SIZE, true><<<grid, 256, 0, stream>>>(weights, output, K, N);
    } else {
        dequant_hq_symmetric_kernel<5, hqs::HQ52_BLOCK_SIZE><<<grid, 256, 0, stream>>>(weights, output, K, N);
    }
}

void launch_matmul_fp16_cublas_scaled(const half* A, const half* B, half* C, int M, int K, int N, float alpha,
                                      cudaStream_t stream, bool accumulate);

void launch_matmul_fp16_cublas(
    const half* A, const half* B, half* C,
    int M, int K, int N,
    cudaStream_t stream
) {
    launch_matmul_fp16_cublas_scaled(A, B, C, M, K, N, 1.0f, stream, false);
}

// Como launch_matmul_fp16_cublas, con la salida multiplicada por `alpha` en FP32 antes de pasar a FP16
// (los expertos NVFP4 descomprimidos sin su factor: sin él, la salida desbordaría FP16).
void launch_matmul_fp16_cublas_scaled(
    const half* A, const half* B, half* C,
    int M, int K, int N, float alpha,
    cudaStream_t stream, bool accumulate
) {
    ensure_cublas();
    cublasSetStream(g_cublas.current().handle, stream);  // ALWAYS set

    // GemmEx con CUBLAS_COMPUTE_32F, no Hgemm: entradas y salida en fp16 pero
    // ACUMULACION en fp32. Con K de miles, acumular en fp16 redondea en cada
    // paso y se nota.
    //
    // Este camino solo lo toma un MATMUL cuyos PESOS sean fp16. Auditado con
    // tools/quant_bench/audit_matmul_dtypes.cu sobre los tres modelos de
    // produccion: 0 de 253 (Qwen3-4B), 0 de 253 (Qwen3-8B) y 0 de 277
    // (Gemma 4 E2B) — todos usan pesos cuantizados y van por los kernels HQS.
    // O sea que aqui solo entran conversiones hechas con --quant FP16. Se deja
    // en fp32 porque no cuesta nada en produccion y esas conversiones son
    // justamente las que se usan como referencia.
    //
    // El coste del fp32 esta en el PREFILL cuantizado (dequant + GEMM), que va
    // por launch_matmul_hq41/hq51_cublas y usa Hgemm a proposito: ver el
    // comentario de ahi y el commit ece66b2.
    float beta = accumulate ? 1.0f : 0.0f;

    // Sin esto cuBLAS puede partir K (split-K) y juntar los trozos en el tipo de la salida, FP16, antes
    // de aplicar alpha. Con los expertos NVFP4 descomprimidos sin su factor (pesos hasta 6·448 y alpha
    // ~1e-4) esos parciales pasan de 65.504 y la salida sale infinita: lo hacía en Turing (2080 Ti, el
    // `down` de un experto del Inkling 2 con 47 tokens), no en Ada, por cómo elige cada una el reparto.
    const auto handle = g_cublas.current().handle;
    cublasSetMathMode(handle, cublasMath_t(CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    cublasGemmEx(handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);
}

} // namespace kernels
} // namespace helios
