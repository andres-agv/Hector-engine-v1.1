// kernels/matmul/linear.cu
// ============================================================================
// LINEAR KERNELS - Matmul FP16, Embedding
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include "hqs_common.cuh"
#include "per_device.hpp"

namespace helios {
namespace kernels {
// Con pesos FP16 y pocas filas (el decode) va el GEMV propio de gemv_fp16.cu; con más, cuBLAS. Los
// mezcladores del Qwen4 son FP16 y cuBLAS los hacía a un 20-25 % del ancho de banda en Turing.

void launch_matmul_fp16_cublas(const half*, const half*, half*, int, int, int, cudaStream_t);
bool gemv_fp16_supported(const half* x, const half* w, int M, int K);
void launch_gemv_fp16(const half* x, const half* w, half* y, int M, int K, int N, cudaStream_t stream);

bool device_has_mma_turing() {
    struct Query { bool known = false, supported = false; };
    static PerDevice<Query> queries;
    Query& query = queries.current();
    if (!query.known) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, PerDevice<Query>::current_device());
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, PerDevice<Query>::current_device());
        query.known = true;
        query.supported = major * 10 + minor >= 75;
    }
    return query.supported;
}

bool device_has_m16n8k16() {
    struct Query { bool known = false, supported = false; };
    static PerDevice<Query> queries;
    Query& query = queries.current();
    if (!query.known) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, PerDevice<Query>::current_device());
        query.known = true;
        query.supported = major >= 8;
    }
    return query.supported;
}

void launch_matmul_fp16(
    const half* A, const half* B, half* C,
    int M, int K, int N,
    cudaStream_t stream
) {
    // HELIOS_GEMV_FP16_CUBLAS=1 vuelve a cuBLAS para comparar.
    static const bool cublas_only = getenv("HELIOS_GEMV_FP16_CUBLAS") != nullptr;
    if (!cublas_only && gemv_fp16_supported(A, B, M, K)) {
        launch_gemv_fp16(A, B, C, M, K, N, stream);
        return;
    }
    launch_matmul_fp16_cublas(A, B, C, M, K, N, stream);
}

// ============================================================================
// EMBEDDING KERNEL
// ============================================================================

__global__ void embedding_fp16_kernel(
    const int32_t* __restrict__ indices,
    const half* __restrict__ table,
    half* __restrict__ output,
    int total_tokens,
    int vocab_size,
    int dim
) {
    int token_idx = blockIdx.x;
    int dim_offset = threadIdx.x;
    
    if (token_idx >= total_tokens) return;
    
    int idx = indices[token_idx];
    
    // size_t obligatorio: la tabla PLE de Gemma 4 son 262144x8960 = 2.35e9
    // elementos, por encima de INT32_MAX. Con int, idx*dim desbordaba a
    // negativo para cualquier token por encima de ~239.600 — y 245237, el
    // marcador de espacio, sale en la segunda posicion de cualquier frase.
    // El resultado era un puntero salvaje y un acceso ilegal a memoria.
    if (idx < 0 || idx >= vocab_size) {
        for (int d = dim_offset; d < dim; d += blockDim.x) {
            output[size_t(token_idx) * dim + d] = __float2half(0.0f);
        }
        return;
    }
    
    const half* src = table + size_t(idx) * dim;
    half* dst = output + size_t(token_idx) * dim;
    
    for (int d = dim_offset; d < dim; d += blockDim.x) {
        dst[d] = src[d];
    }
}

void launch_embedding_fp16(
    const int32_t* indices,
    const half* table,
    half* output,
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream
) {
    int total_tokens = batch_size * seq_len;
    int block_size = min(256, dim);
    
    embedding_fp16_kernel<<<total_tokens, block_size, 0, stream>>>(
        indices, table, output, total_tokens, vocab_size, dim
    );
}

__global__ void embedding_hq51_kernel(
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ table,
    half* __restrict__ output,
    int total_tokens,
    int vocab_size,
    int dim
) {
    using namespace hqs;
    int token = blockIdx.x;
    if (token >= total_tokens) return;
    int row = indices[token];
    half* dst = output + size_t(token) * dim;
    if (row < 0 || row >= vocab_size) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[d] = __float2half(0.0f);
        }
        return;
    }

    const size_t blocks_per_row = (size_t(dim) + SUPER_BLOCK_SIZE - 1) /
                                  SUPER_BLOCK_SIZE;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const size_t block_index = size_t(row) * blocks_per_row +
                                   size_t(d) / SUPER_BLOCK_SIZE;
        const int in_block = d % SUPER_BLOCK_SIZE;
        const int group = in_block / GROUP_SIZE;
        const int in_group = in_block % GROUP_SIZE;
        const uint8_t* block = table + block_index * HQ51_BLOCK_SIZE;

        float min_f = 0.0f;
        float scoeff = 0.0f;
        decode_compact_group(block, group, min_f, scoeff, 1.0f / Q_MAX_5BIT);
        const uint8_t* payload = block + COMPACT_HEADER_SIZE + group * 5;
        uint64_t packed = uint64_t(payload[0]) |
                          (uint64_t(payload[1]) << 8) |
                          (uint64_t(payload[2]) << 16) |
                          (uint64_t(payload[3]) << 24) |
                          (uint64_t(payload[4]) << 32);
        uint32_t q = uint32_t((packed >> (in_group * 5)) & 0x1f);
        dst[d] = __float2half(fmaf(float(q), scoeff, min_f));
    }
}

void launch_embedding_hq51(
    const int32_t* indices,
    const uint8_t* table,
    half* output,
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream
) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || dim <= 0) return;
    int total_tokens = batch_size * seq_len;
    int block_size = min(256, dim);
    embedding_hq51_kernel<<<total_tokens, block_size, 0, stream>>>(
        indices, table, output, total_tokens, vocab_size, dim
    );
}

template<int BITS, int BLOCK_BYTES>
__global__ void embedding_hq_symmetric_kernel(
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ table,
    half* __restrict__ output,
    int total_tokens, int vocab_size, int dim
) {
    using namespace hqs;
    const int token = blockIdx.x;
    if (token >= total_tokens) return;
    const int row = indices[token];
    half* dst = output + size_t(token) * dim;
    if (row < 0 || row >= vocab_size) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = __float2half(0.0f);
        return;
    }
    const size_t blocks_per_row = (size_t(dim) + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const uint8_t* block = table +
            (size_t(row) * blocks_per_row + size_t(d) / SUPER_BLOCK_SIZE) * BLOCK_BYTES;
        const int in_block = d % SUPER_BLOCK_SIZE;
        const int group = in_block / GROUP_SIZE;
        const int lane = in_block % GROUP_SIZE;
        const float step = decode_symmetric_step(block, group);
        int code = 0;
        if constexpr (BITS == 4) {
            const uint8_t byte = block[SYMMETRIC_HEADER_SIZE + in_block / 2];
            code = (in_block & 1) ? (byte & 15) : (byte >> 4);
            code -= 8;
        } else {
            const int offset = SYMMETRIC_HEADER_SIZE + group * 5;
            uint64_t packed = 0;
            #pragma unroll
            for (int i = 0; i < 5; ++i) packed |= uint64_t(block[offset + i]) << (i * 8);
            code = int((packed >> (lane * 5)) & 31) - 16;
        }
        dst[d] = __float2half(float(code) * step);
    }
}

void launch_embedding_hq42(
    const int32_t* indices, const uint8_t* table, half* output,
    int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream
) {
    const int tokens = batch_size * seq_len;
    embedding_hq_symmetric_kernel<4, hqs::HQ42_BLOCK_SIZE>
        <<<tokens, min(256, dim), 0, stream>>>(indices, table, output, tokens, vocab_size, dim);
}

void launch_embedding_hq52(
    const int32_t* indices, const uint8_t* table, half* output,
    int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream
) {
    const int tokens = batch_size * seq_len;
    embedding_hq_symmetric_kernel<5, hqs::HQ52_BLOCK_SIZE>
        <<<tokens, min(256, dim), 0, stream>>>(indices, table, output, tokens, vocab_size, dim);
}

__global__ void embedding_hq62_kernel(
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ table,
    half* __restrict__ output,
    int total_tokens,
    int vocab_size,
    int dim
) {
    using namespace hqs;
    int token = blockIdx.x;
    if (token >= total_tokens) return;
    int row = indices[token];
    half* dst = output + size_t(token) * dim;
    if (row < 0 || row >= vocab_size) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[d] = __float2half(0.0f);
        }
        return;
    }

    const size_t blocks_per_row = (size_t(dim) + SUPER_BLOCK_SIZE - 1) /
                                  SUPER_BLOCK_SIZE;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const size_t block_index = size_t(row) * blocks_per_row +
                                   size_t(d) / SUPER_BLOCK_SIZE;
        const int in_block = d % SUPER_BLOCK_SIZE;
        const int group = in_block / GROUP_SIZE;
        const int in_group = in_block % GROUP_SIZE;
        const uint8_t* block = table + block_index * HQ62_BLOCK_SIZE;

        float min_f = 0.0f;
        float scoeff = 0.0f;
        decode_hq62_group(block, group, min_f, scoeff);
        const uint8_t* payload = block + HQ62_HEADER_SIZE + group * 6;
        uint64_t packed = uint64_t(payload[0]) |
                          (uint64_t(payload[1]) << 8) |
                          (uint64_t(payload[2]) << 16) |
                          (uint64_t(payload[3]) << 24) |
                          (uint64_t(payload[4]) << 32) |
                          (uint64_t(payload[5]) << 40);
        uint32_t q = uint32_t((packed >> (in_group * 6)) & 0x3f);
        dst[d] = __float2half(fmaf(float(q), scoeff, min_f));
    }
}

void launch_embedding_hq62(
    const int32_t* indices,
    const uint8_t* table,
    half* output,
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream
) {
    if (batch_size <= 0 || seq_len <= 0 || vocab_size <= 0 || dim <= 0) return;
    int total_tokens = batch_size * seq_len;
    int block_size = min(256, dim);
    embedding_hq62_kernel<<<total_tokens, block_size, 0, stream>>>(
        indices, table, output, total_tokens, vocab_size, dim
    );
}

} // namespace kernels
} // namespace helios
