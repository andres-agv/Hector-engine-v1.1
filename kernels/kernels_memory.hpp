// kernels/kernels_memory.hpp
// Copias, scatter de filas y embeddings por formato.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// MEMORY KERNELS
// ============================================================================

void launch_copy_fp16(
    const half* src, half* dst,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_scatter_rows_fp16(
    const half* rows,
    const int32_t* indices,
    half* output,
    int row_count,
    int row_width,
    int output_rows,
    cudaStream_t stream = nullptr
);

void launch_embedding_fp16(
    const int32_t* indices, // [batch, seq]
    const half* table,      // [vocab, dim]
    half* output,           // [batch, seq, dim]
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream = nullptr
);


void launch_embedding_hq51(
    const int32_t* indices,
    const uint8_t* table,
    half* output,
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream = nullptr
);

void launch_embedding_hq42(
    const int32_t* indices, const uint8_t* table, half* output,
    int batch_size, int seq_len, int vocab_size, int dim,
    cudaStream_t stream = nullptr
);

void launch_embedding_hq52(
    const int32_t* indices, const uint8_t* table, half* output,
    int batch_size, int seq_len, int vocab_size, int dim,
    cudaStream_t stream = nullptr
);

void launch_embedding_hq62(
    const int32_t* indices,
    const uint8_t* table,
    half* output,
    int batch_size,
    int seq_len,
    int vocab_size,
    int dim,
    cudaStream_t stream = nullptr
);

} // namespace kernels
} // namespace helios
