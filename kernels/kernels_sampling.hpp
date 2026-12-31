// kernels/kernels_sampling.hpp
// Muestreo: argmax y top-k (kernels/basic/sampling.cu).

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// SAMPLING KERNELS
// ============================================================================

void launch_argmax_fp16(
    const half* input,      // [vocab_size]
    int32_t* output,        // [1] - token ID
    int vocab_size,
    cudaStream_t stream = nullptr
);

void launch_top_k(
    const half* input,              // [vocab_size]
    float* top_values,              // [k]
    int32_t* top_indices,           // [k]
    int vocab_size,
    int k,
    cudaStream_t stream = nullptr
);

} // namespace kernels
} // namespace helios
