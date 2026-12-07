// kernels/kernels_elementwise.hpp
// Elemento a elemento, split de tensores fusionados y activaciones.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// ELEMENTWISE KERNELS
// ============================================================================

void launch_add_fp16(
    const half* a, const half* b, half* c,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_mul_fp16(
    const half* a, const half* b, half* c,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_mul_scalar_tensor_fp16(
    const half* input, const half* scalar, half* output,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_scale_fp16(
    const half* input, half* output,
    float scalar,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_add_bias_fp16(
    const half* input,
    const half* bias,
    half* output,
    size_t total_elements,
    size_t dim,
    cudaStream_t stream = nullptr
);

// ============================================================================
// SPLIT KERNELS (single-launch, replaces cudaMemcpy loops)
// ============================================================================

// Split [batch_seq, A+B+C] → three tensors (for fused QKV)
void launch_split_3way(
    const half* src,
    half* dst_a, half* dst_b, half* dst_c,
    int batch_seq, int a_size, int b_size, int c_size,
    cudaStream_t stream = nullptr
);

// Split [batch_seq, A+B] → two tensors (for fused gate_up)
void launch_split_2way(
    const half* src,
    half* dst_a, half* dst_b,
    int batch_seq, int a_size, int b_size,
    cudaStream_t stream = nullptr
);

// Gather one layer from token-major packed PLE [rows, layers, dim].
void launch_ple_slice_fp16(
    const half* packed, half* output,
    int rows, int layers, int dim, int layer,
    cudaStream_t stream = nullptr
);

// ============================================================================
// ACTIVATION KERNELS
// ============================================================================

void launch_silu_fp16(
    const half* input, half* output,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_gelu_fp16(
    const half* input, half* output,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_softmax_fp16(
    const half* input, half* output,
    int batch_size, int seq_len,
    cudaStream_t stream = nullptr
);

// Fused activation × mul (replaces act(gate) + mul(gate, up))
void launch_silu_mul_fp16(
    const half* gate, const half* up, half* output,
    size_t numel,
    cudaStream_t stream = nullptr
);

// gelu(gate) redondeado a fp16 por up (fila r de up en r*up_stride + up_offset).
void launch_gelu_mul_rounded_fp16(
    const half* gate, const half* up, half* output,
    int rows, int dim, int up_stride, int up_offset,
    cudaStream_t stream = nullptr
);

void launch_gelu_mul_fp16(
    const half* gate, const half* up, half* output,
    size_t numel,
    cudaStream_t stream = nullptr
);

void launch_softcap_fp16(
    const half* input, half* output,
    float cap, size_t numel,
    cudaStream_t stream = nullptr
);

} // namespace kernels
} // namespace helios
