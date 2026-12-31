// kernels/kernels_norm_rope.hpp
// Normalizaciones y RoPE (kernels/basic/normalization.cu, kernels/basic/rope.cu).

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// NORMALIZATION KERNELS
// ============================================================================

void launch_rmsnorm_fp16(
    const half* input,      // [batch, dim]
    const half* weight,     // [dim]
    half* output,           // [batch, dim]
    int batch_size,
    int dim,
    float eps,
    cudaStream_t stream = nullptr
);

void launch_rmsnorm_no_weight_fp16(
    const half* input,
    half* output,
    int batch_size,
    int dim,
    float eps,
    cudaStream_t stream = nullptr
);

// x = rmsnorm(x)*w1; hidden += x; [hidden *= scalar]; [normed = rmsnorm(hidden)*w2].
// Bits idénticos a la secuencia separada; scalar, w2 y normed pueden ser nulos.
void launch_rmsnorm_residual_fp16(
    half* x, const half* w1, half* hidden,
    const half* scalar, const half* w2, half* normed,
    int rows, int dim, float eps,
    cudaStream_t stream = nullptr
);

void launch_fused_add_rmsnorm_fp16(
    const half* a, const half* b, const half* weight,
    half* residual_out, half* normed_out,
    int batch_size, int dim, float eps,
    cudaStream_t stream = nullptr
);

void launch_layernorm_fp16(
    const half* input,
    const half* weight,
    const half* bias,       // Can be nullptr
    half* output,
    int batch_size,
    int dim,
    float eps,
    cudaStream_t stream = nullptr
);

// ============================================================================
// ROPE KERNEL
// ============================================================================


// Single tensor RoPE
void launch_rope_inplace_fp16(
    half* qk,               // Single Q or K tensor
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,         // Dims to rotate (<= head_dim). 0 = full head_dim.
    int position_offset,
    float theta,
    float scaling_factor = 1.0f,  // Linear position scaling. 1.0 = none.
    cudaStream_t stream = nullptr
);

// QK-norm + RoPE fusionado (Qwen3): rmsnorm por-head de Q y K + RoPE, 1 kernel
void launch_qk_norm_rope_fp16(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3 = nullptr,
    int axes3_limit = 1 << 30);

// `positions3`, en las tres: posición de cada fila en tres ejes [seq_len, 3] (Qwen3.5 con
// imágenes). Sin ella la posición es el puesto en la caché.
void launch_qk_norm_rope_kv_fp16(
    half* q, half* k, const half* v, const half* q_norm_w, const half* k_norm_w,
    half* k_cache, half* v_cache,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset,
    const int32_t* d_position_offset, int max_seq_len, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3 = nullptr,
    int axes3_limit = 1 << 30);

void launch_qk_norm_rope_fp16_dp(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, const int32_t* d_position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3 = nullptr,
    int axes3_limit = 1 << 30);

// Device-pointer variant: position_offset leído de device (CUDA Graph replay)
void launch_rope_inplace_fp16_dp(
    half* qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    const int32_t* d_position_offset,
    float theta,
    float scaling_factor,
    cudaStream_t stream
);

// Gemma 4 proportional RoPE rotates cross-half pairs selected by a proportion
// of head_dim. It is not equivalent to ordinary contiguous partial RoPE.
void launch_rope_proportional_inplace_fp16(
    half* qk,
    int batch_size, int seq_len,
    int num_heads, int head_dim,
    float rotary_proportion,
    int position_offset,
    float theta,
    float scaling_factor = 1.0f,
    cudaStream_t stream = nullptr
);

void launch_rope_proportional_inplace_fp16_dp(
    half* qk,
    int batch_size, int seq_len,
    int num_heads, int head_dim,
    float rotary_proportion,
    const int32_t* d_position_offset,
    float theta,
    float scaling_factor,
    cudaStream_t stream
);

} // namespace kernels
} // namespace helios
