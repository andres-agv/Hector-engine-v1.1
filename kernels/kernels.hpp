// kernels/kernels.hpp
// ============================================================================
// HELIOS KERNELS - Public API
// ============================================================================
// Registra todos los kernels CUDA en el Engine.
// Diseño polimórfico: kernels se registran por OpTypeID + DTypeID
//

#pragma once

#include "engine.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace helios {
namespace kernels {

// ============================================================================
// KERNEL REGISTRATION
// ============================================================================

// Register all available kernels
void register_all_kernels(Engine& engine);

// Register by category (for selective loading)
void register_elementwise_kernels(Engine& engine);
void register_activation_kernels(Engine& engine);
void register_norm_kernels(Engine& engine);
void register_linear_kernels(Engine& engine);    // matmul
void register_attention_kernels(Engine& engine);
void register_memory_kernels(Engine& engine);    // copy, embedding

// ============================================================================
// MATMUL HQS LAUNCH FUNCTIONS
// ============================================================================



void launch_matmul_hq31(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

void launch_matmul_hq41(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

void launch_matmul_hq51(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

void launch_matmul_hq42(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream = nullptr
);

void launch_matmul_hq52(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream = nullptr
);

// Experimental x.3. group is part of the on-disk dtype (16 or 32).
void launch_matmul_hqs_v3(const half*, const uint8_t*, half*, int M, int K, int N,
                           int bits, int group, cudaStream_t stream = nullptr);
void launch_embedding_hqs_v3(const int32_t*, const uint8_t*, half*, int batch, int seq,
                              int vocab, int dim, int bits, int group, cudaStream_t stream = nullptr);
void launch_dequant_hqs_v3(const uint8_t*, half*, int K, int N,
                           int bits, int group, cudaStream_t stream = nullptr);

// HQS v4 (hq44): affine 4-bit with 5-bit group scales and mins, 152 B per 256 weights.
void launch_matmul_hq44(const half*, const uint8_t*, half*, int M, int K, int N, cudaStream_t stream = nullptr);
void launch_dequant_hq44(const uint8_t*, half*, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_hq44(const int32_t* indices, const uint8_t* table, half* output,
                            int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream = nullptr);
// HQ8: symmetric 8-bit HQS (kernels/hq8_gemv.cuh).
void launch_matmul_hq8(const half*, const uint8_t*, half*, int M, int K, int N, cudaStream_t stream = nullptr);
void launch_dequant_hq8(const uint8_t*, half*, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_hq8(const int32_t* indices, const uint8_t* table, half* output,
                           int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream = nullptr);

// FP16 x FP16 matmul (for activations, non-quantized weights)
void launch_matmul_fp16(
    const half* A,          // [M, K]
    const half* B,          // [K, N]
    half* C,                // [M, N]
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

// Gemma 4 visual patch frontier. Pixel values are transformed from [0,1] to
// [-1,1] before the FP16 cast; the second kernel adds learned X/Y positions
// and leaves padding coordinates (-1,-1) unchanged.
void launch_gemma4_patch_input_fp16(
    const float* input,
    half* output,
    size_t elements,
    cudaStream_t stream = nullptr
);

void launch_gemma4_add_xy_position_fp16(
    half* hidden,
    const half* table,
    const int32_t* positions,
    uint32_t patches,
    uint32_t hidden_size,
    uint32_t position_embedding_size,
    cudaStream_t stream = nullptr
);

// Learned bounds used by every clippable visual linear. Bounds are FP16
// scalar tensors from the HNF and may be applied in-place.
void launch_clamp_tensor_bounds_fp16(
    const half* input,
    const half* minimum,
    const half* maximum,
    half* output,
    size_t elements,
    cudaStream_t stream = nullptr
);

// Per-head RMSNorm followed by optional Gemma 4 2-D RoPE and transpose from
// token-major [patches, heads, head_dim] to head-major
// [heads, patches, head_dim]. `weight == nullptr` selects the weightless V
// norm; `apply_rope == false` skips RoPE.
void launch_gemma4_vision_norm_rope_transpose_fp16(
    const half* input,
    const half* weight,
    const int32_t* positions,
    half* output_head_major,
    uint32_t patches,
    uint32_t heads,
    uint32_t head_dim,
    float eps,
    float theta,
    bool apply_rope,
    cudaStream_t stream = nullptr
);

// Full bidirectional visual attention. Q/K/V and output are head-major.
// Scores and probabilities are FP16, while softmax reductions are FP32.
bool launch_gemma4_vision_attention_fp16(
    const half* q_head_major,
    const half* k_head_major,
    const half* v_head_major,
    const int32_t* positions,
    half* scores,
    half* output_head_major,
    uint32_t patches,
    uint32_t heads,
    uint32_t head_dim,
    float scale,
    cudaStream_t stream = nullptr
);

void launch_gemma4_vision_head_to_token_fp16(
    const half* input_head_major,
    half* output_token_major,
    uint32_t patches,
    uint32_t heads,
    uint32_t head_dim,
    cudaStream_t stream = nullptr
);

// Spatial 3x3 average pooling. The FP32 result intentionally preserves the
// post-FP16-pool sqrt(hidden) scale used by upstream before standardization.
/// Gemma 4 «unified»: suma a cada parche su posicion factorizada (X + Y).
/// `ids` es [tokens, 2]; un -1 marca relleno y aporta cero.
void launch_gemma4_unified_pos_add_fp16(
    const half* table,
    const int32_t* ids,
    half* hidden,
    int tokens, int dim, int posemb,
    cudaStream_t stream);

void launch_gemma4_vision_pool3x3_fp32(
    const half* hidden,
    float* pooled,
    uint32_t patch_columns,
    uint32_t patch_rows,
    uint32_t hidden_size,
    cudaStream_t stream = nullptr
);

// Gemma 4 standardize (26B): output = fp16((input - bias) * scale), in FP32.
// The pooled features pass the FP16 range before the bias subtraction cancels
// them, so this replaces the plain FP32→FP16 cast when the tower declares it.
void launch_gemma4_vision_standardize_fp16(
    const float* input,
    const half* bias,
    const half* scale,
    half* output,
    uint32_t rows,
    uint32_t hidden_size,
    cudaStream_t stream);

void launch_fp32_to_fp16(
    const float* input,
    half* output,
    size_t elements,
    cudaStream_t stream = nullptr
);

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

// ============================================================================
// ATTENTION KERNEL
// ============================================================================

void launch_attention_fp16(
    const half* q,          // [batch, seq_q, heads, head_dim]
    const half* k,          // [batch, seq_kv, kv_heads, head_dim]
    const half* v,          // [batch, seq_kv, kv_heads, head_dim]
    half* output,           // [batch, seq_q, heads, head_dim]
    int batch_size,
    int seq_q,
    int seq_kv,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal,
    int window_size,
    cudaStream_t stream = nullptr
);

// ============================================================================
// KV CACHE OPERATIONS
// ============================================================================

// Update KV cache with new K/V at position
void launch_kv_cache_update(
    const half* new_k,      // [batch, seq_len, kv_heads, head_dim]
    const half* new_v,      // [batch, seq_len, kv_heads, head_dim]
    half* k_cache,          // [batch, max_seq, kv_heads, head_dim]
    half* v_cache,          // [batch, max_seq, kv_heads, head_dim]
    int batch_size,
    int seq_len,            // Number of new tokens to write
    int kv_heads,
    int head_dim,
    int max_seq_len,
    int position,           // Starting position to write
    cudaStream_t stream = nullptr
);

// Device-pointer variant: position leído de device (CUDA Graph replay)
void launch_kv_cache_update_dp(
    const half* new_k,
    const half* new_v,
    half* k_cache,
    half* v_cache,
    int batch_size,
    int seq_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* d_position,
    cudaStream_t stream
);

// Attention with KV cache (autoregressive)
void launch_attention_cached_fp16(
    const half* q,          // [batch, 1, heads, head_dim] - single query
    const half* k_cache,    // [batch, max_seq, kv_heads, head_dim]
    const half* v_cache,    // [batch, max_seq, kv_heads, head_dim]
    half* output,           // [batch, 1, heads, head_dim]
    int batch_size,
    int seq_len,            // Valid length in cache
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    float scale,
    int window_size,
    cudaStream_t stream = nullptr
, int cache_slots = 0);

// Prefill sobre cache: S_new queries atienden causalmente a [0..past+q_idx]
void launch_attention_prefill_cached_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream, int cache_slots = 0);

// Lo mismo, pero ninguna query ve claves desde key_limit: los tokens de relleno de un codificador
// (FLUX.2) atienden solo al prompt real, como con la máscara de relleno de transformers.
void launch_attention_prefill_limited_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int key_limit,
    cudaStream_t stream, int cache_slots = 0);

// Same FP32 arithmetic/partitioning, coalesced shared-memory merge and ring walk.
void launch_attention_prefill_cached_coalesced_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream, int cache_slots = 0);

// Device-pointer variant: seq_len (total_seq) leído de device (CUDA Graph replay)
void launch_attention_cached_fp16_dp(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    half* output,
    int batch_size,
    const int32_t* d_seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    float scale,
    int window_size,
    cudaStream_t stream
, int cache_slots = 0);

// Decode with the same FP32 partitions/reduction as the device-pointer
// reference, distributed over separate CTAs. Caller owns stable workspace.
size_t attention_cached_split_workspace_bytes(int batch_size, int num_heads);
void launch_attention_cached_fp16_split_dp(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    float* partials, int batch_size, const int32_t* d_seq_len,
    int num_heads, int num_kv_heads, int head_dim, int max_seq_len,
    float scale, int window_size, cudaStream_t stream, int cache_slots = 0);

// Decode split along the sequence into `splits` CTAs per head plus a merge.
// Summation order differs from the reference; caller owns stable workspace.
// Cached prefill as FP32 GEMMs over key blocks (tensor cores via cuBLAS) with
// masked partial softmax and an online merge. Returns false if cuBLAS or the
// process-wide workspace are unavailable; callers keep the reference kernel.
// [bidir_begin, bidir_end): absolute positions inside this chunk whose queries
// also see each other's later keys (one image of Gemma 4 12B). Empty = causal.
bool launch_attention_prefill_gemm_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads, int head_dim,
    int max_seq_len, float scale, int window_size, cudaStream_t stream, int cache_slots,
    int bidir_begin = 0, int bidir_end = 0);

// Fused causal prefill (FlashAttention-2 style, tensor cores): head_dim 128
// full-attention layers, and head_dim 256 / 512 with sliding windows, wrapped
// rings and the image block. Returns false for shapes it does not handle.
// mma m16n8k16 con FP16 pide sm_80: en una Turing esos kernels compilan vacíos y
// hay que ir por la ruta genérica. Mira la GPU activa del hilo.
bool device_has_m16n8k16();
// sm_75 or newer: mma.sync m16n8k8 and ldmatrix (the fully bidirectional flash attention).
bool device_has_mma_turing();

bool launch_attention_prefill_flash_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads, int head_dim,
    int max_seq_len, float scale, int window_size, cudaStream_t stream, int cache_slots,
    int bidir_begin = 0, int bidir_end = 0);

// Specialized non-ring global decode: H16, KVH1, HD512, FP16 K/V.
void launch_attention_global_grouped_dp(const half* q, const half* k, const half* v, half* out, float* partials,
    const int32_t* seq, float scale, int splits, int min_chunk, cudaStream_t stream);
size_t attention_flash_decode_workspace_bytes(int num_heads, int head_dim, int splits);
void launch_attention_flash_decode_dp(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    float* partials, const int32_t* d_seq_len, int num_heads, int num_kv_heads,
    int head_dim, float scale, int window_size, int cache_slots, int splits,
    int min_chunk, cudaStream_t stream);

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

// ============================================================================
// MATMUL cuBLAS ACCELERATED (dequant + tensor cores)
// ============================================================================



// Gemma 4 MoE. indices y weights son [L, K]: expertos por probabilidad descendente
// y, si empatan, por id ascendente.
void launch_moe_router_input(const half* hidden, const half* scale, float* output, int L, int H,
                             float eps, float factor, cudaStream_t stream);
void launch_moe_logits(const float* input, const half* weights, float* logits, int L, int E, int H,
                       cudaStream_t stream);
void launch_moe_route(const float* logits, const half* expert_scale, int32_t* indices, float* weights,
                      int L, int E, int K, cudaStream_t stream);
// Solo para comparar con el oráculo: las probabilidades que moe_route descarta.
void launch_moe_probabilities(const float* logits, float* probabilities, int L, int E, cudaStream_t stream);
// gelu(gate) * up de una salida [M, 2I] de gate_up. Escribe [M, P]: P >= I son las
// columnas físicas de down, y las que sobran quedan a cero.
// Con `silu`, la activación es SiLU (Qwen) en vez de GELU (Gemma).
void launch_moe_gate_up_mul(const half* gate_up, half* output, int M, int I, int P, cudaStream_t stream,
                            bool silu = false);
// Qwen: la entrada del enrutador es la salida de la norma, solo pasada a FP32.
void launch_moe_widen(const half* input, float* output, size_t count, cudaStream_t stream);
// Qwen3.5 MoE: dense <- experts + sigmoide(gate · input) · dense, token a token.
void launch_moe_add_gated_shared(const half* input, const half* gate, const half* experts, half* dense,
                                 int L, int H, cudaStream_t stream);
// Rellena con ceros cada fila de [M, logical] hasta [M, physical].
void launch_pad_columns_fp16(const half* input, half* output, int M, int logical, int physical,
                             cudaStream_t stream);
// Caché de expertos, para un MoE cuyos expertos no caben todos en la VRAM. Los tensores de
// expertos de siempre pasan a ser la copia en RAM, lenta de leer desde la tarjeta (la
// completa, o solo la reserva con los que no están en VRAM); `gate_up` y `down` son los
// que hay en VRAM, con los mismos bytes por experto.
// Un experto elegido que no está en la caché se lee de la RAM: sale bien, solo más despacio.
struct MoeExpertCache {
    const int32_t* slot_map = nullptr;   // [E]: hueco de VRAM de cada experto (>= 0) o, si
                                         // no está, su sitio en la copia de RAM (-1 - sitio)
    const void* gate_up = nullptr;       // [huecos, 2I, H]
    const void* down = nullptr;          // [huecos, H, P]
    int32_t* record = nullptr;           // [K], solo decode: el experto de cada puesto, con
                                         // MOE_CACHE_MISS si hubo que leerlo de la RAM
};
constexpr int32_t MOE_CACHE_MISS = 1 << 30;
// Modo mapeo (expert_cache.hpp): los expertos que no están en VRAM no se pueden leer de la
// RAM en cualquier momento, así que, antes de calcular una capa, quien lleva la caché los
// copia a un anillo anclado y apunta el mapa a él. Se registra un enganche por mapa de capa;
// los kernels de expertos lo llaman con el stream ya parado y los índices en la CPU, y al
// volver el mapa ya está en la tarjeta. Mientras haya alguno, el decode no va en CUDA Graph.
using MoeFetchHook = void (*)(void* owner, const int32_t* slot_map, const int32_t* host_indices, size_t count);
void set_moe_fetch_hook(const int32_t* slot_map, MoeFetchHook hook, void* owner);   // hook nullptr: lo quita
bool moe_fetch_registered(const int32_t* slot_map);
bool moe_fetch_any();
// Llama al enganche del mapa, si lo hay; false si no hay.
bool moe_fetch(const int32_t* slot_map, const int32_t* host_indices, size_t count);
// Un solo token sin pasar por la CPU, capturable en un CUDA Graph: lee `indices` y
// `weights` al ejecutarse, así que pueden cambiar entre repeticiones del grafo.
// gate_up y down son FP16 o HQ44, cada uno por su lado.
void launch_moe_experts_decode(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, bool gate_up_hq44, const void* down, bool down_hq44,
                               half* gate_up_scratch, half* hidden_scratch, half* rows_scratch, half* output,
                               int K, int H, int I, int P, cudaStream_t stream, bool silu = false,
                               const MoeExpertCache* cache = nullptr);
// gate_up es [E, 2I, H] y down [E, H, P]. Sincroniza: no es capturable en un grafo.
void run_moe_experts_reference(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, bool gate_up_hq44, const void* down, bool down_hq44,
                               half* output,
                               int L, int E, int K, int H, int I, int P, cudaStream_t stream, bool silu = false,
                               const MoeExpertCache* cache = nullptr);

void launch_matmul_fp16_cublas(
    const half* A, const half* B, half* C,
    int M, int K, int N, cudaStream_t stream = nullptr
);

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

// Gated DeltaNet (Qwen3.5): convolución causal con memoria y regla delta con estado.
// `x` y `out` son [L, C]; `weight`, [C, K]; `state`, [C, dilation·(K-1)] en FP32 con la
// muestra más antigua primero, y se actualiza. `out` no puede ser `x`. Con `dilation` D, la
// muestra j del núcleo es la de D·(K-1-j) tokens antes (la PLE del Qwen4).
void launch_causal_conv_silu(const half* x, const half* weight, float* state, half* out,
                             int L, int C, int K, cudaStream_t stream, int dilation = 1);
// `mixed` es [L, 2·nk·dk + nv·dv] (consulta, clave y valor ya convolucionados); `z`,
// [L, nv·dv]; `a` y `b`, [L, nv]. `state` es [nv, dk, dv] en FP32 y se actualiza. Los tokens se
// recorren en orden, así que L de golpe da lo mismo que de uno en uno.
void launch_gated_delta_rule(const half* mixed, const half* z, const half* a, const half* b,
                             const half* a_log, const half* dt_bias, const half* norm_w,
                             float* state, half* out,
                             int L, int nk, int nv, int dk, int dv, float eps, cudaStream_t stream,
                             bool gate_sigmoid = false);   // la puerta de salida: SiLU o sigmoide (Qwen4)
// Atención con puerta (Qwen3.5): `doubled` es [rows, heads, 2·head_dim]; la primera mitad de
// cada cabeza es la consulta y la segunda la puerta. Y x <- x · sigmoide(gate).
void launch_split_query_gate(const half* doubled, half* query, half* gate,
                             int rows, int num_heads, int head_dim, cudaStream_t stream);
void launch_sigmoid_mul(half* x, const half* gate, size_t count, cudaStream_t stream);

// Qwen4 MoE (kernels/hyper_conn.cu): hyper-connections de n corrientes de D y la PLE de n-gramas.
// Norma RMS por grupos de `group` canales con un peso por canal de toda la fila (groups·group).
void launch_hc_rmsnorm(const half* x, const half* w, half* out, size_t rows, int group, int groups, float eps,
                       cudaStream_t stream);
// out [rows, n, D] <- x [rows, D] repetida en las n corrientes.
void launch_hc_expand(const half* x, half* out, size_t rows, int n, int D, cudaStream_t stream);
// En su sitio: mode 0, x <- silu(x·scale); mode 1, x <- 2·sigmoide(x·scale).
void launch_hc_act(half* x, size_t count, float scale, int mode, cudaStream_t stream);
// out [rows, D] <- media sobre las n corrientes de sigmoide(u) ⊙ hn, con u y hn [rows, n, D].
void launch_hc_mix(const half* hn, const half* u, half* out, size_t rows, int n, int D, cudaStream_t stream);
// H [rows, n, D] += w [rows, n] ⊗ y [rows, D].
void launch_hc_inject(half* H, const half* w, const half* y, size_t rows, int n, int D, cudaStream_t stream);

// Los enteros de la PLE, en un tensor INT32 en la GPU: ngram, cabezas por orden, eos, el token
// de imagen, los ngram multiplicadores de 64 bits (parte baja y alta), y por cabeza
// ((ngram-1)·cabezas por orden) su tamaño y después su desplazamiento en la tabla.
struct PleParams {
    static constexpr int kMaxNgram = 4;
    static size_t count(int ngram, int heads) { return 4 + 2 * size_t(ngram) + 2 * size_t(heads); }
};
// ids [L, heads] de las filas de la tabla para los L tokens; `hist` [ngram-1] en FP32 lleva la
// historia entre llamadas (id + 1, 0 si no hay) y se actualiza. Un eos la vacía.
void launch_ple_ngram(const int32_t* tokens, float* hist, const int32_t* params, int32_t* ids, int L,
                      cudaStream_t stream);
// out [count/row, row] <- las filas ids de `table` (puede estar en RAM o en un fichero
// mapeado), en FP16 o por bloques de 32: Q8_0 (q8_b32) o IQ4_NL (iq4nl_b32).
enum class PleTableFormat { FP16 = 0, Q8 = 1, IQ4NL = 2 };
// Con `ids` nulo, la fila i/row de `table` (las filas ya vienen en orden).
void launch_ple_lookup(const void* table, PleTableFormat format, const int32_t* ids, half* out, size_t count,
                       int row, cudaStream_t stream);
// Bytes de una fila de `row` pesos en ese formato.
size_t ple_row_bytes(PleTableFormat format, int row);
// La tabla en un fichero mapeado que la GPU no puede leer (Windows: ni HMM ni anclarla
// entera, que son 11 GB en el Qwen4 35B). Se esperan los ids, la CPU copia sus filas en
// orden a un búfer anclado pequeño y el kernel las lee de ahí. Sincroniza el stream: no
// cabe en un CUDA Graph.
class PleStaging {
public:
    PleStaging() = default;
    PleStaging(const PleStaging&) = delete;
    PleStaging& operator=(const PleStaging&) = delete;
    ~PleStaging();
    void lookup(const void* table, size_t table_rows, PleTableFormat format, const int32_t* ids, half* out,
                size_t count, int row, cudaStream_t stream);
    size_t calls() const { return calls_; }
    size_t rows() const { return rows_; }
    double seconds() const { return seconds_; }
private:
    int32_t* ids_ = nullptr;
    uint8_t* rows_buffer_ = nullptr;
    size_t ids_capacity_ = 0, rows_capacity_ = 0;
    size_t calls_ = 0, rows_ = 0;
    double seconds_ = 0;
};
// out [rows, n, D] <- sigmoide(g) · v por corriente, con g = raíz con signo de (kn · qn) / √D.
void launch_ple_gate(const half* kn, const half* qn, const half* v, half* out, size_t rows, int n, int D,
                     cudaStream_t stream);


// ============================================================================
// FLUX.2 [klein]: el transformer de difusión (kernels/flux2.cu, src/flux2_dit.cpp)
// ============================================================================
// LayerNorm sin afín de filas FP32 con modulación: (x - mu)/sigma * (1 + scale) + shift, a FP16.
void launch_flux2_ln_mod(const float* x, const half* shift, const half* scale, half* out, int rows, int width, float eps,
                         cudaStream_t stream);
// h (FP32) += gate[c] * y: el residuo con puerta de cada bloque.
void launch_flux2_gated_add(float* h, const half* gate, const half* y, int rows, int width, cudaStream_t stream,
                            bool tanh_gate = false);
void launch_flux2_to_f32(const half* in, float* out, size_t count, cudaStream_t stream);
// silu(primera mitad) * segunda mitad de cada fila, con zancadas de entrada y salida.
void launch_flux2_swiglu(const half* in, int in_stride, half* out, int out_stride, int rows, int half_width,
                         cudaStream_t stream);
// RMSNorm por cabeza de q y k con su peso, y RoPE de pares intercalados con las tablas cos/sin
// [fila, head_dim] desde la fila row0; v se copia si v_out es otro búfer. Puede ir en el sitio.
void launch_flux2_qk_prep(const half* q_in, const half* k_in, const half* v_in, int in_stride, half* q_out, half* k_out,
                          half* v_out, int out_stride, const half* q_norm, const half* k_norm, const float* cos_table,
                          const float* sin_table, int row0, int rows, int heads, int head_dim, float eps,
                          cudaStream_t stream);
// Paso de Euler del flujo: latents (FP32) += dt * velocity, y su copia en FP16.
void launch_flux2_euler(float* latents, half* latents16, const half* velocity, float dt, size_t count, cudaStream_t stream);


// FLUX.2 [klein]: el VAE (kernels/flux2_vae.cu, src/flux2_vae.cpp). FP32, NCHW.
// GroupNorm con afín (y SiLU si se pide); `partial` tiene 2·groups·(chunks + 1) doubles.
void launch_vae_group_norm(const float* x, float* out, int channels, size_t hw, int groups, const half* gamma, const half* beta,
                           float eps, bool silu, double* partial, int chunks, cudaStream_t stream);
// Solo las estadísticas: devuelve (media, 1/σ) de cada grupo, en `partial`.
const double* launch_vae_group_stats(const float* x, int channels, size_t hw, int groups, float eps, double* partial, int chunks,
                                     cudaStream_t stream);
// GroupNorm aplicado al leer la entrada de una convolución 3×3; `affine` (2·canales floats) es
// donde se deja como afín por canal.
struct VaeConvNorm {
    const double* stats = nullptr;       // GroupNorm; nulo: la norma RMS por píxel de `pixel_scale`
    const half* gamma = nullptr;
    const half* beta = nullptr;          // nulo: sin desplazamiento
    float* affine = nullptr;
    int channels_per_group = 1;
    bool silu = false;
    const float* pixel_scale = nullptr;  // factor por píxel de la entrada (launch_vae_rms_scale)
};
// La norma RMS por píxel de Qwen-Image-2.1 (F.normalize sobre canales · √C): scale[p] por píxel.
void launch_vae_rms_scale(const float* x, int channels, size_t hw, float* scale, cudaStream_t stream);
// out = x · scale[p] · γ[c]: la norma RMS aplicada sin convolución detrás.
void launch_vae_rms_apply(const float* x, const float* scale, const half* gamma, float* out, int channels, size_t hw,
                          cudaStream_t stream);
// out [out_channels, H, W] += el DupUp3D de in [in_channels, H/2, W/2] (ft copias temporales, la última).
void launch_vae_dup_up_add(const float* in, float* out, int in_channels, int out_channels, int H, int W, int ft, cudaStream_t stream);
// out [out_channels, H, W] += el AvgDown3D de in [in_channels, H·fs, W·fs] (ft copias temporales, la
// primera de relleno con ceros si ft = 2).
void launch_vae_avg_down_add(const float* in, float* out, int in_channels, int out_channels, int H, int W, int ft, int fs,
                             cudaStream_t stream);
// Atención de una cabeza en FP32 (TF32) sobre tokens × dim planos por canal ([dim, tokens]):
// out = softmax(QᵀK/√dim)·V. `scores`: tokens² floats.
void launch_vae_attention_f32(const float* q, const float* k, const float* v, float* out, int tokens, int dim, float* scores,
                              cudaStream_t stream);
// Convolución k×k (1 o 3) con sesgo; pesos [Co, Ci·k·k] y sesgo en FP16 (los del HNF); H×W es la
// salida. `mode`: 0, paso 1 con relleno 1; 1, la entrada mide la mitad y se aumenta ×2 por el
// vecino más cercano; 2, la entrada mide el doble, paso 2 y un cero abajo y a la derecha (solo
// 3×3). Con `accumulate` se suma a lo que ya hay en `out` (el residuo); con `norm`, la entrada se
// normaliza al leerla (solo 3×3) y la multiplicación va en FP16; sin ella, en TF32 con los pesos
// pasados a FP32 en `weight32` (Co·Ci·k·k floats).
void launch_vae_conv(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels, int H,
                     int W, int kernel, int mode, bool accumulate, void* workspace, size_t workspace_bytes, float* weight32,
                     cudaStream_t stream, const VaeConvNorm* norm = nullptr);
// Convolución 1×1 por franjas de píxeles que puede escribir encima de su entrada: cada franja lee
// solo sus píxeles y se escribe después de calcularla entera. `out` puede empezar en `x` o en
// cualquier canal de `x` (con los mismos píxeles por canal).
void launch_vae_conv1x1_over(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels,
                             size_t pixels, void* workspace, size_t workspace_bytes, float* weight32, cudaStream_t stream);
void launch_vae_half_to_float(const half* in, float* out, size_t count, cudaStream_t stream);
// [C, P] FP32 ↔ [P, C] FP16, para la atención del bloque medio.
void launch_vae_to_tokens(const float* in, half* out, int channels, size_t pixels, cudaStream_t stream);
void launch_vae_from_tokens(const half* in, float* out, int channels, size_t pixels, cudaStream_t stream);

} // namespace kernels
} // namespace helios
