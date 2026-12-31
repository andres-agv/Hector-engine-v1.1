// kernels/kernels_attention.hpp
// Atención: naive, prefill sobre la caché, decode y caché KV.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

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

// Prueba de calidad del KV cuantizado (kv_round.cu; HELIOS_KV_PRUEBA=hq8|fila8|hq4): las dos escrituras del
// KV redondean lo que acaban de escribir, que sigue en FP16. Apagada no lanza nada.
enum class KvRound { Off, Hq8, Row8, Hq4 };
KvRound kv_round_mode(const char* name);
// Para medir varios modos con el modelo ya cargado; un grafo de CUDA capturado se queda con el suyo.
void set_kv_round(KvRound mode);
void launch_kv_round(half* k_cache, half* v_cache, int seq_len, int kv_heads, int head_dim, int slots, int position,
                     const int32_t* d_position, cudaStream_t stream);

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
    int bidir_begin = 0, int bidir_end = 0,
    // QSA del Qwen4 (qsa.cu): máscara [seq_new, qsa_words] de los grupos de qsa_ratio elegidos.
    const uint32_t* qsa_mask = nullptr, int qsa_words = 0, int qsa_ratio = 4);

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
// qsa_list: the groups the QSA indexer chose for this query (launch_qsa_select), or nullptr.
void launch_attention_flash_decode_dp(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    float* partials, const int32_t* d_seq_len, int num_heads, int num_kv_heads,
    int head_dim, float scale, int window_size, int cache_slots, int splits,
    int min_chunk, cudaStream_t stream, const int* qsa_list = nullptr, int qsa_ratio = 4);

// El KV en 8 bits (kv8.cuh, src/core/kv_format.hpp): las filas de `kv_heads * head_dim` valores son múltiplo de 256.
// Guardar filas FP16 nuevas (anillo; la posición, de `d_position` si no es nulo) y devolver filas a FP16.
void launch_kv8_store(const half* new_k, const half* new_v, uint8_t* k_cache, uint8_t* v_cache, int rows, int kv_heads,
                      int head_dim, int slots, int position, const int32_t* d_position, cudaStream_t stream);
void launch_kv8_expand(const uint8_t* cache, half* out, int rows, int row_values, cudaStream_t stream);
// Los mismos kernels de arriba leyendo de esa caché. false: geometría o GPU que no llevan (el GEMM las lleva todas).
bool launch_attention_flash_decode_kv8_dp(
    const half* q, const uint8_t* k_cache, const uint8_t* v_cache, half* output, float* partials,
    const int32_t* d_seq_len, int num_heads, int num_kv_heads, int head_dim, float scale, int window_size,
    int cache_slots, int splits, int min_chunk, cudaStream_t stream, const int* qsa_list = nullptr, int qsa_ratio = 4);
bool launch_attention_prefill_flash_kv8(
    const half* q, const uint8_t* k_cache, const uint8_t* v_cache, half* output, int seq_new, int past_len, int num_heads,
    int num_kv_heads, int head_dim, float scale, int window_size, cudaStream_t stream, int cache_slots,
    int bidir_begin = 0, int bidir_end = 0);
bool launch_attention_prefill_gemm_kv8(
    const half* q, const uint8_t* k_cache, const uint8_t* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads, int head_dim,
    int max_seq_len, float scale, int window_size, cudaStream_t stream, int cache_slots,
    int bidir_begin = 0, int bidir_end = 0,
    const uint32_t* qsa_mask = nullptr, int qsa_words = 0, int qsa_ratio = 4);

} // namespace kernels
} // namespace helios
