// kernels/attention/attention.cu
// ============================================================================
// ATTENTION KERNELS — prefill de referencia
// ============================================================================
//
// El naive (op ATTENTION) y el prefill sobre la caché, con la misma estructura
// de 16 warps que el decode. El decode vive en attention_decode.cu, la RoPE en
// rope.cu y la escritura de la caché KV en kv_cache.cu.
//

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "attention_common.cuh"

namespace helios {
namespace kernels {

// ============================================================================
// PREFILL ATTENTION — Naive (unchanged, runs once)
// ============================================================================

__global__ void attention_naive_kernel(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ output,
    int batch_size,
    int seq_q,
    int seq_kv,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal,
    int window_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_q * num_heads * head_dim;
    
    if (idx >= total) return;
    
    int d = idx % head_dim;
    int h = (idx / head_dim) % num_heads;
    int s = (idx / (head_dim * num_heads)) % seq_q;
    int b = idx / (head_dim * num_heads * seq_q);
    
    int kv_h = h / (num_heads / num_kv_heads);
    
    float sum_exp = 0.0f;
    float max_score = -1e10f;
    
    for (int k = 0; k < seq_kv; k++) {
        if ((causal && k > s) || (window_size > 0 && k + window_size <= s)) continue;
        float score = 0.0f;
        for (int dd = 0; dd < head_dim; dd++) {
            float q_val = __half2float(Q[b * seq_q * num_heads * head_dim + 
                                         s * num_heads * head_dim + h * head_dim + dd]);
            float k_val = __half2float(K[b * seq_kv * num_kv_heads * head_dim + 
                                         k * num_kv_heads * head_dim + kv_h * head_dim + dd]);
            score += q_val * k_val;
        }
        score *= scale;
        if (score > max_score) max_score = score;
    }
    
    for (int k = 0; k < seq_kv; k++) {
        if ((causal && k > s) || (window_size > 0 && k + window_size <= s)) continue;
        float score = 0.0f;
        for (int dd = 0; dd < head_dim; dd++) {
            float q_val = __half2float(Q[b * seq_q * num_heads * head_dim + 
                                         s * num_heads * head_dim + h * head_dim + dd]);
            float k_val = __half2float(K[b * seq_kv * num_kv_heads * head_dim + 
                                         k * num_kv_heads * head_dim + kv_h * head_dim + dd]);
            score += q_val * k_val;
        }
        score *= scale;
        sum_exp += expf(score - max_score);
    }
    
    float out_val = 0.0f;
    for (int k = 0; k < seq_kv; k++) {
        if ((causal && k > s) || (window_size > 0 && k + window_size <= s)) continue;
        float score = 0.0f;
        for (int dd = 0; dd < head_dim; dd++) {
            float q_val = __half2float(Q[b * seq_q * num_heads * head_dim + 
                                         s * num_heads * head_dim + h * head_dim + dd]);
            float k_val = __half2float(K[b * seq_kv * num_kv_heads * head_dim + 
                                         k * num_kv_heads * head_dim + kv_h * head_dim + dd]);
            score += q_val * k_val;
        }
        score *= scale;
        float attn_weight = expf(score - max_score) / sum_exp;
        float v_val = __half2float(V[b * seq_kv * num_kv_heads * head_dim + 
                                     k * num_kv_heads * head_dim + kv_h * head_dim + d]);
        out_val += attn_weight * v_val;
    }
    
    output[idx] = __float2half(out_val);
}

void launch_attention_fp16(
    const half* q, const half* k, const half* v, half* output,
    int batch_size, int seq_q, int seq_kv,
    int num_heads, int num_kv_heads, int head_dim,
    float scale, bool causal, int window_size, cudaStream_t stream
) {
    int total = batch_size * seq_q * num_heads * head_dim;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    attention_naive_kernel<<<num_blocks, block_size, 0, stream>>>(
        q, k, v, output, batch_size, seq_q, seq_kv,
        num_heads, num_kv_heads, head_dim, scale, causal, window_size
    );
}

// ============================================================================
// PREFILL ATTENTION SOBRE CACHE
// ============================================================================
// Q = S_new posiciones nuevas; K/V se leen del CACHE [0 .. P+q_idx], causal.
// Reemplaza al kernel naive (un thread por elemento, 3 pasadas, redundancia
// ~384×) y corrige el prefill multi-turno: las posiciones nuevas atienden a
// TODA la historia, no solo al turno actual.
//
// Un bloque (16 warps) por (query, head) — misma estructura probada del decode:
// Q en registros, cada warp procesa un tramo de posiciones con online softmax,
// merge en shared. Requiere kv_cache_update ANTES (el cache ya contiene las
// posiciones nuevas).

template<bool Coalesced = false, int ValuesPerThread = MAX_HD_PER_THREAD>
__device__ __forceinline__ void attention_prefill_cached_body(
    const half* __restrict__ Q,          // [S_new, heads, head_dim]
    const half* __restrict__ K_cache,    // [max_seq, kv_heads, head_dim]
    const half* __restrict__ V_cache,
    half* __restrict__ output,           // [S_new, heads, head_dim]
    int seq_new,
    int past_len,                        // posiciones ya en cache antes del turno
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    int cache_slots,
    float scale,
    int window_size,
    int key_limit = 0                    // > 0: ninguna query ve claves desde esta posición
) {
    const int q_idx = blockIdx.x;        // 0..seq_new-1
    const int h = blockIdx.y;            // 0..num_heads-1
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (q_idx >= seq_new || h >= num_heads) return;

    const int kv_h = (num_kv_heads == num_heads) ? h : (h / (num_heads / num_kv_heads));
    // Causal: hasta mi posición. Con key_limit, además, solo las claves anteriores a él: así
    // los tokens de relleno de un codificador (FLUX.2) ven el prompt y no a otros rellenos.
    const int causal_kv = past_len + q_idx + 1;
    const int total_kv = key_limit > 0 && causal_kv > key_limit ? key_limit : causal_kv;

    const int q_base = (q_idx * num_heads + h) * head_dim;
    float q_reg[ValuesPerThread];
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; i++) {
        int d = lane + i * WARP_SIZE;
        q_reg[i] = (d < head_dim) ? __half2float(Q[q_base + d]) : 0.0f;
    }

    const int kv_head_offset = kv_h * head_dim;
    const int first_pos = window_size > 0 ? max(0, total_kv - window_size) : 0;
    const int active_len = total_kv - first_pos;
    const int chunk = (active_len + ATTN_WARPS - 1) / ATTN_WARPS;
    const int pos_start = first_pos + warp_id * chunk;
    const int pos_end = min(pos_start + chunk, total_kv);

    float running_max = -1e10f;
    float running_sum = 0.0f;
    float acc[ValuesPerThread];
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; i++) acc[i] = 0.0f;

    int physical = Coalesced ? pos_start % cache_slots : 0;
    for (int pos = pos_start; pos < pos_end; pos++) {
        const int kv_base = (Coalesced ? physical : pos % cache_slots) * num_kv_heads * head_dim + kv_head_offset;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < ValuesPerThread; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim) dot += q_reg[i] * __half2float(K_cache[kv_base + d]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xFFFFFFFF, dot, offset);
        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * scale;

        float new_max = fmaxf(running_max, score);
        float exp_score = expf(score - new_max);
        float correction = expf(running_max - new_max);
        running_sum = running_sum * correction + exp_score;
        #pragma unroll
        for (int i = 0; i < ValuesPerThread; i++) {
            // Keep the reference's separate rescaling before adding weighted V.
            if constexpr (ValuesPerThread < MAX_HD_PER_THREAD)
                acc[i] = __fmul_rn(acc[i], correction);
            else acc[i] *= correction;
        }
        #pragma unroll
        for (int i = 0; i < ValuesPerThread; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim) acc[i] += exp_score * __half2float(V_cache[kv_base + d]);
        }
        running_max = new_max;
        if constexpr (Coalesced) {
            if (++physical == cache_slots) physical = 0;
        }
    }

    // Preserve the reference's 16 partitions and FP32 merge order. With the
    // transposed layout, neighbouring lanes access neighbouring shared words.
    extern __shared__ float s_pf[];
    float* s_max = s_pf;
    float* s_sum = s_max + ATTN_WARPS;
    float* s_acc = s_sum + ATTN_WARPS;

    if (lane == 0) { s_max[warp_id] = running_max; s_sum[warp_id] = running_sum; }
    const int acc_stride = ValuesPerThread * WARP_SIZE;
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; i++)
        s_acc[warp_id * acc_stride + (Coalesced ? i * WARP_SIZE + lane : lane * ValuesPerThread + i)] = acc[i];
    __syncthreads();

    if (warp_id == 0) {
        float global_max = s_max[0];
        for (int w = 1; w < ATTN_WARPS; w++) global_max = fmaxf(global_max, s_max[w]);

        float merged_acc[ValuesPerThread];
        #pragma unroll
        for (int i = 0; i < ValuesPerThread; i++) merged_acc[i] = 0.0f;
        float merged_sum = 0.0f;
        for (int w = 0; w < ATTN_WARPS; w++) {
            float correction = expf(s_max[w] - global_max);
            merged_sum += s_sum[w] * correction;
            #pragma unroll
            for (int i = 0; i < ValuesPerThread; i++)
                merged_acc[i] += s_acc[w * acc_stride + (Coalesced ? i * WARP_SIZE + lane : lane * ValuesPerThread + i)] * correction;
        }
        float inv_sum = (merged_sum > 0.0f) ? (1.0f / merged_sum) : 0.0f;
        const int out_base = (q_idx * num_heads + h) * head_dim;
        #pragma unroll
        for (int i = 0; i < ValuesPerThread; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim)
                output[out_base + d] = __float2half(merged_acc[i] * inv_sum);
        }
    }
}

// Separate entry points leave the reference's register allocation unconstrained.
__global__ void attention_prefill_cached_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ output,
    int seq_new, int past_len, int heads, int kv_heads, int head_dim,
    int max_seq_len, int cache_slots, float scale, int window_size, int key_limit) {
    attention_prefill_cached_body<false>(q, k, v, output, seq_new, past_len,
        heads, kv_heads, head_dim, max_seq_len, cache_slots, scale, window_size, key_limit);
}

// Two CTAs/SM on sm_89, without spilling the Q/accumulator registers.
__global__ __launch_bounds__(ATTN_BLOCK, 2) void attention_prefill_coalesced_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ output,
    int seq_new, int past_len, int heads, int kv_heads, int head_dim,
    int max_seq_len, int cache_slots, float scale, int window_size) {
    attention_prefill_cached_body<true>(q, k, v, output, seq_new, past_len,
        heads, kv_heads, head_dim, max_seq_len, cache_slots, scale, window_size);
}

// The validated HD256 paths only need eight values per lane. Keep head_dim
// dynamic: fully constant-folding it changes compiler contraction/rounding.
// This halves shared accumulators without changing the 16 softmax partitions.
__global__ __launch_bounds__(ATTN_BLOCK, 2) void attention_prefill_compact256_kernel(
    const half* __restrict__ q, const half* __restrict__ k,
    const half* __restrict__ v, half* __restrict__ output,
    int seq_new, int past_len, int heads, int kv_heads, int head_dim,
    int max_seq_len, int cache_slots, float scale, int window_size) {
    attention_prefill_cached_body<true, 8>(q, k, v, output, seq_new, past_len,
        heads, kv_heads, head_dim, max_seq_len, cache_slots, scale, window_size);
}

void launch_attention_prefill_cached_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream
, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    dim3 grid(seq_new, num_heads);
    size_t smem = (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
    attention_prefill_cached_kernel<<<grid, ATTN_BLOCK, smem, stream>>>(
        q, k_cache, v_cache, output,
        seq_new, past_len, num_heads, num_kv_heads, head_dim,
        max_seq_len, cache_slots, scale, window_size, 0
    );
}

void launch_attention_prefill_limited_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int key_limit,
    cudaStream_t stream, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    dim3 grid(seq_new, num_heads);
    size_t smem = (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
    attention_prefill_cached_kernel<<<grid, ATTN_BLOCK, smem, stream>>>(
        q, k_cache, v_cache, output,
        seq_new, past_len, num_heads, num_kv_heads, head_dim,
        max_seq_len, cache_slots, scale, 0, key_limit
    );
}

void launch_attention_prefill_cached_coalesced_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    dim3 grid(seq_new, num_heads);
    const bool compact256 = head_dim == 256 &&
        ((num_heads == 16 && num_kv_heads == 8 && window_size == 1024) ||
         (num_heads == 8 && num_kv_heads == 2 && window_size == 512));
    if (compact256) {
        const size_t compact_smem = (2 * ATTN_WARPS + ATTN_WARPS * 256) * sizeof(float);
        attention_prefill_compact256_kernel<<<grid, ATTN_BLOCK, compact_smem, stream>>>(
            q, k_cache, v_cache, output, seq_new, past_len, num_heads, num_kv_heads,
            head_dim, max_seq_len, cache_slots, scale, window_size);
        return;
    }

    size_t smem = (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
    attention_prefill_coalesced_kernel<<<grid, ATTN_BLOCK, smem, stream>>>(
        q, k_cache, v_cache, output,
        seq_new, past_len, num_heads, num_kv_heads, head_dim,
        max_seq_len, cache_slots, scale, window_size);
}

} // namespace kernels
} // namespace helios
