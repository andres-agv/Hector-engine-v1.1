// kernels/attention.cu
// ============================================================================
// ATTENTION KERNELS — v2: Multi-warp cached attention + naive prefill
// ============================================================================
//
// CACHED ATTENTION v2 (decode, M=1):
//   16 warps per head — each warp processes seq_len/16 positions
//   - Q in registers (same as v1)
//   - Each warp does online softmax on its chunk
//   - Shared memory merge of 16 partial results
//   - Supports GQA, head_dim up to 512
//
//   Why 4 warps: seq_len grows during generation. With 128 tokens:
//     v1: 1 warp loops 128 times — serial bottleneck
//     v2: 4 warps loop 32 times each — 4x parallelism
//

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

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
// CACHED ATTENTION v2 — Multi-warp with online softmax merge
// ============================================================================
//
// 4 warps per head, 1 block = 4 warps = 128 threads per head
//
// Each warp:
//   - Loads Q to registers
//   - Processes positions [warp_id * chunk, (warp_id+1) * chunk)
//   - Computes partial online softmax (running_max, running_sum, acc[])
//
// Merge phase (shared memory):
//   - Each warp writes its (max, sum, acc[]) to shared mem
//   - Warp 0 reads all 4 partial results and merges online softmax
//   - Writes final output
//

constexpr int WARP_SIZE = 32;
// 16 warps/head (era 4): el decode lanza UN bloque por head — con 32 heads
// eran solo 4k threads para toda la GPU (hambre de paralelismo, 62% del
// tiempo a contexto profundo). Con 16 warps: 16k threads y cada warp recorre
// seq/16 posiciones. smem del merge: 16×(2+256)×4B ≈ 16.5 KB ✓
constexpr int ATTN_WARPS = 16;  // Warps per head
constexpr int ATTN_BLOCK = ATTN_WARPS * WARP_SIZE;  // 512 threads per block
constexpr int MAX_HD_PER_THREAD = 16;  // head_dim up to 512 (Gemma 4 global)
constexpr int MAX_HD2_PER_THREAD = 8;  // idem in half2 units
constexpr int SPLIT_WARPS = 1;
constexpr int SPLIT_BLOCKS = ATTN_WARPS / SPLIT_WARPS;

// Shared memory layout for merge:
//   float partial_max[ATTN_WARPS]
//   float partial_sum[ATTN_WARPS]
//   float partial_acc[ATTN_WARPS][head_dim] — stored striped by lane

__global__ void attention_cached_v2_kernel(
    const half* __restrict__ Q,          // [batch, 1, heads, head_dim]
    const half* __restrict__ K_cache,    // [batch, max_seq, kv_heads, head_dim]
    const half* __restrict__ V_cache,    // [batch, max_seq, kv_heads, head_dim]
    half* __restrict__ output,           // [batch, 1, heads, head_dim]
    int batch_size,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    float scale,
    int window_size,
    int cache_slots
) {
    // Block = 4 warps for 1 head
    const int head_id = blockIdx.x;  // Which (batch, head) pair
    const int warp_id = threadIdx.x / WARP_SIZE;  // 0..3
    const int lane = threadIdx.x % WARP_SIZE;     // 0..31
    
    const int b = head_id / num_heads;
    const int h = head_id % num_heads;
    
    if (b >= batch_size) return;
    
    // GQA mapping
    const int kv_h = (num_kv_heads == num_heads) ? h : (h / (num_heads / num_kv_heads));
    
    // Load Q to registers
    const int q_base = b * num_heads * head_dim + h * head_dim;
    float q_reg[MAX_HD_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
        int d = lane + i * WARP_SIZE;
        q_reg[i] = (d < head_dim) ? __half2float(Q[q_base + d]) : 0.0f;
    }
    
    // KV cache addressing
    const int kv_batch_base = b * cache_slots * num_kv_heads * head_dim;
    const int kv_head_offset = kv_h * head_dim;
    
    // Each warp processes a chunk of seq_len
    const int first_pos = window_size > 0 ? max(0, seq_len - window_size) : 0;
    const int active_len = seq_len - first_pos;
    const int chunk = (active_len + ATTN_WARPS - 1) / ATTN_WARPS;
    const int pos_start = first_pos + warp_id * chunk;
    const int pos_end = min(pos_start + chunk, seq_len);
    
    // Online softmax accumulators (per warp)
    float running_max = -1e10f;
    float running_sum = 0.0f;
    float acc[MAX_HD_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < MAX_HD_PER_THREAD; i++) acc[i] = 0.0f;
    
    // Process assigned chunk
    for (int pos = pos_start; pos < pos_end; pos++) {
        const int kv_base = kv_batch_base + (pos % cache_slots) * num_kv_heads * head_dim
                          + kv_head_offset;
        
        // Q·K dot product
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim) {
                dot += q_reg[i] * __half2float(K_cache[kv_base + d]);
            }
        }
        
        // Warp reduce
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, offset);
        }
        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * scale;
        
        // Online softmax update
        float new_max = fmaxf(running_max, score);
        float exp_score = expf(score - new_max);
        float correction = expf(running_max - new_max);
        
        running_sum = running_sum * correction + exp_score;
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
            acc[i] = acc[i] * correction;
        }
        running_max = new_max;
        
        // Accumulate V
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim) {
                acc[i] += exp_score * __half2float(V_cache[kv_base + d]);
            }
        }
    }
    
    // ====================================================================
    // MERGE PHASE: Combine 4 warps' partial online softmax results
    // ====================================================================
    // Shared memory layout:
    //   [0..3]: partial_max (4 floats)
    //   [4..7]: partial_sum (4 floats)
    //   [8..8+4*MAX_HD_PER_THREAD*32-1]: partial_acc[warp][lane*MAX_HD + i]
    
    extern __shared__ float s_merge[];
    float* s_max = s_merge;                          // [4]
    float* s_sum = s_merge + ATTN_WARPS;             // [4]
    float* s_acc = s_merge + 2 * ATTN_WARPS;         // [4][MAX_HD_PER_THREAD * 32]
    
    // Each warp writes its partial results
    if (lane == 0) {
        s_max[warp_id] = running_max;
        s_sum[warp_id] = running_sum;
    }
    
    // Write acc values — each thread writes its elements
    const int acc_stride = MAX_HD_PER_THREAD * WARP_SIZE;
    #pragma unroll
    for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
        s_acc[warp_id * acc_stride + lane * MAX_HD_PER_THREAD + i] = acc[i];
    }
    __syncthreads();
    
    // Warp 0 does the merge and writes output
    if (warp_id == 0) {
        // Step 1: Find global max across all warps
        float global_max = s_max[0];
        for (int w = 1; w < ATTN_WARPS; w++) {
            global_max = fmaxf(global_max, s_max[w]);
        }
        
        // Step 2: Rescale and merge all partial results
        float merged_acc[MAX_HD_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) merged_acc[i] = 0.0f;
        float merged_sum = 0.0f;
        
        for (int w = 0; w < ATTN_WARPS; w++) {
            float correction = expf(s_max[w] - global_max);
            float w_sum = s_sum[w] * correction;
            merged_sum += w_sum;
            
            #pragma unroll
            for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
                merged_acc[i] += s_acc[w * acc_stride + lane * MAX_HD_PER_THREAD + i] * correction;
            }
        }
        
        // Step 3: Normalize and write
        float inv_sum = (merged_sum > 0.0f) ? (1.0f / merged_sum) : 0.0f;
        const int out_base = b * num_heads * head_dim + h * head_dim;
        
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
            int d = lane + i * WARP_SIZE;
            if (d < head_dim) {
                output[out_base + d] = __float2half(merged_acc[i] * inv_sum);
            }
        }
    }
}

void launch_attention_cached_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream
, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    int num_blocks = batch_size * num_heads;
    
    // Shared memory for merge: max[4] + sum[4] + acc[4][MAX_HD*32]
    size_t smem = (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
    
    attention_cached_v2_kernel<<<num_blocks, ATTN_BLOCK, smem, stream>>>(
        q, k_cache, v_cache, output,
        batch_size, seq_len, num_heads, num_kv_heads, head_dim,
        max_seq_len, scale, window_size, cache_slots
    );
}

// Device-pointer version: reads seq_len (total_seq) from device memory
template<bool Split = false>
__global__ void attention_cached_v2_kernel_dp(
    const half* __restrict__ Q,
    const half* __restrict__ K_cache,
    const half* __restrict__ V_cache,
    half* __restrict__ output,
    int batch_size,
    const int32_t* __restrict__ d_seq_len,  // total_seq from device
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq_len,
    float scale,
    int window_size,
    int cache_slots,
    float* __restrict__ partials
) {
    int seq_len = *d_seq_len;
    
    const int head_id = Split ? blockIdx.x / SPLIT_BLOCKS : blockIdx.x;
    const int warp_id = Split ? (blockIdx.x % SPLIT_BLOCKS) * SPLIT_WARPS + threadIdx.x / WARP_SIZE
                              : threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    
    const int b = head_id / num_heads;
    const int h = head_id % num_heads;
    
    if (b >= batch_size) return;
    
    const int kv_h = (num_kv_heads == num_heads) ? h : (h / (num_heads / num_kv_heads));
    
    // Vectorización half2: cada lane lleva PARES de dimensiones. El warp
    // cubre 64 halfs por iteración (128 B contiguos = línea de caché entera)
    // en vez de 32 halfs (64 B). Mitad de instrucciones de carga y
    // transacciones de memoria — el decode profundo es memory-bound puro.
    const int hd2 = head_dim >> 1;                 // dimensiones en unidades half2
    const int q_base2 = (b * num_heads * head_dim + h * head_dim) >> 1;
    const half2* Q2 = reinterpret_cast<const half2*>(Q);

    float2 q_reg[MAX_HD2_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
        int d2 = lane + i * WARP_SIZE;
        q_reg[i] = (d2 < hd2) ? __half22float2(Q2[q_base2 + d2])
                              : make_float2(0.0f, 0.0f);
    }

    const int kv_batch_base = b * cache_slots * num_kv_heads * head_dim;
    const int kv_head_offset = kv_h * head_dim;
    const half2* K2 = reinterpret_cast<const half2*>(K_cache);
    const half2* V2 = reinterpret_cast<const half2*>(V_cache);

    const int first_pos = window_size > 0 ? max(0, seq_len - window_size) : 0;
    const int active_len = seq_len - first_pos;
    const int chunk = (active_len + ATTN_WARPS - 1) / ATTN_WARPS;
    const int pos_start = first_pos + warp_id * chunk;
    const int pos_end = min(pos_start + chunk, seq_len);

    float running_max = -1e10f;
    float running_sum = 0.0f;
    float2 acc[MAX_HD2_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < MAX_HD2_PER_THREAD; i++) acc[i] = make_float2(0.0f, 0.0f);

    int physical_slot = Split ? pos_start % cache_slots : 0;
    for (int pos = pos_start; pos < pos_end; pos++) {
        const int kv_base2 =
            (kv_batch_base + (Split ? physical_slot : pos % cache_slots) * num_kv_heads * head_dim + kv_head_offset) >> 1;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
            int d2 = lane + i * WARP_SIZE;
            if (d2 < hd2) {
                float2 k = __half22float2(K2[kv_base2 + d2]);
                dot = fmaf(q_reg[i].x, k.x, dot);
                dot = fmaf(q_reg[i].y, k.y, dot);
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, offset);
        }
        float score = __shfl_sync(0xFFFFFFFF, dot, 0) * scale;

        float new_max = fmaxf(running_max, score);
        float exp_score = expf(score - new_max);
        float correction = expf(running_max - new_max);

        running_sum = running_sum * correction + exp_score;
        #pragma unroll
        for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
            int d2 = lane + i * WARP_SIZE;
            acc[i].x *= correction;
            acc[i].y *= correction;
            if (d2 < hd2) {
                float2 v = __half22float2(V2[kv_base2 + d2]);
                acc[i].x = fmaf(exp_score, v.x, acc[i].x);
                acc[i].y = fmaf(exp_score, v.y, acc[i].y);
            }
        }
        running_max = new_max;
        if constexpr (Split) {
            if (++physical_slot == cache_slots) physical_slot = 0;
        }
    }

    // Keep exactly the same partitions and arithmetic as the reference.
    // Each warp can run on a different SM instead of sharing one large CTA.
    if constexpr (Split) {
        constexpr int stride = MAX_HD_PER_THREAD * WARP_SIZE;
        float* base = partials + head_id * (2 * ATTN_WARPS + ATTN_WARPS * stride);
        if (lane == 0) {
            base[warp_id] = running_max;
            base[ATTN_WARPS + warp_id] = running_sum;
        }
        float* dst = base + 2 * ATTN_WARPS + warp_id * stride;
        #pragma unroll
        for (int i = 0; i < MAX_HD2_PER_THREAD; ++i) {
            dst[lane * MAX_HD_PER_THREAD + i * 2] = acc[i].x;
            dst[lane * MAX_HD_PER_THREAD + i * 2 + 1] = acc[i].y;
        }
        return;
    }

    extern __shared__ float s_mem[];
    float* s_max = s_mem;
    float* s_sum = s_max + ATTN_WARPS;
    float* s_acc = s_sum + ATTN_WARPS;

    if (lane == 0) {
        s_max[warp_id] = running_max;
        s_sum[warp_id] = running_sum;
    }

    // Layout del merge sin cambios: 2 floats por cada par → mismo tamaño
    const int acc_stride = MAX_HD_PER_THREAD * WARP_SIZE;
    #pragma unroll
    for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
        s_acc[warp_id * acc_stride + lane * MAX_HD_PER_THREAD + i * 2]     = acc[i].x;
        s_acc[warp_id * acc_stride + lane * MAX_HD_PER_THREAD + i * 2 + 1] = acc[i].y;
    }
    __syncthreads();
    
    if (warp_id == 0) {
        float global_max = s_max[0];
        for (int w = 1; w < ATTN_WARPS; w++) {
            global_max = fmaxf(global_max, s_max[w]);
        }

        float merged_acc[MAX_HD_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) merged_acc[i] = 0.0f;
        float merged_sum = 0.0f;

        for (int w = 0; w < ATTN_WARPS; w++) {
            float correction = expf(s_max[w] - global_max);
            float w_sum = s_sum[w] * correction;
            merged_sum += w_sum;

            #pragma unroll
            for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
                merged_acc[i] += s_acc[w * acc_stride + lane * MAX_HD_PER_THREAD + i] * correction;
            }
        }

        float inv_sum = (merged_sum > 0.0f) ? (1.0f / merged_sum) : 0.0f;
        // Salida vectorizada: cada lane escribe sus pares (mismo orden que
        // se guardaron: merged_acc[2i], merged_acc[2i+1] = dimensión d2*2, +1)
        const int out_base2 = (b * num_heads * head_dim + h * head_dim) >> 1;
        half2* out2 = reinterpret_cast<half2*>(output);

        #pragma unroll
        for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
            int d2 = lane + i * WARP_SIZE;
            if (d2 < hd2) {
                out2[out_base2 + d2] = __floats2half2_rn(
                    merged_acc[i * 2] * inv_sum,
                    merged_acc[i * 2 + 1] * inv_sum);
            }
        }
    }
}

void launch_attention_cached_fp16_dp(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int batch_size, const int32_t* d_seq_len, int num_heads, int num_kv_heads,
    int head_dim, int max_seq_len, float scale, int window_size,
    cudaStream_t stream
, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    int num_blocks = batch_size * num_heads;
    size_t smem = (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
    
    attention_cached_v2_kernel_dp<false><<<num_blocks, ATTN_BLOCK, smem, stream>>>(
        q, k_cache, v_cache, output,
        batch_size, d_seq_len, num_heads, num_kv_heads, head_dim,
        max_seq_len, scale, window_size, cache_slots, nullptr
    );
}


// Same FP32 merge order as the reference, after the independent warp CTAs.
__global__ void attention_cached_split_merge(
    const float* partials, half* output, int num_heads, int head_dim) {
    const int head_id = blockIdx.x;
    const int b = head_id / num_heads;
    const int h = head_id % num_heads;
    const int lane = threadIdx.x;
    const int hd2 = head_dim >> 1;
    constexpr int acc_stride = MAX_HD_PER_THREAD * WARP_SIZE;
    const float* s_max = partials + head_id * (2 * ATTN_WARPS + ATTN_WARPS * acc_stride);
    const float* s_sum = s_max + ATTN_WARPS;
    const float* s_acc = s_sum + ATTN_WARPS;
    {
        float global_max = s_max[0];
        for (int w = 1; w < ATTN_WARPS; w++) {
            global_max = fmaxf(global_max, s_max[w]);
        }

        float merged_acc[MAX_HD_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < MAX_HD_PER_THREAD; i++) merged_acc[i] = 0.0f;
        float merged_sum = 0.0f;

        for (int w = 0; w < ATTN_WARPS; w++) {
            float correction = expf(s_max[w] - global_max);
            float w_sum = s_sum[w] * correction;
            merged_sum += w_sum;

            #pragma unroll
            for (int i = 0; i < MAX_HD_PER_THREAD; i++) {
                merged_acc[i] += s_acc[w * acc_stride + lane * MAX_HD_PER_THREAD + i] * correction;
            }
        }

        float inv_sum = (merged_sum > 0.0f) ? (1.0f / merged_sum) : 0.0f;
        // Salida vectorizada: cada lane escribe sus pares (mismo orden que
        // se guardaron: merged_acc[2i], merged_acc[2i+1] = dimensión d2*2, +1)
        const int out_base2 = (b * num_heads * head_dim + h * head_dim) >> 1;
        half2* out2 = reinterpret_cast<half2*>(output);

        #pragma unroll
        for (int i = 0; i < MAX_HD2_PER_THREAD; i++) {
            int d2 = lane + i * WARP_SIZE;
            if (d2 < hd2) {
                out2[out_base2 + d2] = __floats2half2_rn(
                    merged_acc[i * 2] * inv_sum,
                    merged_acc[i * 2 + 1] * inv_sum);
            }
        }
    }
}

size_t attention_cached_split_workspace_bytes(int batch_size, int num_heads) {
    return size_t(batch_size) * num_heads *
        (2 * ATTN_WARPS + ATTN_WARPS * MAX_HD_PER_THREAD * WARP_SIZE) * sizeof(float);
}

void launch_attention_cached_fp16_split_dp(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    float* partials, int batch_size, const int32_t* d_seq_len,
    int num_heads, int num_kv_heads, int head_dim, int max_seq_len,
    float scale, int window_size, cudaStream_t stream, int cache_slots) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    const int heads = batch_size * num_heads;
    attention_cached_v2_kernel_dp<true><<<heads * SPLIT_BLOCKS, SPLIT_WARPS * WARP_SIZE, 0, stream>>>(
        q, k_cache, v_cache, output, batch_size, d_seq_len, num_heads,
        num_kv_heads, head_dim, max_seq_len, scale, window_size, cache_slots, partials);
    attention_cached_split_merge<<<heads, WARP_SIZE, 0, stream>>>(
        partials, output, num_heads, head_dim);
}

// ============================================================================
// ROPE — Rotary Position Embedding (unchanged)
// ============================================================================

__global__ void rope_kernel(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    int position_offset,
    float theta_base,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rotary = rotary_dim / 2;
    int total = batch_size * seq_len * num_heads * half_rotary;
    
    if (idx >= total) return;
    
    int pair = idx % half_rotary;
    int h = (idx / half_rotary) % num_heads;
    int s = (idx / (half_rotary * num_heads)) % seq_len;
    int b = idx / (half_rotary * num_heads * seq_len);
    
    float pos = (float)(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(rotary_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);
    
    int base_idx = b * seq_len * num_heads * head_dim + 
                   s * num_heads * head_dim + 
                   h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + half_rotary;
    
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    
    float y0 = x0 * cos_val - x1 * sin_val;
    float y1 = x0 * sin_val + x1 * cos_val;
    
    qk[i0] = __float2half(y0);
    qk[i1] = __float2half(y1);
}

// Device-pointer version: reads position_offset from device memory
// Used by CUDA Graphs (capture-once, replay-many)
__global__ void rope_kernel_dp(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    const int32_t* __restrict__ d_position_offset,
    float theta_base,
    float scaling_factor
) {
    int position_offset = *d_position_offset;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rotary = rotary_dim / 2;
    int total = batch_size * seq_len * num_heads * half_rotary;
    
    if (idx >= total) return;
    
    int pair = idx % half_rotary;
    int h = (idx / half_rotary) % num_heads;
    int s = (idx / (half_rotary * num_heads)) % seq_len;
    int b = idx / (half_rotary * num_heads * seq_len);
    
    float pos = (float)(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(rotary_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);
    
    int base_idx = b * seq_len * num_heads * head_dim + 
                   s * num_heads * head_dim + 
                   h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + half_rotary;
    
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    
    float y0 = x0 * cos_val - x1 * sin_val;
    float y1 = x0 * sin_val + x1 * cos_val;
    
    qk[i0] = __float2half(y0);
    qk[i1] = __float2half(y1);
}

// Gemma 4 proportional RoPE keeps a head_dim-sized frequency vector. Only the
// first `proportion * head_dim / 2` angles are non-zero, but rotation pairs are
// still formed across the two halves of the full head.
template <bool DEVICE_POSITION>
__global__ void rope_proportional_kernel(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rope_angles,
    int position_offset,
    const int32_t* __restrict__ d_position_offset,
    float theta_base,
    float scaling_factor
) {
    if constexpr (DEVICE_POSITION) position_offset = *d_position_offset;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len * num_heads * rope_angles;
    if (idx >= total) return;

    int pair = idx % rope_angles;
    int h = (idx / rope_angles) % num_heads;
    int s = (idx / (rope_angles * num_heads)) % seq_len;
    int b = idx / (rope_angles * num_heads * seq_len);

    float pos = float(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(head_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    int base_idx = b * seq_len * num_heads * head_dim +
                   s * num_heads * head_dim + h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + head_dim / 2;
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    qk[i0] = __float2half(x0 * cos_val - x1 * sin_val);
    qk[i1] = __float2half(x0 * sin_val + x1 * cos_val);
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

// ============================================================================
// QK-NORM + ROPE FUSED (Qwen3)
// ============================================================================
// Fusiona 4 kernels por capa (rmsnorm(q), rmsnorm(k), rope(q), rope(k)) en 1.
// Grid: batch*seq*(H+KVH) bloques; cada bloque procesa un head completo:
// RMSNorm por-head sobre HD elementos → shared → RoPE → writeback.

// Con WRITE_CACHE la K normalizada+rotada se escribe DIRECTAMENTE en el cache
// y la V se copia de paso, ahorrando el lanzamiento de kv_cache_update. Los
// bloques pasan de H+KVH a H+2*KVH: los ultimos KVH solo copian V.
template<bool DEVICE_POS, bool WRITE_CACHE>
__global__ void qk_norm_rope_kernel(
    half* __restrict__ q,               // [B, S, H*HD]
    half* __restrict__ k,               // [B, S, KVH*HD]
    const half* __restrict__ q_norm_w,  // [HD]
    const half* __restrict__ k_norm_w,  // [HD]
    int batch_size,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int position_offset,
    const int32_t* __restrict__ d_position_offset,
    float eps,
    float theta_base,
    float scaling_factor,
    const half* __restrict__ v_in,      // solo si WRITE_CACHE
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int max_seq_len,
    // Qwen3.5 con imágenes: posición de cada fila en tres ejes (tiempo, fila, columna),
    // [seq_len, 3]. Cada frecuencia usa un eje por turnos. Sin esto, la posición es el
    // puesto en la caché, que deja de valer en cuanto hay una imagen en el contexto.
    const int32_t* __restrict__ positions3,
    // Frecuencias de este índice en adelante van al eje del tiempo (Qwen3-VL: 3 · la sección de
    // alto, 60 de 64); por debajo, el eje i % 3. Qwen3.5 lo reparte todo por turnos.
    int axes3_limit
) {
    const int total_heads = num_heads + (WRITE_CACHE ? 2 * num_kv_heads : num_kv_heads);
    const int blk = blockIdx.x;
    const int head = blk % total_heads;
    const int s = (blk / total_heads) % seq_len;
    const int b = blk / (total_heads * seq_len);
    if (b >= batch_size) return;

    const int offset_now = DEVICE_POS ? *d_position_offset : position_offset;

    // Bloques de cola: copiar V al cache y salir. No lleva norma ni rope.
    if (WRITE_CACHE && head >= num_heads + num_kv_heads) {
        const int kvh = head - num_heads - num_kv_heads;
        const int pos = offset_now + s;
        if (pos >= max_seq_len) return;
        const half* src = v_in + ((size_t)(b * seq_len + s) * num_kv_heads + kvh) * head_dim;
        half* dst = v_cache + ((size_t)(b * max_seq_len + pos) * num_kv_heads + kvh) * head_dim;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
        return;
    }

    // OJO: origen y destino son distintos cuando la K va al cache. El paso 1
    // lee de src; el paso 3 escribe en dst.
    const bool is_q = head < num_heads;
    const half* src = is_q
        ? q + ((size_t)(b * seq_len + s) * num_heads + head) * head_dim
        : k + ((size_t)(b * seq_len + s) * num_kv_heads + (head - num_heads)) * head_dim;
    half* base;
    if (is_q || !WRITE_CACHE) {
        base = const_cast<half*>(src);
    } else {
        const int pos = offset_now + s;
        if (pos >= max_seq_len) return;
        base = k_cache + ((size_t)(b * max_seq_len + pos) * num_kv_heads + (head - num_heads)) * head_dim;
    }
    const half* w = is_q ? q_norm_w : k_norm_w;

    extern __shared__ float s_v[];  // [head_dim] valores normalizados
    __shared__ float s_red[32];

    // Paso 1: suma de cuadrados (valores crudos quedan en shared)
    float ssq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __half2float(src[i]);
        s_v[i] = v;
        ssq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_down_sync(0xFFFFFFFF, ssq, o);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ssq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int wi = 0; wi < (int)(blockDim.x >> 5); wi++) t += s_red[wi];
        s_red[0] = t;
    }
    __syncthreads();
    const float rms_inv = rsqrtf(s_red[0] / float(head_dim) + eps);

    // Paso 2: normalizar con peso
    __syncthreads();  // s_v estable antes de reescribir
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        s_v[i] = s_v[i] * rms_inv * __half2float(w[i]);
    }
    __syncthreads();

    // Paso 3: RoPE + writeback
    const int offset = offset_now;
    const int half_rot = rotary_dim / 2;
    const float pos = (float)(s + offset) / scaling_factor;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i < half_rot) {
            float freq = 1.0f / powf(theta_base, float(2 * i) / float(rotary_dim));
            const float at = positions3 ? float(positions3[s * 3 + (i < axes3_limit ? i % 3 : 0)]) / scaling_factor : pos;
            float angle = at * freq;
            float c = cosf(angle);
            float sn = sinf(angle);
            float x0 = s_v[i];
            float x1 = s_v[i + half_rot];
            base[i] = __float2half(x0 * c - x1 * sn);
            base[i + half_rot] = __float2half(x0 * sn + x1 * c);
        } else if (i >= rotary_dim) {
            base[i] = __float2half(s_v[i]);
        }
        // i ∈ [half_rot, rotary_dim): lo escribe su pareja (i - half_rot)
    }
}

void launch_qk_norm_rope_fp16(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    qk_norm_rope_kernel<false, false><<<num_blocks, block_size, smem, stream>>>(
        q, k, q_norm_w, k_norm_w, batch_size, seq_len,
        num_heads, num_kv_heads, head_dim, rotary_dim,
        position_offset, nullptr, eps, theta, scaling_factor,
        nullptr, nullptr, nullptr, 0, positions3, axes3_limit);
}

void launch_qk_norm_rope_fp16_dp(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, const int32_t* d_position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    qk_norm_rope_kernel<true, false><<<num_blocks, block_size, smem, stream>>>(
        q, k, q_norm_w, k_norm_w, batch_size, seq_len,
        num_heads, num_kv_heads, head_dim, rotary_dim,
        0, d_position_offset, eps, theta, scaling_factor,
        nullptr, nullptr, nullptr, 0, positions3, axes3_limit);
}

// Variante fusionada: ademas de normar y rotar, escribe K y V en el cache.
// Ahorra un lanzamiento de kv_cache_update por capa (medido en 151 us/token
// sobre Qwen3-4B, un 1,5% del decode).
void launch_qk_norm_rope_kv_fp16(
    half* q, half* k, const half* v, const half* q_norm_w, const half* k_norm_w,
    half* k_cache, half* v_cache,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset,
    const int32_t* d_position_offset, int max_seq_len, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + 2 * num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    if (d_position_offset) {
        qk_norm_rope_kernel<true, true><<<num_blocks, block_size, smem, stream>>>(
            q, k, q_norm_w, k_norm_w, batch_size, seq_len,
            num_heads, num_kv_heads, head_dim, rotary_dim,
            0, d_position_offset, eps, theta, scaling_factor,
            v, k_cache, v_cache, max_seq_len, positions3, axes3_limit);
    } else {
        qk_norm_rope_kernel<false, true><<<num_blocks, block_size, smem, stream>>>(
            q, k, q_norm_w, k_norm_w, batch_size, seq_len,
            num_heads, num_kv_heads, head_dim, rotary_dim,
            position_offset, nullptr, eps, theta, scaling_factor,
            v, k_cache, v_cache, max_seq_len, positions3, axes3_limit);
    }
}


void launch_rope_inplace_fp16(
    half* qk,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int rotary_dim, int position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int half_rotary = rotary_dim / 2;
    int block_size = 256;
    
    int total = batch_size * seq_len * num_heads * half_rotary;
    int num_blocks = (total + block_size - 1) / block_size;
    
    rope_kernel<<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rotary_dim,
        position_offset, theta, scaling_factor
    );
}

// Device-pointer version for CUDA Graphs
void launch_rope_inplace_fp16_dp(
    half* qk,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int rotary_dim, const int32_t* d_position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int half_rotary = rotary_dim / 2;
    int block_size = 256;
    
    int total = batch_size * seq_len * num_heads * half_rotary;
    int num_blocks = (total + block_size - 1) / block_size;
    
    rope_kernel_dp<<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rotary_dim,
        d_position_offset, theta, scaling_factor
    );
}

void launch_rope_proportional_inplace_fp16(
    half* qk,
    int batch_size, int seq_len, int num_heads, int head_dim,
    float rotary_proportion, int position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (head_dim <= 0 || (head_dim & 1) != 0) return;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int rope_angles = int(rotary_proportion * float(head_dim) / 2.0f);
    rope_angles = max(0, min(rope_angles, head_dim / 2));
    if (rope_angles == 0) return;
    int total = batch_size * seq_len * num_heads * rope_angles;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    rope_proportional_kernel<false><<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rope_angles,
        position_offset, nullptr, theta, scaling_factor
    );
}

void launch_rope_proportional_inplace_fp16_dp(
    half* qk,
    int batch_size, int seq_len, int num_heads, int head_dim,
    float rotary_proportion, const int32_t* d_position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (head_dim <= 0 || (head_dim & 1) != 0 || d_position_offset == nullptr) return;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int rope_angles = int(rotary_proportion * float(head_dim) / 2.0f);
    rope_angles = max(0, min(rope_angles, head_dim / 2));
    if (rope_angles == 0) return;
    int total = batch_size * seq_len * num_heads * rope_angles;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    rope_proportional_kernel<true><<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rope_angles,
        0, d_position_offset, theta, scaling_factor
    );
}

} // namespace kernels
} // namespace helios

// ============================================================================
// KV CACHE OPERATIONS (unchanged)
// ============================================================================

namespace helios {
namespace kernels {

__global__ void kv_cache_update_kernel(
    const half* __restrict__ new_kv,
    half* __restrict__ cache,
    int batch_size,
    int seq_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    int position
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len * kv_heads * head_dim;
    
    if (idx >= total) return;
    
    half val = new_kv[idx];
    
    int d = idx % head_dim;
    int h = (idx / head_dim) % kv_heads;
    int s = (idx / (head_dim * kv_heads)) % seq_len;
    int b = idx / (head_dim * kv_heads * seq_len);
    
    // El anillo da la vuelta en vez de tirar la escritura: en una capa deslizante
    // la posición 1500 con 1536 ranuras vive en la 1500, y la 1600 en la 64.
    int cache_pos = (position + s) % max_seq_len;
    
    int dst_idx = b * max_seq_len * kv_heads * head_dim +
                  cache_pos * kv_heads * head_dim +
                  h * head_dim + d;
    
    cache[dst_idx] = val;
}

void launch_kv_cache_update(
    const half* new_k, const half* new_v,
    half* k_cache, half* v_cache,
    int batch_size, int seq_len, int kv_heads, int head_dim,
    int max_seq_len, int position, cudaStream_t stream
) {
    int total = batch_size * seq_len * kv_heads * head_dim;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    
    kv_cache_update_kernel<<<num_blocks, block_size, 0, stream>>>(
        new_k, k_cache, batch_size, seq_len, kv_heads, head_dim, max_seq_len, position
    );
    
    kv_cache_update_kernel<<<num_blocks, block_size, 0, stream>>>(
        new_v, v_cache, batch_size, seq_len, kv_heads, head_dim, max_seq_len, position
    );
}

// Device-pointer version: reads position from device memory
__global__ void kv_cache_update_kernel_dp(
    const half* __restrict__ new_kv,
    half* __restrict__ cache,
    int batch_size,
    int seq_len,
    int kv_heads,
    int head_dim,
    int max_seq_len,
    const int32_t* __restrict__ d_position
) {
    int position = *d_position;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len * kv_heads * head_dim;
    
    if (idx >= total) return;
    
    half val = new_kv[idx];
    
    int d = idx % head_dim;
    int h = (idx / head_dim) % kv_heads;
    int s = (idx / (head_dim * kv_heads)) % seq_len;
    int b = idx / (head_dim * kv_heads * seq_len);
    
    // El anillo da la vuelta en vez de tirar la escritura: en una capa deslizante
    // la posición 1500 con 1536 ranuras vive en la 1500, y la 1600 en la 64.
    int cache_pos = (position + s) % max_seq_len;
    
    int dst_idx = b * max_seq_len * kv_heads * head_dim +
                  cache_pos * kv_heads * head_dim +
                  h * head_dim + d;
    
    cache[dst_idx] = val;
}

void launch_kv_cache_update_dp(
    const half* new_k, const half* new_v,
    half* k_cache, half* v_cache,
    int batch_size, int seq_len, int kv_heads, int head_dim,
    int max_seq_len, const int32_t* d_position, cudaStream_t stream
) {
    int total = batch_size * seq_len * kv_heads * head_dim;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    
    kv_cache_update_kernel_dp<<<num_blocks, block_size, 0, stream>>>(
        new_k, k_cache, batch_size, seq_len, kv_heads, head_dim, max_seq_len, d_position
    );
    
    kv_cache_update_kernel_dp<<<num_blocks, block_size, 0, stream>>>(
        new_v, v_cache, batch_size, seq_len, kv_heads, head_dim, max_seq_len, d_position
    );
}

} // namespace kernels
} // namespace helios
