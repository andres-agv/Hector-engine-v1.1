// kernels/attention/attention_decode.cu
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
#include "attention_common.cuh"

namespace helios {
namespace kernels {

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

} // namespace kernels
} // namespace helios
