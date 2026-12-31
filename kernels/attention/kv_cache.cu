// kernels/attention/kv_cache.cu
// ============================================================================
// KV CACHE — escritura de K/V nuevas en la caché (anillo)
// ============================================================================

#include "kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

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
    launch_kv_round(k_cache, v_cache, seq_len, kv_heads, head_dim, max_seq_len, position, nullptr, stream);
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
    launch_kv_round(k_cache, v_cache, seq_len, kv_heads, head_dim, max_seq_len, 0, d_position, stream);
}

} // namespace kernels
} // namespace helios
