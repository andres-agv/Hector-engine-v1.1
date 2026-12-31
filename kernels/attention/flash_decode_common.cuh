// Lo que comparten los decodes partidos en la secuencia, con el KV en FP16 (attention_flash_decode.cu) y en 8 bits
// (attention_flash_decode_kv8.cu): qué claves mira la query, cómo se reparten y la unión de los trozos.
#pragma once

#include "kernels.hpp"
#include <cuda_fp16.h>

namespace helios {
namespace kernels {
namespace {

constexpr int FD_THREADS = 128;
constexpr int FD_WARPS = FD_THREADS / 32;
constexpr int FD_TILE = 256;         // keys per shared-memory tile

// The keys the query looks at, in order: [first, seq_len), or with QSA the groups in
// qsa.cu's list ([G, n, groups...]) followed by the incomplete group from G * ratio on.
struct FdKeys {
    const int* groups;
    int ratio, picked, first, count;
    __device__ int position(int i) const {
        return i < picked * ratio ? groups[i / ratio] * ratio + i % ratio : first + i - picked * ratio;
    }
};

__device__ __forceinline__ FdKeys fd_keys(int seq_len, int window, const int* qsa_list, int qsa_ratio) {
    FdKeys k{nullptr, 1, 0, window > 0 ? max(0, seq_len - window) : 0, 0};
    if (qsa_list && qsa_list[0] > 0) k = FdKeys{qsa_list + 2, qsa_ratio, qsa_list[1], qsa_list[0] * qsa_ratio, 0};
    k.count = k.picked * k.ratio + seq_len - k.first;
    return k;
}

__device__ __forceinline__ void fd_split_range(int count, int splits, int min_chunk, int& chunk, int& active_splits) {
    chunk = max(min_chunk, (count + splits - 1) / splits);
    active_splits = (count + chunk - 1) / chunk;
}

__device__ __forceinline__ float fd_block_reduce(float v, float* scratch, bool is_max) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, v, o);
        v = is_max ? fmaxf(v, other) : v + other;
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = scratch[0];
    #pragma unroll
    for (int w = 1; w < FD_WARPS; ++w) r = is_max ? fmaxf(r, scratch[w]) : r + scratch[w];
    return r;
}

}  // namespace

// Une los trozos de `partials`, [cabeza][trozo]{máximo, suma, salida}, en attention_flash_decode.cu.
void launch_flash_decode_merge(const float* partials, half* output, const int32_t* d_seq_len, int num_heads, int head_dim,
                               int window, int splits, int min_chunk, const int* qsa_list, int qsa_ratio, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
