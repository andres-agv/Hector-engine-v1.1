// Escritura y lectura en bloque del KV en 8 bits (kv8.cuh).
#include "kernels.hpp"
#include "kv8.cuh"

namespace helios {
namespace kernels {

namespace {

// Un bloque de 256 valores por CTA y un grupo de 32 por warp.
__global__ __launch_bounds__(256) void kv8_store_kernel(const half* __restrict__ new_k, const half* __restrict__ new_v,
                                                        uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
                                                        int rows, int row_blocks, int slots, int position,
                                                        const int32_t* __restrict__ d_position) {
    const int block = blockIdx.x % row_blocks;
    const bool value = (blockIdx.x / row_blocks) & 1;
    const int row = blockIdx.x / (2 * row_blocks);
    if (row >= rows) return;
    const int slot = ((d_position ? *d_position : position) + row) % slots;
    const size_t at = size_t(row) * row_blocks + block;
    const float x = __half2float((value ? new_v : new_k)[at * kv8::BLOCK + threadIdx.x]);
    uint8_t* out = (value ? v_cache : k_cache) + (size_t(slot) * row_blocks + block) * kv8::BYTES;

    float peak = fabsf(x);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, o));
    // El FP16 que no se queda corto: así el mayor del grupo no se recorta. Divisiones exactas, no las de fast math.
    const float ideal = __fdiv_rn(peak, 127.0f);
    unsigned short bits = __half_as_ushort(__float2half_rn(ideal));
    if (__half2float(__ushort_as_half(bits)) < ideal) ++bits;
    const float step = __half2float(__ushort_as_half(bits));
    const float code = step > 0.0f ? fminf(127.0f, fmaxf(-127.0f, roundf(__fdiv_rn(x, step)))) : 0.0f;
    out[kv8::HEADER + threadIdx.x] = uint8_t(int(code) + 128);
    if (threadIdx.x % 32 == 0) reinterpret_cast<half*>(out)[threadIdx.x / 32] = __ushort_as_half(bits);
}

__global__ __launch_bounds__(256) void kv8_expand_kernel(const uint8_t* __restrict__ cache, half* __restrict__ out) {
    const uint8_t* in = cache + size_t(blockIdx.x) * kv8::BYTES;
    const float step = __half2float(kv8::load_step(in, threadIdx.x));
    out[size_t(blockIdx.x) * kv8::BLOCK + threadIdx.x] = __float2half_rn(float(int(in[kv8::HEADER + threadIdx.x]) - 128) * step);
}

}  // namespace

void launch_kv8_store(const half* new_k, const half* new_v, uint8_t* k_cache, uint8_t* v_cache, int rows, int kv_heads,
                      int head_dim, int slots, int position, const int32_t* d_position, cudaStream_t stream) {
    const int row_blocks = kv_heads * head_dim / kv8::BLOCK;
    kv8_store_kernel<<<rows * 2 * row_blocks, 256, 0, stream>>>(new_k, new_v, k_cache, v_cache, rows, row_blocks, slots,
                                                               position, d_position);
}

void launch_kv8_expand(const uint8_t* cache, half* out, int rows, int row_values, cudaStream_t stream) {
    kv8_expand_kernel<<<rows * (row_values / kv8::BLOCK), 256, 0, stream>>>(cache, out);
}

}  // namespace kernels
}  // namespace helios
