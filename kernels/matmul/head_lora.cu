// kernels/matmul/head_lora.cu
// logits += up · (down · x): la LoRA de la cabeza (src/inference/head_lora.hpp).
//
// Los factores son FP16 y las sumas, FP32. `up` va traspuesta, [rango, N]: cada hilo lleva una palabra y los
// de un warp leen seguido. Cada fila de `down` la suma un bloque, en un orden fijo: el resultado se repite.
#include "kernels.hpp"

#include <cuda_fp16.h>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

__global__ void head_lora_down_kernel(const half* __restrict__ x, const half* __restrict__ down, float* __restrict__ mid, int K, int rank) {
    const int m = blockIdx.x / rank, r = blockIdx.x % rank;
    const half* a = x + size_t(m) * K;
    const half* b = down + size_t(r) * K;
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += kThreads) sum = fmaf(__half2float(a[k]), __half2float(b[k]), sum);
    for (int o = 16; o > 0; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __shared__ float partial[kThreads / 32];
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < kThreads / 32; ++w) total += partial[w];
        mid[blockIdx.x] = total;
    }
}

__global__ void head_lora_up_kernel(const float* __restrict__ mid, const half* __restrict__ up, half* __restrict__ y, int N, int rank) {
    const int n = blockIdx.x * kThreads + threadIdx.x;
    if (n >= N) return;
    const float* z = mid + size_t(blockIdx.y) * rank;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) sum = fmaf(z[r], __half2float(up[size_t(r) * N + n]), sum);
    half* out = y + size_t(blockIdx.y) * N + n;
    *out = __float2half(__half2float(*out) + sum);
}

}  // namespace

void launch_head_lora(const half* x, const half* down, const half* up, float* mid, half* logits, int rows, int K, int N, int rank,
                      cudaStream_t stream) {
    head_lora_down_kernel<<<rows * rank, kThreads, 0, stream>>>(x, down, mid, K, rank);
    head_lora_up_kernel<<<dim3((N + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(mid, up, logits, N, rank);
}

}  // namespace kernels
}  // namespace helios
