// kernels/models/glimmer.cu
// Las normas de Muse Glimmer 1.5 (modeling_muse_glimmer.py de transformers). Cada subcapa lleva una a la entrada y
// otra a la salida, y sus pesos se guardan centrados en cero: se multiplica por (1 + peso). El residuo va en FP32.

#include "kernels_glimmer.hpp"

namespace helios {
namespace kernels {
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float value(float v) { return v; }
__device__ __forceinline__ float value(half v) { return __half2float(v); }

// 1 / √(media de cuadrados + eps) de una fila, igual en todos los hilos del bloque.
template <typename T>
__device__ __forceinline__ float inverse_rms(const T* row, int width, float eps, float* shared) {
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += THREADS) { const float v = value(row[c]); sum += v * v; }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < THREADS / 32; w++) sum += shared[w];
    return rsqrtf(sum / width + eps);
}

template <typename T>
__global__ void norm_kernel(const T* x, const half* __restrict__ weight, half* out, int width,
                            float eps, float offset) {
    __shared__ float shared[THREADS / 32];
    const size_t at = size_t(blockIdx.x) * width;
    const float inv = inverse_rms(x + at, width, eps, shared);
    for (int c = threadIdx.x; c < width; c += THREADS) out[at + c] = __float2half_rn(value(x[at + c]) * inv * (offset + __half2float(weight[c])));
}

__global__ void add_norm_kernel(const half* __restrict__ y, const half* __restrict__ weight, float* __restrict__ residual,
                                int width, float eps, float offset) {
    __shared__ float shared[THREADS / 32];
    const size_t at = size_t(blockIdx.x) * width;
    const float inv = inverse_rms(y + at, width, eps, shared);
    for (int c = threadIdx.x; c < width; c += THREADS)
        residual[at + c] += __half2float(y[at + c]) * inv * (offset + __half2float(weight[c]));
}

}  // namespace

void launch_glimmer_norm(const float* x, const half* weight, half* out, int rows, int width, float eps, float offset,
                         cudaStream_t stream) {
    norm_kernel<<<rows, THREADS, 0, stream>>>(x, weight, out, width, eps, offset);
}

void launch_glimmer_norm(const half* x, const half* weight, half* out, int rows, int width, float eps, float offset,
                         cudaStream_t stream) {
    norm_kernel<<<rows, THREADS, 0, stream>>>(x, weight, out, width, eps, offset);
}

void launch_glimmer_add_norm(const half* y, const half* weight, float* residual, int rows, int width, float eps,
                             float offset, cudaStream_t stream) {
    add_norm_kernel<<<rows, THREADS, 0, stream>>>(y, weight, residual, width, eps, offset);
}

}  // namespace kernels
}  // namespace helios
