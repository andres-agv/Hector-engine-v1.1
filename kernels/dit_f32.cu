// kernels/dit_f32.cu
// Salidas FP32 para los DiT cuyas proyecciones pasan del rango de FP16 (Qwen-Image-2512: el aporte
// de un bloque al residuo llega a 1e8). La GEMM toma el peso ya en FP16 y escribe en FP32; la suma
// con puerta lee esa salida y le pone el sesgo.

#include "kernels_flux2.hpp"
#include "cublas_context.hpp"
#include "per_device.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 4096)); }

__global__ void gated_add_f32_kernel(float* __restrict__ h, const half* __restrict__ gate, const float* __restrict__ y,
                                     const half* __restrict__ bias, size_t count, int width) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int c = int(i % width);
        h[i] += __half2float(gate[c]) * (y[i] + (bias ? __half2float(bias[c]) : 0.0f));
    }
}

__device__ __forceinline__ float block_sum(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

// Una cabeza de una fila por bloque, un par por hilo: sesgo y, si hay norma, RMSNorm con su peso y
// RoPE de pares intercalados desde la fila row0 de las tablas. Todo en FP32; sale en FP16.
__global__ void head_prep_f32_kernel(const float* __restrict__ in, const half* __restrict__ bias, half* __restrict__ out,
                                     const half* __restrict__ norm, const float* __restrict__ cos_table,
                                     const float* __restrict__ sin_table, int row0, int width, int head_dim, float eps) {
    __shared__ float shared[32];
    const int r = blockIdx.x, h = blockIdx.y, d = 2 * threadIdx.x;
    const bool active = d < head_dim;
    const size_t at = size_t(r) * width + size_t(h) * head_dim + d;
    const int c = h * head_dim + d;
    float a = active ? in[at] + __half2float(bias[c]) : 0.0f;
    float b = active ? in[at + 1] + __half2float(bias[c + 1]) : 0.0f;
    if (norm) {
        const float rms = rsqrtf(block_sum(a * a + b * b, shared) / head_dim + eps);
        if (!active) return;
        a *= rms * __half2float(norm[d]);
        b *= rms * __half2float(norm[d + 1]);
        const float* co = cos_table + size_t(row0 + r) * head_dim;
        const float* si = sin_table + size_t(row0 + r) * head_dim;
        const float x = a * co[d] - b * si[d], y = b * co[d + 1] + a * si[d + 1];
        a = x;
        b = y;
    }
    if (!active) return;
    out[at] = __float2half(a);
    out[at + 1] = __float2half(b);
}

}  // namespace

void launch_dit_head_prep_f32(const float* in, const half* bias, half* out, const half* norm, const float* cos_table,
                              const float* sin_table, int row0, int rows, int heads, int head_dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    const int threads = ((head_dim / 2 + 31) / 32) * 32;
    head_prep_f32_kernel<<<dim3(rows, heads), threads, 0, stream>>>(in, bias, out, norm, cos_table, sin_table, row0, heads * head_dim,
                                                                      head_dim, eps);
}

half* dit_weight_scratch(size_t count) {
    struct Scratch { half* data = nullptr; size_t capacity = 0; };
    static PerDevice<Scratch> scratches;
    Scratch& scratch = scratches.current();
    if (count > scratch.capacity) {
        if (scratch.data) cudaFree(scratch.data);
        scratch.data = nullptr;
        scratch.capacity = 0;
        if (cudaMalloc(&scratch.data, count * sizeof(half)) != cudaSuccess) throw std::runtime_error("DiT FP32: sin memoria para el peso");
        scratch.capacity = count;
    }
    return scratch.data;
}

void launch_dit_matmul_f32(const half* input, const half* weight, float* output, int M, int K, int N, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const float alpha = 1.0f, beta = 0.0f;
    // Fila mayor: out[M, N] = in[M, K] · W[N, K]ᵀ, que en columnas es Wᵀ · in.
    const auto result = cublasGemmEx(cublas_handle_for_stream(stream), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, weight, CUDA_R_16F,
                                     K, input, CUDA_R_16F, K, &beta, output, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (result != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("DiT FP32: cublasGemmEx falló (" + std::to_string(int(result)) + ")");
}

void launch_flux2_gated_add_f32(float* h, const half* gate, const float* y, const half* bias, int rows, int width, cudaStream_t stream) {
    const size_t count = size_t(rows) * width;
    if (count) gated_add_f32_kernel<<<grid_for(count), kThreads, 0, stream>>>(h, gate, y, bias, count, width);
}

}  // namespace kernels
}  // namespace helios
