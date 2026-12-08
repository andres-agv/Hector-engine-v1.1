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

}  // namespace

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
