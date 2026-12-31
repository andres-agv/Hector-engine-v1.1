// kernels/models/dit_f32.cu
// Salidas FP32 para los DiT cuyas proyecciones pasan del rango de FP16 (Qwen-Image-2512: el aporte
// de un bloque al residuo llega a 1e8). La GEMM toma el peso ya en FP16 y escribe en FP32; la suma
// con puerta lee esa salida y le pone el sesgo.
//
// Lo que tiene que volver a FP16 para la siguiente GEMM o para la atención (la capa oculta de la
// MLP, v) se baja de escala con una potencia de 2 que lo deja por debajo de kFp16Room; la suma con
// puerta la deshace, porque lo que hay entre medias (mlp_down, la atención y o) es lineal. Las
// potencias de 2 no cambian la mantisa.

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

constexpr float kFp16Room = 16384.0f;   // un cuarto del máximo de FP16: margen para la GEMM y la atención

// La potencia de 2 más pequeña que deja `peak` por debajo de kFp16Room (1 si ya cabe).
__device__ __forceinline__ float room_scale(float peak) {
    return peak > kFp16Room ? exp2f(ceilf(log2f(peak / kFp16Room))) : 1.0f;
}

// h += gate · (y · escala + sesgo); la escala, la de la fila (stride 1) o una para todo (stride 0).
__global__ void gated_add_f32_kernel(float* __restrict__ h, const half* __restrict__ gate, const float* __restrict__ y,
                                     const half* __restrict__ bias, const float* __restrict__ scale, int scale_stride,
                                     size_t count, int width) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int c = int(i % width);
        const float s = scale ? scale[(i / width) * scale_stride] : 1.0f;
        h[i] += __half2float(gate[c]) * (y[i] * s + (bias ? __half2float(bias[c]) : 0.0f));
    }
}

__device__ __forceinline__ float block_max(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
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

// Una fila por bloque: GELU (tanh) de entrada + sesgo, en FP32; la fila sale en FP16 dividida por
// su escala (potencia de 2), que queda en row_scale[r] para deshacerla tras mlp_down.
__global__ void gelu_scale_f32_kernel(float* __restrict__ in, const half* __restrict__ bias, half* __restrict__ out,
                                      float* __restrict__ row_scale, int width) {
    __shared__ float shared[32];
    float* row = in + size_t(blockIdx.x) * width;
    float peak = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float x = row[c] + __half2float(bias[c]);
        const float g = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        row[c] = g;
        peak = fmaxf(peak, fabsf(g));
    }
    const float s = room_scale(block_max(peak, shared));
    const float inv = 1.0f / s;
    half* dst = out + size_t(blockIdx.x) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) dst[c] = __float2half(row[c] * inv);
    if (threadIdx.x == 0) row_scale[blockIdx.x] = s;
}

// El máximo de |x + sesgo| de todas las filas, en los bits de un float positivo (se ordenan igual
// que enteros sin signo).
__global__ void abs_max_kernel(const float* __restrict__ x, const half* __restrict__ bias, unsigned int* __restrict__ peak,
                               size_t count, int width) {
    __shared__ float shared[32];
    float m = 0.0f;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        m = fmaxf(m, fabsf(x[i] + __half2float(bias[i % width])));
    m = block_max(m, shared);
    if (threadIdx.x == 0) atomicMax(peak, __float_as_uint(m));
}

__global__ void peak_to_scale_kernel(float* scale) {
    scale[0] = room_scale(__uint_as_float(*reinterpret_cast<unsigned int*>(scale)));
}

// Una cabeza de una fila por bloque, un par por hilo: sesgo y, si hay norma, RMSNorm con su peso y
// RoPE de pares intercalados desde la fila row0 de las tablas. Todo en FP32; sale en FP16, dividido
// por *scale si lo hay (v).
__global__ void head_prep_f32_kernel(const float* __restrict__ in, const half* __restrict__ bias, half* __restrict__ out,
                                     const half* __restrict__ norm, const float* __restrict__ cos_table,
                                     const float* __restrict__ sin_table, const float* __restrict__ scale, int row0, int width,
                                     int head_dim, float eps) {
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
    if (scale) {
        const float inv = 1.0f / scale[0];
        a *= inv;
        b *= inv;
    }
    out[at] = __float2half(a);
    out[at + 1] = __float2half(b);
}

}  // namespace

void launch_dit_head_prep_f32(const float* in, const half* bias, half* out, const half* norm, const float* cos_table,
                              const float* sin_table, const float* scale, int row0, int rows, int heads, int head_dim, float eps,
                              cudaStream_t stream) {
    if (rows <= 0) return;
    const int threads = ((head_dim / 2 + 31) / 32) * 32;
    head_prep_f32_kernel<<<dim3(rows, heads), threads, 0, stream>>>(in, bias, out, norm, cos_table, sin_table, scale, row0,
                                                                      heads * head_dim, head_dim, eps);
}

void launch_dit_gelu_scale_f32(float* in, const half* bias, half* out, float* row_scale, int rows, int width, cudaStream_t stream) {
    if (rows > 0) gelu_scale_f32_kernel<<<rows, kThreads, 0, stream>>>(in, bias, out, row_scale, width);
}

void launch_dit_abs_max_scale(const float* x, const half* bias, float* scale, size_t count, int width, bool reset, bool finalize,
                              cudaStream_t stream) {
    if (reset && cudaMemsetAsync(scale, 0, sizeof(float), stream) != cudaSuccess) throw std::runtime_error("DiT FP32: memset de la escala");
    if (count) abs_max_kernel<<<grid_for(count), kThreads, 0, stream>>>(x, bias, reinterpret_cast<unsigned int*>(scale), count, width);
    if (finalize) peak_to_scale_kernel<<<1, 1, 0, stream>>>(scale);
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

void launch_flux2_gated_add_f32(float* h, const half* gate, const float* y, const half* bias, const float* scale, int scale_stride,
                                int rows, int width, cudaStream_t stream) {
    const size_t count = size_t(rows) * width;
    if (count) gated_add_f32_kernel<<<grid_for(count), kThreads, 0, stream>>>(h, gate, y, bias, scale, scale_stride, count, width);
}

}  // namespace kernels
}  // namespace helios
