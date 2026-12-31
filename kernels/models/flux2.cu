// Kernels del transformer de difusión de FLUX.2 [klein]. Ver src/diffusion/flux2/flux2_dit.cpp.
//
// El residuo de cada flujo va en FP32: en un DiT las activaciones crecen bloque a bloque (diffusers
// las recorta a ±65504 cuando corre en FP16) y una suma con puerta en FP16 perdería bits en cada
// bloque. Lo que entra a las matrices (normalizado, atención, MLP) va en FP16, como en el resto
// del motor.
#include "kernels.hpp"

#include <cuda_fp16.h>

#include <algorithm>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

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

// LayerNorm sin afín de una fila FP32, modulada: (x − μ)/σ · (1 + scale) + shift, a FP16.
__global__ void ln_mod_kernel(const float* __restrict__ x, const half* __restrict__ shift, const half* __restrict__ scale,
                              half* __restrict__ out, int width, float eps) {
    __shared__ float shared[32];
    const float* row = x + size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) sum += row[c];
    const float mean = block_sum(sum, shared) / width;
    float var = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float d = row[c] - mean; var += d * d; }
    const float rstd = rsqrtf(block_sum(var, shared) / width + eps);
    half* o = out + size_t(blockIdx.x) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        o[c] = __float2half((row[c] - mean) * rstd * (1.0f + __half2float(scale[c])) + (shift ? __half2float(shift[c]) : 0.0f));
}

// h += puerta · y; con TANH, la puerta pasa por tanh (Qwen-Image-2.1).
template <bool TANH>
__global__ void gated_add_kernel(float* __restrict__ h, const half* __restrict__ gate, const half* __restrict__ y,
                                 size_t count, int width) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const float g = __half2float(gate[i % width]);
        h[i] += (TANH ? tanhf(g) : g) * __half2float(y[i]);
    }
}

__global__ void to_f32_kernel(const half* __restrict__ in, float* __restrict__ out, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __half2float(in[i]);
}

// silu(primera mitad) · segunda mitad, de una fila con zancada a otra.
__global__ void swiglu_kernel(const half* __restrict__ in, int in_stride, half* __restrict__ out, int out_stride, int half_width) {
    const half* a = in + size_t(blockIdx.x) * in_stride;
    half* o = out + size_t(blockIdx.x) * out_stride;
    for (int c = threadIdx.x; c < half_width; c += blockDim.x) {
        const float g = __half2float(a[c]), u = __half2float(a[half_width + c]);
        o[c] = __float2half(g / (1.0f + __expf(-g)) * u);
    }
}

// Una cabeza de una fila: RMSNorm con peso y RoPE de pares intercalados con la tabla de su fila
// (blockIdx.z 0: q, 1: k), o copia de v (blockIdx.z 2). Cada hilo lleva un par (2i, 2i+1).
__global__ void qk_prep_kernel(const half* __restrict__ q_in, const half* __restrict__ k_in, const half* __restrict__ v_in,
                               int in_stride, half* __restrict__ q_out, half* __restrict__ k_out, half* __restrict__ v_out,
                               int out_stride, const half* __restrict__ q_norm, const half* __restrict__ k_norm,
                               const float* __restrict__ cos_table, const float* __restrict__ sin_table, int row0,
                               int head_dim, float eps) {
    __shared__ float shared[32];
    const int r = blockIdx.x, h = blockIdx.y, which = blockIdx.z, i = threadIdx.x;
    const half* in = (which == 0 ? q_in : which == 1 ? k_in : v_in) + size_t(r) * in_stride + h * head_dim;
    half* out = (which == 0 ? q_out : which == 1 ? k_out : v_out) + size_t(r) * out_stride + h * head_dim;
    const int d = 2 * i;
    const bool active = d < head_dim;
    float a = active ? __half2float(in[d]) : 0.0f, b = active ? __half2float(in[d + 1]) : 0.0f;
    if (which == 2) {
        if (active) { out[d] = in[d]; out[d + 1] = in[d + 1]; }
        return;
    }
    const float rms = rsqrtf(block_sum(a * a + b * b, shared) / head_dim + eps);
    if (!active) return;
    const half* w = which == 0 ? q_norm : k_norm;
    a *= rms * __half2float(w[d]);
    b *= rms * __half2float(w[d + 1]);
    const float* c = cos_table + size_t(row0 + r) * head_dim;
    const float* s = sin_table + size_t(row0 + r) * head_dim;
    out[d] = __float2half(a * c[d] - b * s[d]);
    out[d + 1] = __float2half(b * c[d + 1] + a * s[d + 1]);
}

__global__ void euler_kernel(float* __restrict__ latents, half* __restrict__ latents16, const half* __restrict__ velocity,
                             float dt, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const float x = latents[i] + dt * __half2float(velocity[i]);
        latents[i] = x;
        latents16[i] = __float2half(x);
    }
}

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 4096)); }

}  // namespace

void launch_flux2_ln_mod(const float* x, const half* shift, const half* scale, half* out, int rows, int width, float eps,
                         cudaStream_t stream) {
    if (rows > 0) ln_mod_kernel<<<rows, kThreads, 0, stream>>>(x, shift, scale, out, width, eps);
}

void launch_flux2_gated_add(float* h, const half* gate, const half* y, int rows, int width, cudaStream_t stream, bool tanh_gate) {
    const size_t count = size_t(rows) * width;
    if (!count) return;
    if (tanh_gate) gated_add_kernel<true><<<grid_for(count), kThreads, 0, stream>>>(h, gate, y, count, width);
    else gated_add_kernel<false><<<grid_for(count), kThreads, 0, stream>>>(h, gate, y, count, width);
}

void launch_flux2_to_f32(const half* in, float* out, size_t count, cudaStream_t stream) {
    if (count) to_f32_kernel<<<grid_for(count), kThreads, 0, stream>>>(in, out, count);
}

void launch_flux2_swiglu(const half* in, int in_stride, half* out, int out_stride, int rows, int half_width,
                         cudaStream_t stream) {
    if (rows > 0) swiglu_kernel<<<rows, kThreads, 0, stream>>>(in, in_stride, out, out_stride, half_width);
}

void launch_flux2_qk_prep(const half* q_in, const half* k_in, const half* v_in, int in_stride, half* q_out, half* k_out,
                          half* v_out, int out_stride, const half* q_norm, const half* k_norm, const float* cos_table,
                          const float* sin_table, int row0, int rows, int heads, int head_dim, float eps,
                          cudaStream_t stream) {
    if (rows <= 0) return;
    // Un hilo por par; los bloques tienen que ser de warps enteros para la reducción.
    const int threads = ((head_dim / 2 + 31) / 32) * 32;
    const dim3 grid(rows, heads, v_out && v_out != v_in ? 3 : 2);
    qk_prep_kernel<<<grid, threads, 0, stream>>>(q_in, k_in, v_in, in_stride, q_out, k_out, v_out, out_stride, q_norm,
                                                 k_norm, cos_table, sin_table, row0, head_dim, eps);
}

void launch_flux2_euler(float* latents, half* latents16, const half* velocity, float dt, size_t count, cudaStream_t stream) {
    if (count) euler_kernel<<<grid_for(count), kThreads, 0, stream>>>(latents, latents16, velocity, dt, count);
}

}  // namespace kernels
}  // namespace helios
