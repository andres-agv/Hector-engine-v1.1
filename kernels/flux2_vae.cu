// Kernels del decodificador VAE de FLUX.2 (src/flux2_vae.cpp). Todo en FP32 y NCHW (lote 1):
// diffusers marca este VAE con force_upcast (en FP16 se desborda), y FP32 cuesta poco aquí.
//
// La convolución 3×3 es im2col por franjas de píxeles más una SGEMM de cuBLAS: la columna entera
// de una imagen de 1024² con 256 canales serían 9 GB, así que se hace en trozos que caben en el
// espacio de trabajo. El aumento ×2 del vecino más cercano va dentro del im2col.
#include "cublas_context.hpp"
#include "kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 65535)); }

// Sumas parciales (en double) de cada trozo de cada grupo; el grupo es contiguo en NCHW.
__global__ void group_partial_kernel(const float* __restrict__ x, size_t group_size, int chunks, double* __restrict__ partial) {
    const int g = blockIdx.x, j = blockIdx.y;
    const size_t chunk = (group_size + chunks - 1) / chunks;
    const size_t begin = size_t(j) * chunk, end = begin + chunk < group_size ? begin + chunk : group_size;
    const float* p = x + size_t(g) * group_size;
    double s = 0.0, ss = 0.0;
    for (size_t i = begin + threadIdx.x; i < end; i += blockDim.x) { const double v = p[i]; s += v; ss += v * v; }
    __shared__ double sh_s[kThreads], sh_ss[kThreads];
    sh_s[threadIdx.x] = s; sh_ss[threadIdx.x] = ss;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) { sh_s[threadIdx.x] += sh_s[threadIdx.x + o]; sh_ss[threadIdx.x] += sh_ss[threadIdx.x + o]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { partial[2 * (size_t(g) * chunks + j)] = sh_s[0]; partial[2 * (size_t(g) * chunks + j) + 1] = sh_ss[0]; }
}

// Media y 1/σ de cada grupo, detrás de las sumas parciales.
__global__ void group_stats_kernel(double* __restrict__ partial, int groups, int chunks, double n, float eps) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    double s = 0.0, ss = 0.0;
    for (int j = 0; j < chunks; ++j) { s += partial[2 * (size_t(g) * chunks + j)]; ss += partial[2 * (size_t(g) * chunks + j) + 1]; }
    const double mean = s / n;
    double* stats = partial + 2 * size_t(groups) * chunks;
    stats[2 * g] = mean;
    stats[2 * g + 1] = 1.0 / sqrt(ss / n - mean * mean + eps);
}

__global__ void group_apply_kernel(const float* __restrict__ x, float* __restrict__ out, const double* __restrict__ stats,
                                   int channels_per_group, size_t hw, const half* __restrict__ gamma,
                                   const half* __restrict__ beta, bool silu, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t c = i / hw;
        const size_t g = c / channels_per_group;
        float y = float((x[i] - stats[2 * g]) * stats[2 * g + 1]) * __half2float(gamma[c]) + __half2float(beta[c]);
        if (silu) y = y / (1.0f + __expf(-y));
        out[i] = y;
    }
}

// col[(c·9 + ky·3 + kx), p] para los píxeles p de la franja, salida de H×W; con `upsample`, la
// entrada mide H/2×W/2 y cada píxel de salida lee el de (y/2, x/2).
__global__ void im2col_kernel(const float* __restrict__ x, float* __restrict__ col, int channels, int H, int W, bool upsample,
                              size_t p0, size_t band) {
    const size_t count = size_t(channels) * 9 * band;
    const int in_h = upsample ? H / 2 : H, in_w = upsample ? W / 2 : W;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t p = i % band, row = i / band;
        const int k = int(row % 9), c = int(row / 9);
        const size_t pixel = p0 + p;
        const int y = int(pixel / W) + k / 3 - 1, xx = int(pixel % W) + k % 3 - 1;
        float v = 0.0f;
        if (y >= 0 && y < H && xx >= 0 && xx < W) {
            const int sy = upsample ? y / 2 : y, sx = upsample ? xx / 2 : xx;
            v = x[(size_t(c) * in_h + sy) * in_w + sx];
        }
        col[i] = v;
    }
}

__global__ void bias_kernel(float* __restrict__ out, const float* __restrict__ bias, size_t hw, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        out[i] += bias[i / hw];
}

__global__ void half_to_float_kernel(const half* __restrict__ in, float* __restrict__ out, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        out[i] = __half2float(in[i]);
}

// [C, P] FP32 → [P, C] FP16 y al revés: los tokens del bloque de atención.
__global__ void to_tokens_kernel(const float* __restrict__ in, half* __restrict__ out, int channels, size_t pixels) {
    const size_t count = size_t(channels) * pixels;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t p = i / channels, c = i % channels;
        out[i] = __float2half(in[c * pixels + p]);
    }
}

__global__ void from_tokens_kernel(const half* __restrict__ in, float* __restrict__ out, int channels, size_t pixels) {
    const size_t count = size_t(channels) * pixels;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t c = i / pixels, p = i % pixels;
        out[i] = __half2float(in[p * channels + c]);
    }
}

void sgemm(cudaStream_t stream, int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c, int ldc,
           bool accumulate) {
    cublasHandle_t handle = cublas_handle_for_stream(stream);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    if (!handle || cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, lda, b, ldb, &beta, c, ldc) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("VAE FLUX.2: cublasSgemm");
}

}  // namespace

void launch_vae_group_norm(const float* x, float* out, int channels, size_t hw, int groups, const half* gamma, const half* beta,
                           float eps, bool silu, double* partial, int chunks, cudaStream_t stream) {
    const size_t group_size = size_t(channels / groups) * hw;
    group_partial_kernel<<<dim3(groups, chunks), kThreads, 0, stream>>>(x, group_size, chunks, partial);
    group_stats_kernel<<<(groups + 63) / 64, 64, 0, stream>>>(partial, groups, chunks, double(group_size), eps);
    const size_t count = size_t(channels) * hw;
    group_apply_kernel<<<grid_for(count), kThreads, 0, stream>>>(x, out, partial + 2 * size_t(groups) * chunks, channels / groups,
                                                                 hw, gamma, beta, silu, count);
}

void launch_vae_conv(const float* x, const float* weight, const float* bias, float* out, int in_channels, int out_channels, int H,
                     int W, int kernel, bool upsample, bool accumulate, float* workspace, size_t workspace_floats,
                     cudaStream_t stream) {
    const size_t pixels = size_t(H) * W;
    if (kernel == 1) {
        if (upsample) throw std::runtime_error("VAE FLUX.2: convolución 1×1 con aumento");
        // out[co, p] = Σ W[co, ci] · x[ci, p]: en columnas, (P × Co) = (P × Ci) · (Ci × Co).
        sgemm(stream, int(pixels), out_channels, in_channels, x, int(pixels), weight, in_channels, out, int(pixels), accumulate);
    } else {
        const size_t K = size_t(in_channels) * 9;
        const size_t band = std::min(pixels, workspace_floats / K);
        if (band == 0) throw std::runtime_error("VAE FLUX.2: espacio de trabajo corto para la convolución");
        for (size_t p0 = 0; p0 < pixels; p0 += band) {
            const size_t n = std::min(band, pixels - p0);
            im2col_kernel<<<grid_for(K * n), kThreads, 0, stream>>>(x, workspace, in_channels, H, W, upsample, p0, n);
            sgemm(stream, int(n), out_channels, int(K), workspace, int(n), weight, int(K), out + p0, int(pixels), accumulate);
        }
    }
    const size_t count = size_t(out_channels) * pixels;
    bias_kernel<<<grid_for(count), kThreads, 0, stream>>>(out, bias, pixels, count);
}

void launch_vae_half_to_float(const half* in, float* out, size_t count, cudaStream_t stream) {
    half_to_float_kernel<<<grid_for(count), kThreads, 0, stream>>>(in, out, count);
}

void launch_vae_to_tokens(const float* in, half* out, int channels, size_t pixels, cudaStream_t stream) {
    to_tokens_kernel<<<grid_for(size_t(channels) * pixels), kThreads, 0, stream>>>(in, out, channels, pixels);
}

void launch_vae_from_tokens(const half* in, float* out, int channels, size_t pixels, cudaStream_t stream) {
    from_tokens_kernel<<<grid_for(size_t(channels) * pixels), kThreads, 0, stream>>>(in, out, channels, pixels);
}

}  // namespace kernels
}  // namespace helios
