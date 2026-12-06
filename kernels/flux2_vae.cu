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
#include <type_traits>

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

// GroupNorm como afín por canal: y = x·a + b, con a = γ/σ y b = β − μ·γ/σ (en FP32).
__global__ void norm_affine_kernel(const double* __restrict__ stats, const half* __restrict__ gamma, const half* __restrict__ beta,
                                   int channels, int channels_per_group, float* __restrict__ affine) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int g = c / channels_per_group;
    const double a = stats[2 * g + 1] * double(__half2float(gamma[c]));
    affine[2 * c] = float(a);
    affine[2 * c + 1] = float(double(__half2float(beta[c])) - stats[2 * g] * a);
}

// col[(c·9 + ky·3 + kx), p] para los píxeles p de la franja, salida de H×W; cada bloque, una fila
// (blockIdx.y) y un tramo de píxeles. La entrada mide in_h×in_w: igual (paso 1, relleno 1), la
// mitad (`mode` 1: cada píxel de salida lee el de (y/2, x/2) de la imagen aumentada) o el doble
// (`mode` 2: paso 2 sin relleno arriba ni a la izquierda y un cero abajo y a la derecha, el
// Downsample2D del codificador). Con NORM, cada valor leído pasa por el GroupNorm (afín por canal)
// y SiLU antes de entrar, y el relleno es cero después de normalizar; entonces la columna va en
// FP16 (valores normalizados: el mismo redondeo que TF32).
template <bool NORM, typename T>
__global__ void im2col_kernel(const float* __restrict__ x, T* __restrict__ col, int H, int W, int mode, size_t p0, size_t band,
                              const float* __restrict__ affine, bool silu) {
    const int row = blockIdx.y, k = row % 9, c = row / 9;
    const int in_h = mode == 1 ? H / 2 : mode == 2 ? H * 2 : H, in_w = mode == 1 ? W / 2 : mode == 2 ? W * 2 : W;
    const float* plane = x + size_t(c) * in_h * in_w;
    float a = 1.0f, b = 0.0f;
    if (NORM) { a = affine[2 * c]; b = affine[2 * c + 1]; }
    T* out = col + size_t(row) * band;
    for (size_t p = blockIdx.x * size_t(blockDim.x) + threadIdx.x; p < band; p += size_t(gridDim.x) * blockDim.x) {
        const size_t pixel = p0 + p;
        const int oy = int(pixel / W), ox = int(pixel - size_t(oy) * W);
        int sy, sx;
        bool inside;
        if (mode == 2) {
            sy = 2 * oy + k / 3; sx = 2 * ox + k % 3;
            inside = sy < in_h && sx < in_w;
        } else {
            const int y = oy + k / 3 - 1, xx = ox + k % 3 - 1;
            inside = y >= 0 && y < H && xx >= 0 && xx < W;
            sy = mode == 1 ? y >> 1 : y; sx = mode == 1 ? xx >> 1 : xx;
        }
        float v = 0.0f;
        if (inside) {
            v = plane[size_t(sy) * in_w + sx];
            if (NORM) {
                v = v * a + b;
                if (silu) v = v / (1.0f + __expf(-v));
            }
        }
        out[p] = T(v);
    }
}

__global__ void bias_kernel(float* __restrict__ out, const half* __restrict__ bias, size_t hw, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        out[i] += __half2float(bias[i / hw]);
}

// out[c·hw + p0 + p] = band[c·n + p] + sesgo: la franja de la convolución 1×1 en su sitio.
__global__ void place_band_kernel(const float* __restrict__ band, float* __restrict__ out, const half* __restrict__ bias,
                                  size_t n, size_t hw, size_t p0, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const size_t c = i / n, p = i % n;
        out[c * hw + p0 + p] = band[i] + __half2float(bias[c]);
    }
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

// out (m × n, columnas) = a (m × k) · b (k × n). FP32 con núcleos tensoriales en TF32 (entradas con
// 10 bits de mantisa, como los pesos FP16 del HNF), o FP16 con suma en FP32.
template <typename T>
void gemm(cudaStream_t stream, int m, int n, int k, const T* a, int lda, const T* b, int ldb, float* c, int ldc, bool accumulate) {
    cublasHandle_t handle = cublas_handle_for_stream(stream);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    constexpr bool f32 = std::is_same<T, float>::value;
    const cudaDataType type = f32 ? CUDA_R_32F : CUDA_R_16F;
    if (!handle || cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, type, lda, b, type, ldb, &beta, c, CUDA_R_32F, ldc,
                                f32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("VAE FLUX.2: cublasGemmEx");
}

}  // namespace

const double* launch_vae_group_stats(const float* x, int channels, size_t hw, int groups, float eps, double* partial, int chunks,
                                     cudaStream_t stream) {
    const size_t group_size = size_t(channels / groups) * hw;
    group_partial_kernel<<<dim3(groups, chunks), kThreads, 0, stream>>>(x, group_size, chunks, partial);
    group_stats_kernel<<<(groups + 63) / 64, 64, 0, stream>>>(partial, groups, chunks, double(group_size), eps);
    return partial + 2 * size_t(groups) * chunks;
}

void launch_vae_group_norm(const float* x, float* out, int channels, size_t hw, int groups, const half* gamma, const half* beta,
                           float eps, bool silu, double* partial, int chunks, cudaStream_t stream) {
    const double* stats = launch_vae_group_stats(x, channels, hw, groups, eps, partial, chunks, stream);
    const size_t count = size_t(channels) * hw;
    group_apply_kernel<<<grid_for(count), kThreads, 0, stream>>>(x, out, stats, channels / groups, hw, gamma, beta, silu, count);
}

void launch_vae_conv(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels, int H,
                     int W, int kernel, int mode, bool accumulate, void* workspace, size_t workspace_bytes, float* weight32,
                     cudaStream_t stream, const VaeConvNorm* norm) {
    const size_t pixels = size_t(H) * W;
    const size_t K = size_t(in_channels) * kernel * kernel;
    // Sin norma, la entrada puede salirse del rango de FP16: FP32 con los pesos pasados a FP32.
    if (!norm) launch_vae_half_to_float(weight, weight32, K * out_channels, stream);
    if (kernel == 1) {
        if (mode != 0 || norm) throw std::runtime_error("VAE FLUX.2: convolución 1×1 con cambio de tamaño o norma");
        // out[co, p] = Σ W[co, ci] · x[ci, p]: en columnas, (P × Co) = (P × Ci) · (Ci × Co).
        gemm<float>(stream, int(pixels), out_channels, in_channels, x, int(pixels), weight32, in_channels, out, int(pixels), accumulate);
    } else {
        const size_t element = norm ? sizeof(half) : sizeof(float);
        // Franjas de un múltiplo de 64 píxeles: filas alineadas para cuBLAS.
        size_t band = std::min(pixels, workspace_bytes / element / K);
        if (band < pixels) band = band / 64 * 64;
        if (band == 0) throw std::runtime_error("VAE FLUX.2: espacio de trabajo corto para la convolución");
        if (norm) {
            const int cpg = norm->channels_per_group;
            norm_affine_kernel<<<(in_channels + 127) / 128, 128, 0, stream>>>(norm->stats, norm->gamma, norm->beta, in_channels, cpg,
                                                                              norm->affine);
        }
        for (size_t p0 = 0; p0 < pixels; p0 += band) {
            const size_t n = std::min(band, pixels - p0);
            const dim3 grid(unsigned(std::min<size_t>((n + kThreads - 1) / kThreads, 64)), unsigned(K));
            if (norm) {
                half* col = static_cast<half*>(workspace);
                im2col_kernel<true, half><<<grid, kThreads, 0, stream>>>(x, col, H, W, mode, p0, n, norm->affine, norm->silu);
                gemm<half>(stream, int(n), out_channels, int(K), col, int(n), weight, int(K), out + p0, int(pixels), accumulate);
            } else {
                float* col = static_cast<float*>(workspace);
                im2col_kernel<false, float><<<grid, kThreads, 0, stream>>>(x, col, H, W, mode, p0, n, nullptr, false);
                gemm<float>(stream, int(n), out_channels, int(K), col, int(n), weight32, int(K), out + p0, int(pixels), accumulate);
            }
        }
    }
    const size_t count = size_t(out_channels) * pixels;
    bias_kernel<<<grid_for(count), kThreads, 0, stream>>>(out, bias, pixels, count);
}

void launch_vae_conv1x1_over(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels,
                             size_t pixels, void* workspace, size_t workspace_bytes, float* weight32, cudaStream_t stream) {
    launch_vae_half_to_float(weight, weight32, size_t(in_channels) * out_channels, stream);
    size_t band = std::min(pixels, workspace_bytes / sizeof(float) / out_channels);
    if (band < pixels) band = band / 64 * 64;
    if (band == 0) throw std::runtime_error("VAE FLUX.2: espacio de trabajo corto para la convolución 1×1");
    float* tmp = static_cast<float*>(workspace);
    for (size_t p0 = 0; p0 < pixels; p0 += band) {
        const size_t n = std::min(band, pixels - p0);
        // La franja entera sale a tmp antes de escribir nada en `out`, que puede pisar a `x`.
        gemm<float>(stream, int(n), out_channels, in_channels, x + p0, int(pixels), weight32, in_channels, tmp, int(n), false);
        const size_t count = n * out_channels;
        place_band_kernel<<<grid_for(count), kThreads, 0, stream>>>(tmp, out, bias, n, pixels, p0, count);
    }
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
