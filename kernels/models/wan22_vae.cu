// Kernels propios del decodificador del VAE de Wan 2.1 con el tiempo de verdad (src/diffusion/wan22/wan22_vae.cpp).
// Las convoluciones 3×3 y 1×1 de un solo cuadro y la atención son las de kernels/models/flux2_vae.cu.
#include "kernels_wan22.hpp"
#include "cublas_context.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 65535)); }

__global__ void input_kernel(const float* __restrict__ x, const half* __restrict__ gamma, const float* __restrict__ pixel_scale,
                             half* __restrict__ out, size_t hw, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float v = x[i];
        if (gamma) {
            v *= pixel_scale[i % hw] * __half2float(gamma[i / hw]);
            v = v / (1.0f + __expf(-v));
        }
        out[i] = __float2half(v);
    }
}

// col[((t·C + c)·9 + ky·3 + kx), p]: cada bloque, una fila (blockIdx.y) y un tramo de píxeles.
__global__ void im2col3_kernel(const half* __restrict__ f0, const half* __restrict__ f1, const half* __restrict__ f2,
                               half* __restrict__ col, int channels, int H, int W, size_t p0, size_t band) {
    const int row = blockIdx.y, k = row % 9, tc = row / 9, t = tc / channels, c = tc % channels;
    const half* frame = t == 0 ? f0 : t == 1 ? f1 : f2;
    const half* plane = frame ? frame + size_t(c) * H * W : nullptr;
    half* out = col + size_t(row) * band;
    for (size_t p = blockIdx.x * size_t(blockDim.x) + threadIdx.x; p < band; p += size_t(gridDim.x) * blockDim.x) {
        const size_t pixel = p0 + p;
        const int oy = int(pixel / W), y = oy + k / 3 - 1, x = int(pixel - size_t(oy) * W) + k % 3 - 1;
        out[p] = plane && y >= 0 && y < H && x >= 0 && x < W ? plane[size_t(y) * W + x] : __float2half(0.0f);
    }
}

__global__ void bias_kernel(float* __restrict__ out, const half* __restrict__ bias, size_t hw, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        out[i] += __half2float(bias[i / hw]);
}

}  // namespace

void launch_wan_vae_input(const float* x, const half* gamma, const float* pixel_scale, half* out, int channels, size_t hw,
                          cudaStream_t stream) {
    const size_t count = size_t(channels) * hw;
    if (count) input_kernel<<<grid_for(count), kThreads, 0, stream>>>(x, gamma, pixel_scale, out, hw, count);
}

void launch_wan_vae_conv3(const half* const (&frames)[3], const half* weight, const half* bias, float* out, int in_channels,
                          int out_channels, int H, int W, bool accumulate, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    const size_t pixels = size_t(H) * W, K = size_t(in_channels) * 27;
    // Franjas de un múltiplo de 64 píxeles: filas alineadas para cuBLAS.
    size_t band = std::min(pixels, workspace_bytes / sizeof(half) / K);
    if (band < pixels) band = band / 64 * 64;
    if (band == 0) throw std::runtime_error("VAE de Wan 2.2: espacio de trabajo corto para la convolución");
    cublasHandle_t handle = cublas_handle_for_stream(stream);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    half* col = static_cast<half*>(workspace);
    for (size_t p0 = 0; p0 < pixels; p0 += band) {
        const size_t n = std::min(band, pixels - p0);
        const dim3 grid(unsigned(std::min<size_t>((n + kThreads - 1) / kThreads, 64)), unsigned(K));
        im2col3_kernel<<<grid, kThreads, 0, stream>>>(frames[0], frames[1], frames[2], col, in_channels, H, W, p0, n);
        // En columnas: (n × Co) = (n × K) · (K × Co). Entradas FP16, suma y salida FP32.
        if (!handle || cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), out_channels, int(K), &one, col, CUDA_R_16F, int(n), weight,
                                    CUDA_R_16F, int(K), &beta, out + p0, CUDA_R_32F, int(pixels), CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("VAE de Wan 2.2: cublasGemmEx");
    }
    const size_t count = size_t(out_channels) * pixels;
    bias_kernel<<<grid_for(count), kThreads, 0, stream>>>(out, bias, pixels, count);
}

}  // namespace kernels
}  // namespace helios
