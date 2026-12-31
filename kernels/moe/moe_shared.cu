// kernels/moe/moe_shared.cu
// Qwen3.5/3.6 y Qwen4 MoE: dense trae la salida del experto compartido y sale con
// expertos + sigmoide(puerta · x) · compartido. Un bloque por token.

#include "kernels_moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

// Con VEC lee de 8 en 8 (16 bytes) y reduce por warps. Antes, de uno en uno con 128 hilos y en árbol
// por memoria compartida: 8,9 µs por capa con el ancho de 2048 del Qwen4 (2026-12-10).
template <bool VEC>
__global__ void add_gated_shared_kernel(const half* __restrict__ input, const half* __restrict__ gate,
                                        const half* __restrict__ experts, half* __restrict__ dense, int H) {
    __shared__ float warp_sums[32];
    const half* x = input + size_t(blockIdx.x) * H;
    const half* e = experts + size_t(blockIdx.x) * H;
    half* d = dense + size_t(blockIdx.x) * H;
    float sum = 0.0f;
    if constexpr (VEC) {
        for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
            const float4 rx = *reinterpret_cast<const float4*>(x + c);
            const float4 rg = *reinterpret_cast<const float4*>(gate + c);
            const half2* hx = reinterpret_cast<const half2*>(&rx);
            const half2* hg = reinterpret_cast<const half2*>(&rg);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx = __half22float2(hx[j]), fg = __half22float2(hg[j]);
                sum += fx.x * fg.x + fx.y * fg.y;
            }
        }
    } else {
        for (int c = threadIdx.x; c < H; c += blockDim.x) sum += __half2float(x[c]) * __half2float(gate[c]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = (blockDim.x + 31) / 32;
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < warps; ++w) total += warp_sums[w];
    const float open = 1.0f / (1.0f + expf(-total));
    if constexpr (VEC) {
        for (int c = threadIdx.x * 8; c < H; c += blockDim.x * 8) {
            const float4 re = *reinterpret_cast<const float4*>(e + c);
            float4 rd = *reinterpret_cast<const float4*>(d + c);
            const half2* he = reinterpret_cast<const half2*>(&re);
            half2* hd = reinterpret_cast<half2*>(&rd);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fe = __half22float2(he[j]), fd = __half22float2(hd[j]);
                hd[j] = __floats2half2_rn(fe.x + open * fd.x, fe.y + open * fd.y);
            }
            *reinterpret_cast<float4*>(d + c) = rd;
        }
    } else {
        for (int c = threadIdx.x; c < H; c += blockDim.x) d[c] = __float2half(__half2float(e[c]) + open * __half2float(d[c]));
    }
}

}  // namespace

void launch_moe_add_gated_shared(const half* input, const half* gate, const half* experts, half* dense,
                                 int L, int H, cudaStream_t stream) {
    if (L <= 0 || H <= 0) throw std::invalid_argument("MoE experto compartido: dimensiones inválidas");
    const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    if (H % 8 == 0 && aligned(input) && aligned(gate) && aligned(experts) && aligned(dense)) {
        const int threads = H / 8 >= 256 ? 256 : (H / 8 + 31) / 32 * 32;
        add_gated_shared_kernel<true><<<L, threads, 0, stream>>>(input, gate, experts, dense, H);
    } else {
        add_gated_shared_kernel<false><<<L, 128, 0, stream>>>(input, gate, experts, dense, H);
    }
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("MoE experto compartido: fallo al lanzar");
}

}  // namespace kernels
}  // namespace helios
