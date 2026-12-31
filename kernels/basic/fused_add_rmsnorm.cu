// kernels/basic/fused_add_rmsnorm.cu
// ============================================================================
// FUSED ADD + RMSNORM
// ============================================================================
//
// Fuses the pattern:
//   residual = a + b           (elementwise add)
//   normed = rmsnorm(residual) (normalize + weight)
//
// into a single kernel that:
//   1. Computes a + b
//   2. Stores result to residual output (needed for next residual connection)
//   3. Computes rmsnorm of the sum (reuses values from step 1 in registers)
//   4. Stores normalized result
//
// Saves: 1 kernel launch + 1 global memory round-trip of residual
//
// Called 64 times per forward pass (32 layers × 2: post-attn and post-mlp)
//

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace helios {
namespace kernels {

// La suma redondeada a FP16 es el residuo y es lo que se normaliza (como antes); la suma de cuadrados
// va en FP32 sin redondear. Con VEC cada hilo lee de 8 en 8 (16 bytes) y la reducción va por warps:
// antes, de uno en uno y en árbol por memoria compartida, tardaba 4,1 µs con 2048 valores (MiniCPM5,
// 2026-12-10).
template <bool VEC>
__global__ void fused_add_rmsnorm_kernel(
    const half* __restrict__ a,          // [batch, dim]
    const half* __restrict__ b,          // [batch, dim]
    const half* __restrict__ weight,     // [dim]
    half* __restrict__ residual_out,     // [batch, dim] = a + b
    half* __restrict__ normed_out,       // [batch, dim] = rmsnorm(a + b)
    int batch_size,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;
    __shared__ float warp_sums[32];
    const half* row_a = a + size_t(row) * dim;
    const half* row_b = b + size_t(row) * dim;
    half* row_res = residual_out + size_t(row) * dim;
    half* row_norm = normed_out + size_t(row) * dim;

    float sum_sq = 0.0f;
    if constexpr (VEC) {
        for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
            const float4 ra = *reinterpret_cast<const float4*>(row_a + i);
            const float4 rb = *reinterpret_cast<const float4*>(row_b + i);
            const half2* ha = reinterpret_cast<const half2*>(&ra);
            const half2* hb = reinterpret_cast<const half2*>(&rb);
            float4 out;
            half2* ho = reinterpret_cast<half2*>(&out);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __half22float2(ha[j]), fb = __half22float2(hb[j]);
                const float s0 = fa.x + fb.x, s1 = fa.y + fb.y;
                ho[j] = __floats2half2_rn(s0, s1);
                sum_sq += s0 * s0 + s1 * s1;
            }
            *reinterpret_cast<float4*>(row_res + i) = out;
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float sum = __half2float(row_a[i]) + __half2float(row_b[i]);
            row_res[i] = __float2half(sum);
            sum_sq += sum * sum;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = (blockDim.x + 31) / 32;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < warps; ++w) total += warp_sums[w];
    const float rms_inv = rsqrtf(total / float(dim) + eps);

    // Pass 2: the residual just written (L1 hit), normalized and weighted.
    if constexpr (VEC) {
        for (int i = threadIdx.x * 8; i < dim; i += blockDim.x * 8) {
            const float4 rr = *reinterpret_cast<const float4*>(row_res + i);
            const float4 rw = *reinterpret_cast<const float4*>(weight + i);
            const half2* hr = reinterpret_cast<const half2*>(&rr);
            const half2* hw = reinterpret_cast<const half2*>(&rw);
            float4 out;
            half2* ho = reinterpret_cast<half2*>(&out);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fr = __half22float2(hr[j]), fw = __half22float2(hw[j]);
                ho[j] = __floats2half2_rn(fr.x * rms_inv * fw.x, fr.y * rms_inv * fw.y);
            }
            *reinterpret_cast<float4*>(row_norm + i) = out;
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            row_norm[i] = __float2half(__half2float(row_res[i]) * rms_inv * __half2float(weight[i]));
        }
    }
}

void launch_fused_add_rmsnorm_fp16(
    const half* a,
    const half* b,
    const half* weight,
    half* residual_out,
    half* normed_out,
    int batch_size,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (batch_size == 0 || dim == 0) return;
    const auto aligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    const bool vec = dim % 8 == 0 && aligned(a) && aligned(b) && aligned(weight) && aligned(residual_out) &&
                     aligned(normed_out);
    if (vec) {
        const int block_size = std::max(32, std::min(256, (dim / 8 + 31) / 32 * 32));
        fused_add_rmsnorm_kernel<true><<<batch_size, block_size, 0, stream>>>(
            a, b, weight, residual_out, normed_out, batch_size, dim, eps);
    } else {
        const int block_size = std::max(32, std::min(256, dim));
        fused_add_rmsnorm_kernel<false><<<batch_size, block_size, 0, stream>>>(
            a, b, weight, residual_out, normed_out, batch_size, dim, eps);
    }
}

} // namespace kernels
} // namespace helios
