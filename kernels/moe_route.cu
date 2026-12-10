// kernels/moe_route.cu
// El enrutador sigmoide con sesgo de corrección (Inkling 2, MiniCPM5): σ(logit) + sesgo elige los k
// expertos; sus pesos son las σ elegidas, normalizadas y multiplicadas por una escala.

#include "kernels_moe.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA (") + what + "): " + cudaGetErrorString(e));
}

// Enrutador: σ(logit) + sesgo elige los k; los pesos son las σ elegidas, normalizadas y por `scale`.
// Un warp por fila: cada hilo calcula una vez las σ de sus expertos (e = hilo + 32·j) y cada una de
// las k vueltas es un máximo del warp. Los empates van al índice más bajo.
__global__ void route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ indices,
                             float* __restrict__ weights, int experts, int top_k, float scale) {
    constexpr int kPerLane = 8;          // hasta 256 expertos
    const float* row = logits + size_t(blockIdx.x) * experts;
    const int lane = threadIdx.x;
    float sig[kPerLane], score[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        sig[j] = e < experts ? 1.0f / (1.0f + expf(-row[e])) : 0.0f;
        score[j] = e < experts ? sig[j] + bias[e] : -INFINITY;
    }
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_score = -INFINITY;
        int best = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            if (score[j] > best_score) { best_score = score[j]; best = lane + 32 * j; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float other_score = __shfl_xor_sync(0xffffffff, best_score, o);
            const int other = __shfl_xor_sync(0xffffffff, best, o);
            if (other_score > best_score || (other_score == best_score && other < best)) { best_score = other_score; best = other; }
        }
        float w = 0.0f;
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            if (lane + 32 * j == best) { w = sig[j]; score[j] = -INFINITY; }
        }
        w = __shfl_sync(0xffffffff, w, best % 32);
        if (lane == 0) indices[size_t(blockIdx.x) * top_k + k] = best;
        if (lane == k % 32) weights[size_t(blockIdx.x) * top_k + k] = w;
        sum += w;
    }
    __syncwarp();
    for (int k = lane; k < top_k; k += 32) weights[size_t(blockIdx.x) * top_k + k] *= scale / (sum + 1e-20f);
}

}  // namespace

void launch_moe_route_sigmoid(const float* logits, const float* bias, int32_t* indices, float* weights, int rows, int experts,
                              int top_k, float scale, cudaStream_t stream) {
    if (experts > 256 || top_k > experts) throw std::invalid_argument("enrutador sigmoide de más de 256 expertos");
    if (rows <= 0) return;
    route_kernel<<<rows, 32, 0, stream>>>(logits, bias, indices, weights, experts, top_k, scale);
    check(cudaGetLastError(), "enrutador");
}

}  // namespace kernels
}  // namespace helios
