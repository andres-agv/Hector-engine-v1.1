// kernels/moe/moe_route.cu
// Enrutadores de un warp por fila. El sigmoide con sesgo de corrección (Inkling 2, MiniCPM5): σ(logit) +
// sesgo elige los k expertos; sus pesos son las σ elegidas, normalizadas y multiplicadas por una escala.
// El softmax (Gemma 4, Qwen), hasta 256 expertos; con más va el de un hilo de moe.cu.

#include "kernels_moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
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
        // Sin ningún candidato (logits NaN no ganan ninguna comparación): un experto que
        // exista, como hace el de softmax. Con 0x7fffffff de índice los GEMV indexados leían
        // fuera de la matriz de expertos.
        if (best == 0x7fffffff) best = k;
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

// El enrutador softmax (Gemma 4, Qwen): un warp por fila en vez de un hilo. Softmax en FP32 sobre los
// logits menos su máximo; los k de mayor probabilidad, con el empate al id más bajo; sus pesos,
// renormalizados entre ellos y por la escala de cada experto. Un NaN no se elige: si no quedan k
// válidos, los puestos que faltan llevan el id del puesto y peso negativo, como el kernel de un hilo
// (los ids tienen que ser válidos: el decode calcula direcciones con ellos). Con 256 expertos y top-8
// el de un hilo tardaba 25,8 µs por capa (Qwen4 35B, 2026-12-10).
__global__ void route_softmax_kernel(const float* __restrict__ logits, const half* __restrict__ expert_scale,
                                     int32_t* __restrict__ indices, float* __restrict__ weights, int experts,
                                     int top_k) {
    constexpr int kPerLane = 8;          // hasta 256 expertos
    const float* row = logits + size_t(blockIdx.x) * experts;
    const int lane = threadIdx.x;
    float value[kPerLane];
    float top = -INFINITY;
    #pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        value[j] = e < experts ? row[e] : -INFINITY;
        top = fmaxf(top, value[j]);
    }
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, o));
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int e = lane + 32 * j;
        // Lo que no es un experto queda fuera con -1: cualquier probabilidad de verdad es >= 0.
        value[j] = e < experts ? expf(value[j] - top) : -1.0f;
        if (e < experts) sum += value[j];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    float kept = 0.0f, mine = 0.0f;
    int mine_id = 0;
    for (int k = 0; k < top_k; ++k) {
        float best = -1.0f;
        int best_id = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < kPerLane; ++j) {
            if (value[j] > best) { best = value[j]; best_id = lane + 32 * j; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffff, best, o);
            const int other_id = __shfl_xor_sync(0xffffffff, best_id, o);
            if (other > best || (other == best && other_id < best_id)) { best = other; best_id = other_id; }
        }
        if (best_id == 0x7fffffff) { best = -1.0f; best_id = k; }      // sin válidos: como el de un hilo
        else {
            #pragma unroll
            for (int j = 0; j < kPerLane; ++j) if (lane + 32 * j == best_id) value[j] = -1.0f;
        }
        kept += best / sum;
        if (lane == k) { mine = best; mine_id = best_id; }
    }
    if (lane < top_k) {
        indices[size_t(blockIdx.x) * top_k + lane] = mine_id;
        weights[size_t(blockIdx.x) * top_k + lane] = mine / sum / kept * __half2float(expert_scale[mine_id]);
    }
}

}  // namespace

void launch_moe_route_softmax(const float* logits, const half* expert_scale, int32_t* indices, float* weights, int rows,
                              int experts, int top_k, cudaStream_t stream) {
    if (experts > 256 || top_k > 32 || top_k > experts) throw std::invalid_argument("enrutador softmax: más de 256 expertos");
    if (rows <= 0) return;
    route_softmax_kernel<<<rows, 32, 0, stream>>>(logits, expert_scale, indices, weights, experts, top_k);
    check(cudaGetLastError(), "enrutador softmax");
}

void launch_moe_route_sigmoid(const float* logits, const float* bias, int32_t* indices, float* weights, int rows, int experts,
                              int top_k, float scale, cudaStream_t stream) {
    if (experts > 256 || top_k > experts) throw std::invalid_argument("enrutador sigmoide de más de 256 expertos");
    if (rows <= 0) return;
    route_kernel<<<rows, 32, 0, stream>>>(logits, bias, indices, weights, experts, top_k, scale);
    check(cudaGetLastError(), "enrutador");
}

}  // namespace kernels
}  // namespace helios
