// kernels/models/glimmer_draft.cu
// Lo propio del borrador DFlash-2 de Muse Glimmer 1.5 (src/glimmer/glimmer_draft.hpp): la convolución que mezcla cada
// puesto del bloque con el anterior, los 16 mejores de cada puesto y el recorrido que elige entre ellos.

#include "kernels_glimmer.hpp"

#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

__global__ void capture_kernel(const float* __restrict__ x, half* __restrict__ out, int width, int out_width) {
    const float* row = x + size_t(blockIdx.x) * width;
    half* to = out + size_t(blockIdx.x) * out_width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) to[c] = __float2half_rn(row[c]);
}

__global__ void widen_kernel(const half* __restrict__ x, float* __restrict__ out, int width) {
    const size_t at = size_t(blockIdx.x) * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) out[at + c] = __half2float(x[at + c]);
}

// Un bloque por puesto. El coeficiente de cada canal y toma es el fijo más el de su grupo, que depende del puesto.
__global__ void conv_kernel(const half* __restrict__ x, const half* __restrict__ delta, const half* __restrict__ base, half* __restrict__ out,
                            float* __restrict__ residual, int width, int taps, int group, int delta_width) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float y = 0.0f;
        for (int tap = 0; tap < taps && tap <= t; tap++) {
            const float k = __half2float(base[size_t(tap) * width + c]) + __half2float(delta[size_t(t) * delta_width + tap * (width / group) + c / group]);
            y += k * __half2float(x[size_t(t - tap) * width + c]);
        }
        const size_t at = size_t(t) * width + c;
        if (residual) residual[at] += y; else out[at] = __float2half_rn(y);
    }
}

// Ordena como el valor y, a igual valor, primero el id menor. 0 queda por debajo de cualquiera.
__device__ __forceinline__ unsigned long long rank_key(uint32_t bits, int id) {
    const uint32_t order = (bits & 0x8000u) ? 0xFFFFu - bits : bits | 0x8000u;
    return ((unsigned long long)(order + 1u) << 32) | uint32_t(~id);
}

constexpr int TOP_THREADS = 1024, TOP_WARPS = TOP_THREADS / 32;

__device__ __forceinline__ unsigned long long larger(unsigned long long a, unsigned long long b) { return a > b ? a : b; }

// Un bloque por fila. Cada hilo guarda el mejor de su tramo; tras elegir el mayor de todos, solo su dueño busca el siguiente.
__global__ void topk_kernel(const half* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ values, int vocab, int k) {
    __shared__ unsigned long long best_of[TOP_WARPS];
    const uint4* row = reinterpret_cast<const uint4*>(logits + size_t(blockIdx.x) * vocab);
    const int groups = vocab / 8, each = (groups + TOP_THREADS - 1) / TOP_THREADS;
    const int first = threadIdx.x * each, last = min(first + each, groups);
    const auto scan = [&](unsigned long long below) {
        unsigned long long best = 0;
        for (int g = first; g < last; g++) {
            const uint4 v = row[g];
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            for (int i = 0; i < 8; i++) {
                const unsigned long long key = rank_key((words[i >> 1] >> (16 * (i & 1))) & 0xFFFFu, g * 8 + i);
                if (key < below) best = larger(best, key);
            }
        }
        return best;
    };
    unsigned long long mine = scan(~0ull);
    for (int n = 0; n < k; n++) {
        unsigned long long top = mine;
        for (int o = 16; o > 0; o >>= 1) top = larger(top, __shfl_xor_sync(0xFFFFFFFF, top, o));
        if ((threadIdx.x & 31) == 0) best_of[threadIdx.x >> 5] = top;
        __syncthreads();
        top = best_of[threadIdx.x & 31];
        for (int o = 16; o > 0; o >>= 1) top = larger(top, __shfl_xor_sync(0xFFFFFFFF, top, o));
        __syncthreads();
        if (mine == top) {
            const int id = int(~uint32_t(top));
            ids[blockIdx.x * k + n] = id;
            values[blockIdx.x * k + n] = __half2float(logits[size_t(blockIdx.x) * vocab + id]);
            mine = scan(top);
        }
    }
}

constexpr int SELECT_WARPS = 8, SELECT_MAX = 64;

// nota = logit + Σ_r antes[anterior] · estado[puesto] · después[candidato]: el elegido de un puesto es el anterior del siguiente.
__global__ void select_kernel(const int32_t* __restrict__ anchor, const int32_t* __restrict__ ids, const float* __restrict__ values,
                              const half* __restrict__ state, const half* __restrict__ before, const half* __restrict__ after,
                              int32_t* __restrict__ out, int rows, int k, int rank) {
    __shared__ float score[SELECT_MAX];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int previous = anchor[0];
    for (int t = 0; t < rows; t++) {
        for (int c = warp; c < k; c += SELECT_WARPS) {
            const int id = ids[t * k + c];
            float sum = 0.0f;
            for (int r = lane; r < rank; r += 32)
                sum += __half2float(before[size_t(previous) * rank + r]) * __half2float(state[t * rank + r]) * __half2float(after[size_t(id) * rank + r]);
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
            if (lane == 0) score[c] = values[t * k + c] + sum;
        }
        __syncthreads();
        int best = 0;
        for (int c = 1; c < k; c++) if (score[c] > score[best]) best = c;
        previous = ids[t * k + best];
        if (threadIdx.x == 0) out[t] = previous;
        __syncthreads();
    }
}

}  // namespace

void launch_glimmer_capture(const float* x, half* out, int rows, int width, int out_width, cudaStream_t stream) {
    capture_kernel<<<rows, 256, 0, stream>>>(x, out, width, out_width);
}

void launch_draft_widen(const half* x, float* out, int rows, int width, cudaStream_t stream) {
    widen_kernel<<<rows, 256, 0, stream>>>(x, out, width);
}

void launch_draft_conv(const half* x, const half* delta, const half* base, half* out, float* residual, int rows, int width, int taps,
                       int group, int delta_width, cudaStream_t stream) {
    conv_kernel<<<rows, 256, 0, stream>>>(x, delta, base, out, residual, width, taps, group, delta_width);
}

void launch_draft_topk(const half* logits, int32_t* ids, float* values, int rows, int vocab, int k, cudaStream_t stream) {
    if (vocab % 8 || k > vocab / 8) throw std::runtime_error("DRAFT_TOPK: el vocabulario tiene que ser múltiplo de 8");
    topk_kernel<<<rows, TOP_THREADS, 0, stream>>>(logits, ids, values, vocab, k);
}

void launch_draft_select(const int32_t* anchor, const int32_t* ids, const float* values, const half* state, const half* before,
                         const half* after, int32_t* out, int rows, int k, int rank, cudaStream_t stream) {
    if (k > SELECT_MAX) throw std::runtime_error("DRAFT_SELECT: demasiados candidatos");
    select_kernel<<<1, SELECT_WARPS * 32, 0, stream>>>(anchor, ids, values, state, before, after, out, rows, k, rank);
}

}  // namespace kernels
}  // namespace helios
