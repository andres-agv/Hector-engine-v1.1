// El indexador QSA del Qwen4 (Qwen4MoeTextQSAIndexer de transformers): en cada capa de atención
// elige, para cada consulta, los `budget` tokens que mira, en grupos de `ratio` consecutivos.
//
// - qsa_index: la consulta del indexador (H cabezas de D, norma y rotación con la posición de su
//   fila) a FP32, y su clave de un token tal cual, a la caché del indexador de la sesión, con las
//   posiciones de la fila en tres ejes.
// - qsa_compress: cada grupo que se completa en el paso: media de sus claves, norma y rotación con
//   la posición del primero de sus tokens.
// - qsa_select: por fila, la puntuación de cada grupo completo, Σ_cabezas relu(q·k) / √D, y los
//   budget / ratio mejores. Deja una máscara por fila: [G, bits de los grupos elegidos], con G el
//   número de grupos completos, o G = 0 si se eligen todos (G ≤ budget / ratio). Los tokens del
//   grupo sin completar (el de la propia consulta) se miran siempre.
//
// La atención (attention_prefill_gemm.cu y attention_flash_decode.cu) lee la máscara.
#include "kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

constexpr int kSelectThreads = 256;

__device__ __forceinline__ float qsa_block_sum(float v, float* scratch) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int w = 0; w < int(blockDim.x + 31) / 32; ++w) r += scratch[w];
    return r;
}

// La rotación de la atención del modelo (qk_norm_rope_kernel en rope.cu): los `rot` primeros
// valores en pares (i, i + rot/2), con el eje i % 3 de la posición por debajo de axes3_limit.
__device__ __forceinline__ void qsa_rope(float* v, int dim, int rot, const int* pos3, float theta, float scaling,
                                         int axes3_limit) {
    const int half_rot = rot / 2;
    __syncthreads();
    float a = 0.0f, b = 0.0f;
    const int i = threadIdx.x;
    if (i < half_rot) {
        const float freq = 1.0f / powf(theta, float(2 * i) / float(rot));
        const float at = float(pos3[i < axes3_limit ? i % 3 : 0]) / scaling;
        const float c = cosf(at * freq), s = sinf(at * freq);
        a = v[i] * c - v[i + half_rot] * s;
        b = v[i] * s + v[i + half_rot] * c;
    }
    __syncthreads();
    if (i < half_rot) { v[i] = a; v[i + half_rot] = b; }
    __syncthreads();
    (void)dim;
}

__global__ void qsa_index_kernel(const half* __restrict__ qk, const half* __restrict__ q_norm, float* __restrict__ q_out,
                                 half* __restrict__ k_raw, int* __restrict__ pos_table, int heads, int dim, int rot,
                                 int pos0, const int32_t* __restrict__ d_pos, const int32_t* __restrict__ positions3,
                                 int axes3_limit, float theta, float scaling, float eps) {
    extern __shared__ float s_v[];
    __shared__ float scratch[32];
    __shared__ int pos3[3];
    const int row = blockIdx.x / (heads + 1), head = blockIdx.x % (heads + 1), d = threadIdx.x;
    const int p = (d_pos ? *d_pos : pos0) + row;
    if (d < 3) pos3[d] = positions3 ? positions3[row * 3 + d] : p;
    const half* in = qk + (size_t(row) * (heads + 1) + head) * dim;
    if (head == heads) {   // la clave del token, tal cual, y sus posiciones
        if (d < dim) k_raw[size_t(p) * dim + d] = in[d];
        __syncthreads();
        if (d < 3) pos_table[size_t(p) * 3 + d] = pos3[d];
        return;
    }
    const float x = d < dim ? __half2float(in[d]) : 0.0f;
    const float inv = rsqrtf(qsa_block_sum(x * x, scratch) / float(dim) + eps);
    if (d < dim) s_v[d] = x * inv * __half2float(q_norm[d]);
    qsa_rope(s_v, dim, rot, pos3, theta, scaling, axes3_limit);
    if (d < dim) q_out[(size_t(row) * heads + head) * dim + d] = s_v[d];
}

__global__ void qsa_compress_kernel(const half* __restrict__ k_raw, const int* __restrict__ pos_table,
                                    const half* __restrict__ k_norm, float* __restrict__ c_out, int dim, int rot,
                                    int ratio, int pos0, const int32_t* __restrict__ d_pos, int rows,
                                    int axes3_limit, float theta, float scaling, float eps) {
    extern __shared__ float s_v[];
    __shared__ float scratch[32];
    const int start = d_pos ? *d_pos : pos0;
    const int g = start / ratio + blockIdx.x;
    if ((g + 1) * ratio > start + rows) return;   // el grupo no se completa en este paso
    const int d = threadIdx.x;
    float mean = 0.0f;
    if (d < dim) {
        for (int t = 0; t < ratio; ++t) mean += __half2float(k_raw[(size_t(g) * ratio + t) * dim + d]);
        mean /= float(ratio);
    }
    const float inv = rsqrtf(qsa_block_sum(mean * mean, scratch) / float(dim) + eps);
    if (d < dim) s_v[d] = mean * inv * __half2float(k_norm[d]);
    qsa_rope(s_v, dim, rot, pos_table + size_t(g) * ratio * 3, theta, scaling, axes3_limit);
    if (d < dim) c_out[size_t(g) * dim + d] = s_v[d];
}

// Las puntuaciones de una tanda de filas: un warp por grupo (los valores de su clave, seguidos entre
// los hilos) y los bloques de cada fila repartidos por todos sus grupos completos.
__global__ __launch_bounds__(kSelectThreads) void qsa_score_kernel(
    const float* __restrict__ q, const float* __restrict__ c, float* __restrict__ scores, int heads, int dim,
    int ratio, int keep, int pos0, const int32_t* __restrict__ d_pos, int row0, int score_ld) {
    extern __shared__ float s_q[];   // [heads × dim]
    const int row = row0 + blockIdx.y;
    const int G = ((d_pos ? *d_pos : pos0) + row + 1) / ratio;
    if (G <= keep) return;
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) s_q[i] = q[size_t(row) * heads * dim + i];
    __syncthreads();
    const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float inv = rsqrtf(float(dim));
    float* sc = scores + size_t(blockIdx.y) * score_ld;
    for (int g = blockIdx.x * warps + warp; g < G; g += gridDim.x * warps) {
        const float* k = c + size_t(g) * dim;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (int i = lane; i < dim; i += 32) dot = fmaf(s_q[h * dim + i], k[i], dot);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0) sc[g] = total * inv;
    }
}

// Una fila por bloque, con sus puntuaciones ya hechas. Son ≥ 0, así que sus bits ordenan igual que su
// valor: el umbral (la puntuación del grupo número `keep`) sale por bisección sobre los bits. Los empates
// en el umbral se reparten por orden de grupo.
__global__ __launch_bounds__(kSelectThreads) void qsa_pick_kernel(
    const float* __restrict__ scores, uint32_t* __restrict__ mask, int ratio, int keep, int words, int pos0,
    const int32_t* __restrict__ d_pos, int row0, int score_ld) {
    __shared__ float scratch[32];
    __shared__ int s_flags[kSelectThreads];
    const int row = row0 + blockIdx.x;
    const int G = ((d_pos ? *d_pos : pos0) + row + 1) / ratio;
    uint32_t* out = mask + size_t(row) * words;
    if (G <= keep) {
        if (threadIdx.x == 0) out[0] = 0;
        return;
    }
    for (int w = threadIdx.x; w < (G + 31) / 32; w += blockDim.x) out[1 + w] = 0;
    __syncthreads();
    const float* sc = scores + size_t(blockIdx.x) * score_ld;
    const auto count_at_least = [&](uint32_t t) {
        float n = 0.0f;
        for (int g = threadIdx.x; g < G; g += blockDim.x) n += __float_as_uint(sc[g]) >= t ? 1.0f : 0.0f;
        return int(qsa_block_sum(n, scratch) + 0.5f);
    };
    // El mayor t con al menos `keep` puntuaciones ≥ t.
    uint32_t lo = 0, hi = 0x7f800000u;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo + 1) / 2;
        if (count_at_least(mid) >= keep) lo = mid; else hi = mid - 1;
    }
    const uint32_t t = lo;
    const int above = t == 0xffffffffu ? 0 : count_at_least(t + 1);
    const int ties = keep - above;   // cuántos de los iguales al umbral entran
    int taken = 0;                   // iguales ya tomados en los trozos anteriores
    for (int base = 0; base < G; base += blockDim.x) {
        const int g = base + threadIdx.x;
        const uint32_t bits = g < G ? __float_as_uint(sc[g]) : 0u;
        const bool equal = g < G && bits == t;
        s_flags[threadIdx.x] = equal ? 1 : 0;
        __syncthreads();
        int before = 0;
        for (int i = 0; i < int(threadIdx.x); ++i) before += s_flags[i];
        const bool chosen = g < G && (bits > t || (equal && taken + before < ties));
        if (chosen) atomicOr(&out[1 + g / 32], 1u << (g % 32));
        __syncthreads();
        int sum = 0;
        for (int i = 0; i < int(blockDim.x); ++i) sum += s_flags[i];
        taken += sum;
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = uint32_t(G);
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("QSA, ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void launch_qsa_index(const half* qk, const half* q_norm, float* q_out, half* k_raw, int* pos_table, int rows,
                      int heads, int dim, int rot, int pos0, const int32_t* d_pos, const int32_t* positions3,
                      int axes3_limit, float theta, float scaling, float eps, cudaStream_t stream) {
    if (dim > 1024 || dim < 3 || rot > dim) throw std::invalid_argument("QSA: cabeza del indexador no admitida");
    if (rows <= 0) return;
    const int threads = (dim + 31) / 32 * 32;
    qsa_index_kernel<<<rows * (heads + 1), threads, dim * sizeof(float), stream>>>(
        qk, q_norm, q_out, k_raw, pos_table, heads, dim, rot, pos0, d_pos, positions3, axes3_limit, theta, scaling, eps);
    check(cudaGetLastError(), "indexador");
}

void launch_qsa_compress(const half* k_raw, const int* pos_table, const half* k_norm, float* c_out, int dim, int rot,
                         int ratio, int pos0, const int32_t* d_pos, int rows, int axes3_limit, float theta,
                         float scaling, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    const int threads = (dim + 31) / 32 * 32;
    qsa_compress_kernel<<<rows / ratio + 1, threads, dim * sizeof(float), stream>>>(
        k_raw, pos_table, k_norm, c_out, dim, rot, ratio, pos0, d_pos, rows, axes3_limit, theta, scaling, eps);
    check(cudaGetLastError(), "compresión");
}

void launch_qsa_select(const float* q, const float* c, float* scores, int score_rows, int score_ld, uint32_t* mask,
                       int rows, int heads, int dim, int ratio, int keep, int words, int pos0, const int32_t* d_pos,
                       cudaStream_t stream) {
    if (rows <= 0) return;
    const size_t shared = size_t(heads) * dim * sizeof(float);
    // Bloques por fila: los grupos que puede llegar a tener, de 8 en 8, hasta 64 (el número real se
    // lee de la GPU: el decode va en CUDA Graph).
    const int warps = kSelectThreads / 32;
    const int chunks = std::max(1, std::min(64, (score_ld + warps - 1) / warps));
    for (int row0 = 0; row0 < rows; row0 += score_rows) {
        const int n = std::min(score_rows, rows - row0);
        qsa_score_kernel<<<dim3(chunks, n), kSelectThreads, shared, stream>>>(q, c, scores, heads, dim, ratio, keep,
                                                                              pos0, d_pos, row0, score_ld);
        qsa_pick_kernel<<<n, kSelectThreads, 0, stream>>>(scores, mask, ratio, keep, words, pos0, d_pos, row0, score_ld);
    }
    check(cudaGetLastError(), "selección");
}

}  // namespace kernels
}  // namespace helios
