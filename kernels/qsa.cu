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
//   grupo sin completar (el de la propia consulta) se miran siempre. En el decode deja además la
//   lista de los elegidos en orden, [G, n, grupos…], con n = 0 si se eligen todos.
//
// La atención del prefill (attention_prefill_gemm.cu) lee la máscara; el flash decode, la lista, y
// así solo lee las claves elegidas, no todo el contexto.
#include "kernels.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

constexpr int kSelectThreads = 1024;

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

// El umbral de una fila: los bits de la puntuación número `keep` por orden (son ≥ 0, así que sus bits
// ordenan igual que su valor), de 8 en 8 bits desde arriba (radix). Cada pasada cuenta, entre los que
// comparten los bits ya fijados, cuántos hay de cada valor del byte siguiente; cada warp en su
// histograma y una sola escritura por valor distinto del warp. En *ties, cuántos de los iguales al
// umbral entran. Una bisección de 31 pasadas tardaba de 2,5 a 3 veces más (test_qsa_kernels bench, de 4k
// a 32k grupos: 126 frente a 50 µs de media en la 2080 Ti, 77 frente a 24 en la 4070 Ti).
__device__ uint32_t qsa_threshold(const float* __restrict__ sc, int G, int keep, int* ties) {
    __shared__ int s_hist[kSelectThreads / 32][256];
    __shared__ int s_total[256];
    __shared__ int s_found[2];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Cada warp, un tramo seguido de 32 en 32 grupos, el mismo que en qsa_pick_kernel.
    const int nwords = (G + 31) / 32, per = (nwords + kSelectThreads / 32 - 1) / (kSelectThreads / 32);
    const int w0 = min(nwords, warp * per), w1 = min(nwords, w0 + per);
    uint32_t t = 0;
    int want = keep;   // cuántos faltan de los que comparten los bits ya fijados
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t fixed = shift == 24 ? 0u : ~0u << (shift + 8);
        for (int i = threadIdx.x; i < 256; i += blockDim.x)
            for (int w = 0; w < kSelectThreads / 32; ++w) s_hist[w][i] = 0;
        __syncthreads();
        #pragma unroll 4
        for (int g = w0 * 32 + lane; g < w1 * 32; g += 32) {
            const uint32_t bits = g < G ? __float_as_uint(sc[g]) : 0u;
            const uint32_t digit = (bits >> shift) & 255u;
            const bool in = g < G && (bits & fixed) == t;
            const uint32_t peers = __match_any_sync(0xffffffffu, in ? digit : 0xffffffffu);
            if (in && lane == __ffs(peers) - 1) s_hist[warp][digit] += __popc(peers);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            int sum = 0;
            for (int w = 0; w < kSelectThreads / 32; ++w) sum += s_hist[w][i];
            s_total[i] = sum;
        }
        __syncthreads();
        if (warp == 0) {
            // Cada hilo, 8 valores desde arriba; el que cruza `want` busca entre los suyos.
            int mine = 0;
            for (int j = 0; j < 8; ++j) mine += s_total[255 - 8 * lane - j];
            int upto = mine;
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, upto, o);
                if (lane >= o) upto += v;
            }
            int above = upto - mine;
            if (above < want && want <= upto) {
                for (int j = 0; j < 8; ++j) {
                    const int b = 255 - 8 * lane - j;
                    if (above + s_total[b] >= want) { s_found[0] = b; s_found[1] = want - above; break; }
                    above += s_total[b];
                }
            }
        }
        __syncthreads();
        t |= uint32_t(s_found[0]) << shift;
        want = s_found[1];
    }
    *ties = want;
    return t;
}

// Una fila por bloque, con sus puntuaciones ya hechas: los `keep` mejores, con los empates en el umbral
// por orden de grupo. Con `list` (una sola fila) deja también los elegidos en orden.
__global__ __launch_bounds__(kSelectThreads) void qsa_pick_kernel(
    const float* __restrict__ scores, uint32_t* __restrict__ mask, int* __restrict__ list, int ratio, int keep,
    int words, int pos0, const int32_t* __restrict__ d_pos, int row0, int score_ld) {
    __shared__ int s_counts[2][kSelectThreads / 32];
    const int row = row0 + blockIdx.x;
    const int G = ((d_pos ? *d_pos : pos0) + row + 1) / ratio;
    uint32_t* out = mask + size_t(row) * words;
    if (G <= keep) {
        if (threadIdx.x == 0) out[0] = 0;
        if (list && threadIdx.x == 0) list[0] = list[1] = 0;
        return;
    }
    const float* sc = scores + size_t(blockIdx.x) * score_ld;
    int ties;                        // cuántos de los iguales al umbral entran
    const uint32_t t = qsa_threshold(sc, G, keep, &ties);
    // Cada warp lleva un tramo seguido de palabras de la máscara (32 grupos cada una). Primero cuenta
    // sus mayores e iguales al umbral; con lo que traen los tramos anteriores sabe cuántos iguales le
    // tocan y dónde empiezan sus elegidos en la lista, y escribe su tramo sin esperar a los demás.
    const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t before_lane = (1u << lane) - 1u;
    const int nwords = (G + 31) / 32, per = (nwords + warps - 1) / warps;
    const int w0 = min(nwords, warp * per), w1 = min(nwords, w0 + per);
    const auto bits_at = [&](int w) { return w * 32 + lane < G ? __float_as_uint(sc[w * 32 + lane]) : 0u; };
    int above = 0, equal = 0;
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = bits_at(w);
        above += __popc(__ballot_sync(0xffffffffu, bits > t));
        equal += __popc(__ballot_sync(0xffffffffu, w * 32 + lane < G && bits == t));
    }
    if (lane == 0) { s_counts[0][warp] = above; s_counts[1][warp] = equal; }
    __syncthreads();
    int taken = 0, listed = 0;       // iguales y elegidos de los tramos anteriores
    for (int v = 0; v < warp; ++v) {
        listed += s_counts[0][v] + min(max(ties - taken, 0), s_counts[1][v]);
        taken += s_counts[1][v];
    }
    for (int w = w0; w < w1; ++w) {
        const uint32_t bits = bits_at(w);
        const uint32_t equals = __ballot_sync(0xffffffffu, w * 32 + lane < G && bits == t);
        const bool tie = (equals >> lane) & 1u;
        const bool chosen = bits > t || (tie && taken + __popc(equals & before_lane) < ties);
        const uint32_t word = __ballot_sync(0xffffffffu, chosen);
        if (lane == 0) out[1 + w] = word;
        if (list && chosen) list[2 + listed + __popc(word & before_lane)] = w * 32 + lane;
        taken += __popc(equals);
        listed += __popc(word);
    }
    if (threadIdx.x == 0) out[0] = uint32_t(G);
    if (list && threadIdx.x == 0) { list[0] = G; list[1] = keep; }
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
                       int* list, int rows, int heads, int dim, int ratio, int keep, int words, int pos0,
                       const int32_t* d_pos, cudaStream_t stream) {
    if (list && rows != 1) throw std::invalid_argument("QSA: la lista de elegidos es solo del decode (una fila)");
    if (rows <= 0) return;
    const size_t shared = size_t(heads) * dim * sizeof(float);
    // Bloques por fila: los grupos que puede llegar a tener, de 32 en 32 (un warp por grupo), hasta 64 (el
    // número real se lee de la GPU: el decode va en CUDA Graph). Más de 64 no gana en la 2080 Ti.
    const int warps = kSelectThreads / 32;
    const int chunks = std::max(1, std::min(64, (score_ld + warps - 1) / warps));
    for (int row0 = 0; row0 < rows; row0 += score_rows) {
        const int n = std::min(score_rows, rows - row0);
        qsa_score_kernel<<<dim3(chunks, n), kSelectThreads, shared, stream>>>(q, c, scores, heads, dim, ratio, keep,
                                                                              pos0, d_pos, row0, score_ld);
        qsa_pick_kernel<<<n, kSelectThreads, 0, stream>>>(scores, mask, list, ratio, keep, words, pos0, d_pos, row0,
                                                           score_ld);
    }
    check(cudaGetLastError(), "selección");
}

}  // namespace kernels
}  // namespace helios
