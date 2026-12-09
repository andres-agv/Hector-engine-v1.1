// kernels/inkling2.cu
// Las piezas propias de Inkling 2 (modeling_inkling2_loop.py de transformers): residuo por atención
// de bloques, convoluciones cortas con estado, normas por cabeza (recorte L2, escala logarítmica),
// atención sin RoPE con sesgo relativo por tabla y sumidero, compuertas de mensajes, enrutador
// sigmoide y sumas en FP32. El residuo va en FP32 todo el camino; lo que entra a una GEMM, en FP16.

#include "kernels_inkling2.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("Inkling 2: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float load(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float load(const half* p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ void store(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void store(half* p, size_t i, float v) { p[i] = __float2half(v); }

__device__ __forceinline__ float block_sum(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = threadIdx.x < (blockDim.x + 31) / 32 ? shared[threadIdx.x] : 0.0f;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float block_max(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = threadIdx.x < (blockDim.x + 31) / 32 ? shared[threadIdx.x] : -INFINITY;
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

// RMSNorm de una fila por bloque; con peso (weight) o sin él.
template <typename In, typename Out>
__global__ void rmsnorm_kernel(const In* __restrict__ x, const half* __restrict__ weight, Out* __restrict__ out, int width,
                               float eps) {
    __shared__ float shared[32];
    const In* row = x + size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float v = load(row, c); sum += v * v; }
    const float inv = rsqrtf(block_sum(sum, shared) / width + eps);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float w = weight ? __half2float(weight[c]) : 1.0f;
        store(out, size_t(blockIdx.x) * width + c, load(row, c) * inv * w);
    }
}

// Una fila por bloque: atención de una consulta sobre [estados..., actual], todos con RMSNorm sin
// peso; la salida es la mezcla de los normalizados. Las sumas de cuadrados y los productos con la
// consulta de todos los estados se reducen a la vez (el mismo árbol que block_sum, valor a valor).
__global__ void block_res_kernel(InklingStates states, const float* __restrict__ current, const float* __restrict__ query,
                                 float* __restrict__ out, int width, float eps) {
    constexpr int kMax = kInklingMaxStates + 1;
    __shared__ float partial[kThreads / 32][2 * kMax];
    __shared__ float inv[kMax], logit[kMax];
    const size_t at = size_t(blockIdx.x) * width;
    const int n = states.count + 1;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    float sq[kMax], dot[kMax];
#pragma unroll
    for (int s = 0; s < kMax; ++s) { sq[s] = 0.0f; dot[s] = 0.0f; }
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float qc = query[c];
#pragma unroll
        for (int s = 0; s < kMax; ++s) {
            if (s >= n) break;
            const float v = (s < states.count ? states.ptr[s] : current)[at + c];
            sq[s] += v * v;
            dot[s] += v * qc;
        }
    }
#pragma unroll
    for (int s = 0; s < kMax; ++s) {
        if (s >= n) break;
        for (int o = 16; o > 0; o >>= 1) {
            sq[s] += __shfl_xor_sync(0xffffffff, sq[s], o);
            dot[s] += __shfl_xor_sync(0xffffffff, dot[s], o);
        }
        if (lane == 0) { partial[warp][2 * s] = sq[s]; partial[warp][2 * s + 1] = dot[s]; }
    }
    __syncthreads();
    if (warp == 0) {
        const int warps = (blockDim.x + 31) / 32;
        for (int s = 0; s < n; ++s) {
            float a = lane < warps ? partial[lane][2 * s] : 0.0f;
            float d = lane < warps ? partial[lane][2 * s + 1] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_xor_sync(0xffffffff, a, o);
                d += __shfl_xor_sync(0xffffffff, d, o);
            }
            if (lane == 0) {
                const float r = rsqrtf(a / width + eps);
                inv[s] = r;
                logit[s] = d * r * rsqrtf(float(width));
            }
        }
    }
    __syncthreads();
    float m = -INFINITY;
    for (int s = 0; s < n; ++s) m = fmaxf(m, logit[s]);
    float total = 0.0f;
    for (int s = 0; s < n; ++s) total += expf(logit[s] - m);
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n; ++s) {
            const float* x = (s < states.count ? states.ptr[s] : current) + at;
            acc += expf(logit[s] - m) / total * x[c] * inv[s];
        }
        out[at + c] = acc;
    }
}

// Convolución causal canal a canal de K tomas con residuo, (Σ w·x + x) / √(K+1); un hilo por canal
// recorre los tokens. `state` guarda las K-1 entradas anteriores (la más vieja primero) y sale con
// las últimas. Con `dynamic`, las tomas son estáticas [K, C] (índice = distancia hacia atrás) más
// las del token [L, cabezas·K], compartidas por los canales de cada cabeza, y el divisor √(2K+1).
template <typename Out>
__global__ void conv_kernel(const half* __restrict__ x, const half* __restrict__ weight, const half* __restrict__ dynamic,
                            float* __restrict__ state, Out* __restrict__ out, int rows, int channels, int K, int heads) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float hist[8];
    for (int j = 0; j < K - 1; ++j) hist[j] = state[size_t(j) * channels + c];
    const float scale = rsqrtf(float(dynamic ? 2 * K + 1 : K + 1));
    const int head = dynamic ? c / (channels / heads) : 0;
    for (int t = 0; t < rows; ++t) {
        const float v = __half2float(x[size_t(t) * channels + c]);
        float acc = 0.0f;
        for (int lag = 0; lag < K; ++lag) {
            const float in = lag == 0 ? v : hist[K - 1 - lag];
            float w;
            if (dynamic) {
                w = __half2float(weight[size_t(lag) * channels + c]) + __half2float(dynamic[(size_t(t) * heads + head) * K + lag]);
            } else {
                w = __half2float(weight[size_t(c) * K + (K - 1 - lag)]);
            }
            acc += w * in;
        }
        store(out, size_t(t) * channels + c, (acc + v) * scale);
        for (int j = 0; j + 1 < K - 1; ++j) hist[j] = hist[j + 1];
        if (K > 1) hist[K - 2] = v;
    }
    for (int j = 0; j < K - 1; ++j) state[size_t(j) * channels + c] = hist[j];
}

// Una cabeza de una fila por bloque. Modo 0: escala por cabeza (si la hay), recorte L2 a `clip` y,
// con `alpha` > 0, la escala logarítmica de la posición. Modo 1: RMSNorm sin peso.
template <typename In, typename Out>
__global__ void head_norm_kernel(const In* __restrict__ x, const half* __restrict__ scale, Out* __restrict__ out, int heads,
                                 int dim, int mode, float clip, float eps, int position0, float floor_, float alpha) {
    __shared__ float shared[32];
    const int t = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x;
    const size_t at = (size_t(t) * heads + h) * dim + d;
    float v = d < dim ? load(x, at) : 0.0f;
    if (mode == 1) {
        v *= rsqrtf(block_sum(v * v, shared) / dim + eps);
    } else {
        if (scale && d < dim) v *= __half2float(scale[h * dim + d]);
        const float norm = sqrtf(block_sum(v * v, shared));
        v *= fminf(clip / (norm + 1e-6f), 1.0f);
        if (alpha > 0.0f) v *= 1.0f + alpha * logf(fmaxf(float(position0 + t + 1) / floor_, 1.0f));
    }
    if (d < dim) store(out, at, v);
}

// Atención de una consulta y una cabeza por bloque, con D hilos (D ≤ 128). Puntuación
// q·k/√D + sesgo(distancia) con sesgo = rel[t,h,:]·tabla[:, distancia] si distancia < alcance, y un
// sumidero por token y cabeza (logit extra de valor 0). Ventana: claves a distancia < window.
constexpr int kKeyTile = 128;
__global__ void attention_kernel(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                                 const float* __restrict__ rel, const half* __restrict__ table, const half* __restrict__ sink,
                                 half* __restrict__ out, int heads, int kv_heads, int dim, int rel_dim, int extent,
                                 int position0, int window, float scale) {
    __shared__ float sq[128], srel[32], sp[kKeyTile], shared[32];
    const int t = blockIdx.x / heads, h = blockIdx.x % heads, kvh = h / (heads / kv_heads);
    const int p = position0 + t;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sq[d] = __half2float(q[(size_t(t) * heads + h) * dim + d]);
    for (int r = threadIdx.x; r < rel_dim; r += blockDim.x) srel[r] = rel[(size_t(t) * heads + h) * rel_dim + r];
    __syncthreads();
    float m = __half2float(sink[size_t(t) * heads + h]), l = 1.0f, acc = 0.0f;
    for (int j0 = lo; j0 <= p; j0 += kKeyTile) {
        const int j = j0 + threadIdx.x;
        float s = -INFINITY;
        if (threadIdx.x < kKeyTile && j <= p) {
            const half* kr = k + (size_t(j) * kv_heads + kvh) * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += sq[d] * __half2float(kr[d]);
            s = dot * scale;
            const int dist = p - j;
            if (dist < extent) {
                float b = 0.0f;
                for (int r = 0; r < rel_dim; ++r) b += srel[r] * __half2float(table[size_t(r) * extent + dist]);
                s += b;
            }
        }
        const float tile_max = block_max(s, shared);
        const float new_m = fmaxf(m, tile_max);
        const float alpha = expf(m - new_m);
        const float e = s == -INFINITY ? 0.0f : expf(s - new_m);
        if (threadIdx.x < kKeyTile) sp[threadIdx.x] = e;
        const float tile_sum = block_sum(e, shared);
        l = l * alpha + tile_sum;
        acc *= alpha;
        m = new_m;
        if (threadIdx.x < dim) {
            const int count = min(kKeyTile, p - j0 + 1);
            for (int i = 0; i < count; ++i) acc += sp[i] * __half2float(v[(size_t(j0 + i) * kv_heads + kvh) * dim + threadIdx.x]);
        }
        __syncthreads();
    }
    if (threadIdx.x < dim) out[(size_t(t) * heads + h) * dim + threadIdx.x] = __float2half(acc / l);
}

// [rms(h), rms(m)] en FP16, para la proyección de la compuerta de mensajes.
__global__ void gate_input_kernel(const float* __restrict__ h, const float* __restrict__ m, half* __restrict__ out, int width,
                                  float eps) {
    __shared__ float shared[32];
    const size_t at = size_t(blockIdx.x) * width;
    for (int which = 0; which < 2; ++which) {
        const float* x = (which ? m : h) + at;
        float sq = 0.0f;
        for (int c = threadIdx.x; c < width; c += blockDim.x) sq += x[c] * x[c];
        const float inv = rsqrtf(block_sum(sq, shared) / width + eps);
        for (int c = threadIdx.x; c < width; c += blockDim.x) out[2 * at + size_t(which) * width + c] = __float2half(x[c] * inv);
    }
}

// (1 - tanh(f)) · h + tanh(g) · m
__global__ void gate_mix_kernel(const float* __restrict__ h, const float* __restrict__ m, const half* __restrict__ f,
                                const half* __restrict__ g, float* __restrict__ out, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        out[i] = (1.0f - tanhf(__half2float(f[i]))) * h[i] + tanhf(__half2float(g[i])) * m[i];
    }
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

template <typename B>
__global__ void add_kernel(const float* __restrict__ a, const B* __restrict__ b, float* __restrict__ out, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        out[i] = a[i] + load(b, i);
    }
}

__global__ void put_rows_kernel(const half* __restrict__ src, float* __restrict__ out, size_t count) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        out[i] = __half2float(src[i]);
    }
}

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 4096)); }

}  // namespace

void launch_inkling_rmsnorm(const void* x, bool x_half, const half* weight, void* out, bool out_half, int rows, int width,
                            float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if (x_half && out_half) rmsnorm_kernel<<<rows, kThreads, 0, stream>>>((const half*)x, weight, (half*)out, width, eps);
    else if (x_half) rmsnorm_kernel<<<rows, kThreads, 0, stream>>>((const half*)x, weight, (float*)out, width, eps);
    else if (out_half) rmsnorm_kernel<<<rows, kThreads, 0, stream>>>((const float*)x, weight, (half*)out, width, eps);
    else rmsnorm_kernel<<<rows, kThreads, 0, stream>>>((const float*)x, weight, (float*)out, width, eps);
    check(cudaGetLastError(), "rmsnorm");
}

void launch_inkling_block_res(const InklingStates& states, const float* current, const float* query, float* out, int rows,
                              int width, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if (states.count > kInklingMaxStates) throw std::invalid_argument("Inkling 2: demasiados estados de bloque");
    block_res_kernel<<<rows, kThreads, 0, stream>>>(states, current, query, out, width, eps);
    check(cudaGetLastError(), "residuo por bloques");
}

void launch_inkling_conv(const half* x, const half* weight, const half* dynamic, float* state, void* out, bool out_half,
                         int rows, int channels, int kernel, int heads, cudaStream_t stream) {
    if (kernel < 1 || kernel > 8) throw std::invalid_argument("Inkling 2: convolución de más de 8 tomas");
    if (dynamic && (heads <= 0 || channels % heads)) throw std::invalid_argument("Inkling 2: cabezas de la convolución");
    if (rows <= 0) return;
    const int blocks = (channels + kThreads - 1) / kThreads;
    if (out_half) conv_kernel<<<blocks, kThreads, 0, stream>>>(x, weight, dynamic, state, (half*)out, rows, channels, kernel, heads);
    else conv_kernel<<<blocks, kThreads, 0, stream>>>(x, weight, dynamic, state, (float*)out, rows, channels, kernel, heads);
    check(cudaGetLastError(), "convolución");
}

void launch_inkling_head_norm(const void* x, bool x_half, const half* scale, void* out, bool out_half, int rows, int heads,
                              int dim, int mode, float clip, float eps, int position0, float floor_, float alpha,
                              cudaStream_t stream) {
    if (dim > 1024) throw std::invalid_argument("Inkling 2: cabeza demasiado ancha");
    if (rows <= 0) return;
    const int threads = ((dim + 31) / 32) * 32;
    const dim3 grid(rows * heads);
    if (x_half && out_half) head_norm_kernel<<<grid, threads, 0, stream>>>((const half*)x, scale, (half*)out, heads, dim, mode, clip, eps, position0, floor_, alpha);
    else if (x_half) head_norm_kernel<<<grid, threads, 0, stream>>>((const half*)x, scale, (float*)out, heads, dim, mode, clip, eps, position0, floor_, alpha);
    else if (out_half) head_norm_kernel<<<grid, threads, 0, stream>>>((const float*)x, scale, (half*)out, heads, dim, mode, clip, eps, position0, floor_, alpha);
    else head_norm_kernel<<<grid, threads, 0, stream>>>((const float*)x, scale, (float*)out, heads, dim, mode, clip, eps, position0, floor_, alpha);
    check(cudaGetLastError(), "norma por cabeza");
}

void launch_inkling_attention(const half* q, const half* k, const half* v, const float* rel, const half* table,
                              const half* sink, half* out, int rows, int heads, int kv_heads, int dim, int rel_dim,
                              int extent, int position0, int window, cudaStream_t stream) {
    if (dim > 128 || rel_dim > 32 || heads % kv_heads) throw std::invalid_argument("Inkling 2: forma de la atención");
    if (rows <= 0) return;
    attention_kernel<<<rows * heads, 128, 0, stream>>>(q, k, v, rel, table, sink, out, heads, kv_heads, dim, rel_dim, extent,
                                                       position0, window, 1.0f / sqrtf(float(dim)));
    check(cudaGetLastError(), "atención");
}

void launch_inkling_gate_input(const float* h, const float* m, half* out, int rows, int width, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    gate_input_kernel<<<rows, kThreads, 0, stream>>>(h, m, out, width, eps);
    check(cudaGetLastError(), "entrada de la compuerta");
}

void launch_inkling_gate_mix(const float* h, const float* m, const half* f, const half* g, float* out, size_t count,
                             cudaStream_t stream) {
    if (!count) return;
    gate_mix_kernel<<<grid_for(count), kThreads, 0, stream>>>(h, m, f, g, out, count);
    check(cudaGetLastError(), "compuerta de mensajes");
}

void launch_inkling_route(const float* logits, const float* bias, int32_t* indices, float* weights, int rows, int experts,
                          int top_k, float scale, cudaStream_t stream) {
    if (experts > 256 || top_k > experts) throw std::invalid_argument("Inkling 2: enrutador de más de 256 expertos");
    if (rows <= 0) return;
    route_kernel<<<rows, 32, 0, stream>>>(logits, bias, indices, weights, experts, top_k, scale);
    check(cudaGetLastError(), "enrutador");
}

void launch_inkling_add(const float* a, const void* b, bool b_half, float* out, size_t count, cudaStream_t stream) {
    if (!count) return;
    if (b_half) add_kernel<<<grid_for(count), kThreads, 0, stream>>>(a, (const half*)b, out, count);
    else add_kernel<<<grid_for(count), kThreads, 0, stream>>>(a, (const float*)b, out, count);
    check(cudaGetLastError(), "suma");
}

void launch_inkling_put_rows(const half* src, float* out, size_t count, cudaStream_t stream) {
    if (!count) return;
    put_rows_kernel<<<grid_for(count), kThreads, 0, stream>>>(src, out, count);
    check(cudaGetLastError(), "filas de imagen");
}

}  // namespace kernels
}  // namespace helios
