// kernels/basic/sampling.cu
// ============================================================================
// SAMPLING KERNELS - Argmax, Top-K, Temperature
// ============================================================================
// Diseño flexible: cada operación es independiente y combinable
//

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cfloat>
#include <climits>

namespace helios {
namespace kernels {

// ============================================================================
// ARGMAX - Find index of maximum value
// ============================================================================
// input: [vocab_size] FP16
// output: single int32 (token ID); con empate, el índice más bajo (como torch.argmax). Un NaN no gana.
//
// Un bloque de 1024 hilos que lee de 8 en 8 (float4) con varias lecturas en vuelo. Antes eran 256
// hilos leyendo de uno en uno: 111 µs por token con los 130.560 logits de MiniCPM5 (2026-12-10).

namespace {
__device__ __forceinline__ void keep_best(float v, int32_t i, float& best, int32_t& at) {
    if (v > best || (v == best && i < at)) { best = v; at = i; }
}
}

__global__ void argmax_fp16_kernel(
    const half* __restrict__ input,
    int32_t* __restrict__ output,
    int vocab_size,
    bool vectorized
) {
    __shared__ float smax[32];
    __shared__ int32_t sidx[32];
    const int tid = threadIdx.x;
    float best = -FLT_MAX;
    int32_t at = INT32_MAX;
    int done = 0;
    if (vectorized) {
        const int chunks = vocab_size / 8;
        const float4* rows = reinterpret_cast<const float4*>(input);
        #pragma unroll 4
        for (int c = tid; c < chunks; c += blockDim.x) {
            const float4 raw = rows[c];
            const half2* h = reinterpret_cast<const half2*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = __half22float2(h[j]);
                keep_best(v.x, c * 8 + 2 * j, best, at);
                keep_best(v.y, c * 8 + 2 * j + 1, best, at);
            }
        }
        done = chunks * 8;
    }
    for (int i = done + tid; i < vocab_size; i += blockDim.x) keep_best(__half2float(input[i]), i, best, at);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, best, offset);
        const int32_t other_at = __shfl_down_sync(0xffffffffu, at, offset);
        keep_best(other, other_at, best, at);
    }
    const int warp = tid >> 5, lane = tid & 31, warps = blockDim.x >> 5;
    if (lane == 0) { smax[warp] = best; sidx[warp] = at; }
    __syncthreads();
    if (warp == 0) {
        best = lane < warps ? smax[lane] : -FLT_MAX;
        at = lane < warps ? sidx[lane] : INT32_MAX;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(0xffffffffu, best, offset);
            const int32_t other_at = __shfl_down_sync(0xffffffffu, at, offset);
            keep_best(other, other_at, best, at);
        }
        if (lane == 0) output[0] = at == INT32_MAX ? 0 : at;
    }
}

void launch_argmax_fp16(
    const half* input,
    int32_t* output,
    int vocab_size,
    cudaStream_t stream
) {
    const bool vectorized = (reinterpret_cast<uintptr_t>(input) & 15u) == 0;
    argmax_fp16_kernel<<<1, 1024, 0, stream>>>(input, output, vocab_size, vectorized);
}

// ============================================================================
// SOFTMAX - Convert logits to probabilities
// ============================================================================
// Numerically stable: subtract max first

__global__ void softmax_fp16_kernel(
    const half* __restrict__ input,
    half* __restrict__ output,
    int vocab_size
) {
    extern __shared__ float smem_softmax[];
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Pass 1: Find max
    float local_max = -FLT_MAX;
    for (int i = tid; i < vocab_size; i += stride) {
        float val = __half2float(input[i]);
        local_max = fmaxf(local_max, val);
    }
    
    smem_softmax[tid] = local_max;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_softmax[tid] = fmaxf(smem_softmax[tid], smem_softmax[tid + s]);
        }
        __syncthreads();
    }
    float max_val = smem_softmax[0];
    __syncthreads();
    
    // Pass 2: Compute exp(x - max) and sum
    float local_sum = 0.0f;
    for (int i = tid; i < vocab_size; i += stride) {
        float val = __half2float(input[i]);
        local_sum += expf(val - max_val);
    }
    
    smem_softmax[tid] = local_sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_softmax[tid] += smem_softmax[tid + s];
        }
        __syncthreads();
    }
    float sum_exp = smem_softmax[0];
    __syncthreads();
    
    // Pass 3: Normalize
    float inv_sum = 1.0f / sum_exp;
    for (int i = tid; i < vocab_size; i += stride) {
        float val = __half2float(input[i]);
        float prob = expf(val - max_val) * inv_sum;
        output[i] = __float2half(prob);
    }
}

void launch_softmax_fp16(
    const half* input,
    half* output,
    int vocab_size,
    cudaStream_t stream
) {
    int block_size = 256;
    size_t smem_size = block_size * sizeof(float);
    
    softmax_fp16_kernel<<<1, block_size, smem_size, stream>>>(
        input, output, vocab_size
    );
}

// ============================================================================
// TOP-K SELECTION - Find top K indices and values
// ============================================================================
// Simple O(n*k) selection - good enough for small k
// For production, use radix select or bitonic sort

// v1 (fallback para k grande): un solo thread — lento pero sin límite de k
__global__ void top_k_kernel(
    const half* __restrict__ input,
    float* __restrict__ top_values,    // [k]
    int32_t* __restrict__ top_indices, // [k]
    int vocab_size,
    int k
) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < k; i++) {
        top_values[i] = -FLT_MAX;
        top_indices[i] = -1;
    }
    for (int i = 0; i < vocab_size; i++) {
        float val = __half2float(input[i]);
        if (val > top_values[k-1]) {
            int pos = k - 1;
            while (pos > 0 && val > top_values[pos-1]) {
                top_values[pos] = top_values[pos-1];
                top_indices[pos] = top_indices[pos-1];
                pos--;
            }
            top_values[pos] = val;
            top_indices[pos] = i;
        }
    }
}

// v2: top-k paralelo por warps. Cada warp mantiene su top-k en shared con
// inserción serializada solo para candidatos (raros tras el arranque: el
// umbral my_vals[k-1] solo sube, así que leer un umbral viejo es conservador
// — nunca pierde candidatos). Fusión final de las listas por el thread 0.
// ~200× más rápido que v1 sobre vocabularios de 150k.
constexpr int TK_THREADS = 256;
constexpr int TK_WARPS = TK_THREADS / 32;
constexpr int TK_MAX_K = 64;

__global__ void top_k_kernel_v2(
    const half* __restrict__ input,
    float* __restrict__ top_values,
    int32_t* __restrict__ top_indices,
    int vocab_size,
    int k
) {
    extern __shared__ float smem_tk[];
    float* w_vals = smem_tk;                                  // [TK_WARPS][k]
    int32_t* w_idx = reinterpret_cast<int32_t*>(smem_tk + TK_WARPS * k);

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    for (int i = threadIdx.x; i < TK_WARPS * k; i += blockDim.x) {
        w_vals[i] = -FLT_MAX;
        w_idx[i] = -1;
    }
    __syncthreads();

    float* my_vals = w_vals + warp * k;
    int32_t* my_idx = w_idx + warp * k;

    for (int base = warp * 32; base < vocab_size; base += TK_WARPS * 32) {
        int i = base + lane;
        float v = (i < vocab_size) ? __half2float(input[i]) : -FLT_MAX;

        unsigned mask = __ballot_sync(0xFFFFFFFF, v > my_vals[k - 1]);
        while (mask) {
            int src = __ffs(mask) - 1;
            mask &= mask - 1;
            float cv = __shfl_sync(0xFFFFFFFF, v, src);
            int ci = base + src;
            if (lane == 0 && cv > my_vals[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && cv > my_vals[pos - 1]) {
                    my_vals[pos] = my_vals[pos - 1];
                    my_idx[pos] = my_idx[pos - 1];
                    pos--;
                }
                my_vals[pos] = cv;
                my_idx[pos] = ci;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = 0; i < k; i++) {
            top_values[i] = -FLT_MAX;
            top_indices[i] = -1;
        }
        for (int w = 0; w < TK_WARPS; w++) {
            for (int j = 0; j < k; j++) {
                float v = w_vals[w * k + j];
                if (v <= top_values[k - 1]) break;  // lista ordenada: nada más que aportar
                int pos = k - 1;
                while (pos > 0 && v > top_values[pos - 1]) {
                    top_values[pos] = top_values[pos - 1];
                    top_indices[pos] = top_indices[pos - 1];
                    pos--;
                }
                top_values[pos] = v;
                top_indices[pos] = w_idx[w * k + j];
            }
        }
    }
}

void launch_top_k(
    const half* input,
    float* top_values,
    int32_t* top_indices,
    int vocab_size,
    int k,
    cudaStream_t stream
) {
    if (k <= TK_MAX_K) {
        size_t smem = (size_t)TK_WARPS * k * (sizeof(float) + sizeof(int32_t));
        top_k_kernel_v2<<<1, TK_THREADS, smem, stream>>>(
            input, top_values, top_indices, vocab_size, k
        );
    } else {
        top_k_kernel<<<1, 1, 0, stream>>>(
            input, top_values, top_indices, vocab_size, k
        );
    }
}

// ============================================================================
// SAMPLE TOP-K GPU — softmax + top-p + muestreo categórico en UN kernel
// ============================================================================
// Trabaja sobre los k candidatos ya ordenados del top-k (k ≤ 64): el trabajo
// es trivial, lo que importa es que TODO queda en GPU. El sampler solo copia
// de vuelta un int32 — mismo coste que el greedy, sin softmax en CPU ni
// viajes de valores/índices.

__global__ void sample_topk_gpu_kernel(
    const float* __restrict__ top_values,    // [k] logits ordenados desc
    const int32_t* __restrict__ top_indices, // [k]
    int32_t* __restrict__ output,            // [1] token elegido
    int k,
    float inv_temp,
    float top_p,
    float random_val                          // uniforme [0,1)
) {
    if (threadIdx.x != 0) return;

    // La tabla es de 64: el muestreador ya recorta (kMaxTopK), esto es el seguro.
    if (k > 64) k = 64;
    float probs[64];
    float maxv = top_values[0];
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        float p = expf((top_values[i] - maxv) * inv_temp);
        probs[i] = p;
        sum += p;
    }

    // Top-p (nucleus) sobre la distribución normalizada
    int n = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < k; i++) {
            cum += probs[i] / sum;
            if (cum >= top_p) { n = i + 1; break; }
        }
    }

    // Renormalizar sobre los n supervivientes y muestrear
    float sum_n = 0.0f;
    for (int i = 0; i < n; i++) sum_n += probs[i];
    float r = random_val * sum_n;
    float cum = 0.0f;
    for (int i = 0; i < n; i++) {
        cum += probs[i];
        if (r < cum) { output[0] = top_indices[i]; return; }
    }
    output[0] = top_indices[n - 1];
}

void launch_sample_topk_gpu(
    const float* top_values,
    const int32_t* top_indices,
    int32_t* output,
    int k,
    float inv_temp,
    float top_p,
    float random_val,
    cudaStream_t stream
) {
    sample_topk_gpu_kernel<<<1, 1, 0, stream>>>(
        top_values, top_indices, output, k, inv_temp, top_p, random_val
    );
}

// ============================================================================
// WINDOW PENALTY — v2: solo la ventana viaja a GPU
// ============================================================================
// La v1 subía counts[vocab_size] (608 KB con vocab 152k) POR TOKEN. Aquí van
// solo los ids únicos de la ventana con sus counts (≤128 pares ≈ 1 KB) y un
// kernel diminuto toca exactamente esas posiciones. Misma semántica (Keskar
// multiplicativo + freq·count + presence); los ids llegan deduplicados, así
// que no hay carreras.

__global__ void window_penalty_kernel(
    half* __restrict__ logits,
    const int32_t* __restrict__ ids,     // [n] ids únicos de la ventana
    const int32_t* __restrict__ counts,  // [n] ocurrencias de cada id
    int n,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    int id = ids[i];
    float logit = __half2float(logits[id]);

    if (rep_penalty != 1.0f) {
        if (logit > 0.0f) logit /= rep_penalty;
        else              logit *= rep_penalty;
    }
    if (freq_penalty != 0.0f) logit -= freq_penalty * counts[i];
    if (pres_penalty != 0.0f) logit -= pres_penalty;

    logits[id] = __float2half(logit);
}

void launch_window_penalty(
    half* logits,
    const int32_t* ids,
    const int32_t* counts,
    int n,
    float rep_penalty,
    float freq_penalty,
    float pres_penalty,
    cudaStream_t stream
) {
    if (n <= 0) return;
    int block = 128;
    int grid = (n + block - 1) / block;
    window_penalty_kernel<<<grid, block, 0, stream>>>(
        logits, ids, counts, n, rep_penalty, freq_penalty, pres_penalty
    );
}

// Tokens vetados: los que solo puede escribir el prompt (las marcas de imagen y
// audio). Se les pone el menor valor finito de FP16, no -inf, para que la escala
// de la temperatura no dé NaN; tras el softmax pesan cero. Uno fuera del
// vocabulario se salta.
__global__ void ban_tokens_kernel(half* __restrict__ logits,
                                  const int32_t* __restrict__ ids, int n, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0 && ids[i] < vocab) logits[ids[i]] = __float2half(-65504.0f);
}

void launch_ban_tokens(half* logits, const int32_t* ids, int n, int vocab, cudaStream_t stream) {
    if (n <= 0) return;
    ban_tokens_kernel<<<(n + 127) / 128, 128, 0, stream>>>(logits, ids, n, vocab);
}

} // namespace kernels
} // namespace helios
