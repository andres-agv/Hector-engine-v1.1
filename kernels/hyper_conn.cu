// kernels/hyper_conn.cu
// ============================================================================
// HYPER-CONNECTIONS Y PLE DE N-GRAMAS — lo nuevo del Qwen4 MoE
// ============================================================================
//
// En el Qwen4 el residual no es un vector de H por token sino n corrientes de H (n = 4). Cada
// bloque (atención o DeltaNet, y MoE) lee una mezcla de las corrientes y escribe su salida en
// todas, cada una con su peso. Por token, con Hn la norma por corriente de H:
//
//     m = sigmoide(up(silu(down(Hn) / n)))          down: nH -> r, up: r -> nH
//     x = media sobre las n corrientes de m ⊙ Hn    la entrada del bloque, ya normalizada
//     w = 2 · sigmoide(inject(Hn) / n)              un peso por corriente
//     H = H + w ⊗ bloque(x)
//
// Las proyecciones son matmul corrientes. Aquí van las piezas que no lo son: la norma por
// grupos con un peso por canal (hc_rmsnorm), repetir el embedding en las n corrientes
// (hc_expand), las activaciones con escala (hc_act), la mezcla (hc_mix) y la inyección
// (hc_inject).
//
// La PLE de n-gramas entra en una sola capa. Por token, los ids de 2n-1 n-gramas (bigramas y
// trigramas, 8 cabezas cada uno) salen de un hash del token y los anteriores (ple_ngram); sus
// filas de la tabla, concatenadas, son un embedding (ple_lookup); y una puerta por corriente
// decide cuánto de su proyección entra en cada una (ple_gate). Sigue a modeling_qwen4_moe.py
// de transformers (Qwen4MoeTextNGramEmbedding y Qwen4MoeTextPLELayer).

#include "kernels.hpp"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

constexpr int BLOCK = 256;

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// Suma de un bloque de BLOCK hilos.
__device__ float block_sum(float v) {
    __shared__ float partial[BLOCK / 32];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < BLOCK / 32; ++i) total += partial[i];
    __syncthreads();
    return total;
}

// Un bloque por grupo de G canales de una fila; el peso es de toda la fila (groups·G). Puede
// hacerse en su sitio (out == x): cada bloque termina de leer su grupo antes de escribirlo.
__global__ void hc_rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ out,
                                  int G, int groups, float eps) {
    const size_t base = size_t(blockIdx.x) * G;
    const int g = blockIdx.x % groups;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < G; i += BLOCK) { const float v = __half2float(x[base + i]); ss += v * v; }
    const float scale = rsqrtf(block_sum(ss) / float(G) + eps);
    for (int i = threadIdx.x; i < G; i += BLOCK) {
        out[base + i] = __float2half(__half2float(x[base + i]) * scale * __half2float(w[size_t(g) * G + i]));
    }
}

__global__ void hc_expand_kernel(const half* __restrict__ x, half* __restrict__ out, size_t rows, int n, int D) {
    const size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= rows * n * D) return;
    const size_t r = i / (size_t(n) * D);
    out[i] = x[r * D + i % D];
}

// mode 0: silu(x·s); mode 1: 2·sigmoide(x·s).
__global__ void hc_act_kernel(half* __restrict__ x, size_t count, float s, int mode) {
    const size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= count) return;
    const float v = __half2float(x[i]) * s;
    x[i] = __float2half(mode == 0 ? v * sigmoid_f(v) : 2.0f * sigmoid_f(v));
}

__global__ void hc_mix_kernel(const half* __restrict__ hn, const half* __restrict__ u, half* __restrict__ out,
                              size_t rows, int n, int D) {
    const size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= rows * D) return;
    const size_t r = i / D, d = i % D;
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        const size_t at = (r * n + k) * D + d;
        sum += sigmoid_f(__half2float(u[at])) * __half2float(hn[at]);
    }
    out[i] = __float2half(sum / float(n));
}

__global__ void hc_inject_kernel(half* __restrict__ H, const half* __restrict__ w, const half* __restrict__ y,
                                 size_t rows, int n, int D) {
    const size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= rows * n * D) return;
    const size_t r = i / (size_t(n) * D), k = (i / D) % n, d = i % D;
    H[i] = __float2half(__half2float(H[i]) + __half2float(w[r * n + k]) * __half2float(y[r * D + d]));
}

// Un solo hilo: la historia pasa de un token al siguiente. `hist` guarda los ngram-1 tokens
// anteriores, el más reciente primero, como id + 1; 0 es «nada», que vale como eos (el
// principio de la conversación y lo que hay antes de un eos). Ver PleParams en kernels.hpp.
__global__ void ple_ngram_kernel(const int32_t* __restrict__ tokens, float* __restrict__ hist,
                                 const int32_t* __restrict__ p, int32_t* __restrict__ ids, int L) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int ngram = p[0], per = p[1];
    const int64_t eos = p[2];
    const int heads = (ngram - 1) * per;
    const int32_t* mult = p + 4;
    const int32_t* sizes = mult + 2 * ngram;
    const int32_t* offsets = sizes + heads;
    for (int t = 0; t < L; ++t) {
        int64_t tok[PleParams::kMaxNgram];
        tok[0] = tokens[t];
        for (int q = 1; q < ngram; ++q) {
            const float h = hist[q - 1];
            tok[q] = h == 0.0f ? eos : int64_t(h) - 1;
        }
        for (int n = 2; n <= ngram; ++n) {
            // Como torch con enteros de 64 bits: el producto se da la vuelta y el resto es
            // siempre positivo.
            uint64_t mixed = 0;
            for (int q = 0; q < n; ++q) {
                const uint64_t m = uint64_t(uint32_t(mult[2 * q])) | (uint64_t(uint32_t(mult[2 * q + 1])) << 32);
                mixed ^= uint64_t(tok[q]) * m;
            }
            for (int h = 0; h < per; ++h) {
                const int head = (n - 2) * per + h;
                const int64_t size = sizes[head];
                int64_t r = int64_t(mixed) % size;
                if (r < 0) r += size;
                ids[size_t(t) * heads + head] = int32_t(r + offsets[head]);
            }
        }
        // Un n-grama no cruza un eos: tras él, la historia vuelve a estar vacía.
        if (tok[0] == eos) {
            for (int q = 0; q < ngram - 1; ++q) hist[q] = 0.0f;
        } else {
            for (int q = ngram - 2; q > 0; --q) hist[q] = hist[q - 1];
            hist[0] = float(tok[0] + 1);
        }
    }
}

// Una fila de la tabla en FP16, o por bloques de 32 (dtype q8_b32 o iq4nl_b32): d en FP16 y
// después 32 códigos i8, o 16 bytes con el peso j en el nibble bajo del byte j % 16 si j < 16
// y en el alto si no.
__constant__ float kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__global__ void ple_lookup_kernel(const void* __restrict__ table, const int32_t* __restrict__ ids,
                                  half* __restrict__ out, size_t count, int row, int format) {
    const size_t i = size_t(blockIdx.x) * BLOCK + threadIdx.x;
    if (i >= count) return;
    const size_t at = size_t(ids[i / row]) * row + i % row;
    if (format == 0) { out[i] = static_cast<const half*>(table)[at]; return; }
    const int j = int(at % 32);
    const uint8_t* block = static_cast<const uint8_t*>(table) + (at / 32) * (format == 1 ? 34 : 18);
    const float d = __half2float(*reinterpret_cast<const half*>(block));
    float q;
    if (format == 1) {
        q = float(int8_t(block[2 + j]));
    } else {
        const uint8_t byte = block[2 + j % 16];
        q = kIq4nlValues[j < 16 ? (byte & 15) : (byte >> 4)];
    }
    out[i] = __float2half(d * q);
}

// Un bloque por corriente de una fila: g = (k · q) / √D, con la raíz con signo de la
// referencia, y la salida sigmoide(g) · v.
__global__ void ple_gate_kernel(const half* __restrict__ kn, const half* __restrict__ qn, const half* __restrict__ v,
                                half* __restrict__ out, int n, int D) {
    const size_t r = blockIdx.x / n;
    const size_t base = size_t(blockIdx.x) * D;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK) dot += __half2float(kn[base + d]) * __half2float(qn[base + d]);
    float g = block_sum(dot) / sqrtf(float(D));
    g = g == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float s = sigmoid_f(g);
    for (int d = threadIdx.x; d < D; d += BLOCK) out[base + d] = __float2half(s * __half2float(v[r * D + d]));
}

void check(const char* where) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(error));
}

unsigned grid(size_t count) { return unsigned((count + BLOCK - 1) / BLOCK); }

} // namespace

void launch_hc_rmsnorm(const half* x, const half* w, half* out, size_t rows, int group, int groups, float eps,
                       cudaStream_t stream) {
    if (rows == 0 || group <= 0 || groups <= 0) throw std::invalid_argument("hc_rmsnorm: dimensiones inválidas");
    hc_rmsnorm_kernel<<<unsigned(rows * groups), BLOCK, 0, stream>>>(x, w, out, group, groups, eps);
    check("hc_rmsnorm");
}

void launch_hc_expand(const half* x, half* out, size_t rows, int n, int D, cudaStream_t stream) {
    if (x == out) throw std::invalid_argument("hc_expand: la salida no puede ser la entrada");
    hc_expand_kernel<<<grid(rows * n * D), BLOCK, 0, stream>>>(x, out, rows, n, D);
    check("hc_expand");
}

void launch_hc_act(half* x, size_t count, float scale, int mode, cudaStream_t stream) {
    hc_act_kernel<<<grid(count), BLOCK, 0, stream>>>(x, count, scale, mode);
    check("hc_act");
}

void launch_hc_mix(const half* hn, const half* u, half* out, size_t rows, int n, int D, cudaStream_t stream) {
    hc_mix_kernel<<<grid(rows * D), BLOCK, 0, stream>>>(hn, u, out, rows, n, D);
    check("hc_mix");
}

void launch_hc_inject(half* H, const half* w, const half* y, size_t rows, int n, int D, cudaStream_t stream) {
    hc_inject_kernel<<<grid(rows * n * D), BLOCK, 0, stream>>>(H, w, y, rows, n, D);
    check("hc_inject");
}

void launch_ple_ngram(const int32_t* tokens, float* hist, const int32_t* params, int32_t* ids, int L,
                      cudaStream_t stream) {
    if (L <= 0) throw std::invalid_argument("ple_ngram: sin tokens");
    ple_ngram_kernel<<<1, 1, 0, stream>>>(tokens, hist, params, ids, L);
    check("ple_ngram");
}

void launch_ple_lookup(const void* table, PleTableFormat format, const int32_t* ids, half* out, size_t count,
                       int row, cudaStream_t stream) {
    if (row <= 0 || count % row != 0 || (format != PleTableFormat::FP16 && row % 32 != 0)) {
        throw std::invalid_argument("ple_lookup: dimensiones inválidas");
    }
    ple_lookup_kernel<<<grid(count), BLOCK, 0, stream>>>(table, ids, out, count, row, int(format));
    check("ple_lookup");
}

void launch_ple_gate(const half* kn, const half* qn, const half* v, half* out, size_t rows, int n, int D,
                     cudaStream_t stream) {
    if (rows == 0 || n <= 0 || D <= 0) throw std::invalid_argument("ple_gate: dimensiones inválidas");
    ple_gate_kernel<<<unsigned(rows * n), BLOCK, 0, stream>>>(kn, qn, v, out, n, D);
    check("ple_gate");
}

} // namespace kernels
} // namespace helios
