// kernels/matmul/gemv_fp16.cu
// GEMV con pesos FP16 para pocas filas (el decode): y[m, n] = Σ_k x[m, k] · W[n, k], W en [N, K].
//
// Lo usan sobre todo los mezcladores de las hyper-connections del Qwen4 (down 256×8192, up 8192×256 e
// inject 4×8192, tres por mezclador y 81 mezcladores por token), que cuBLAS hacía en la 2080 Ti en
// 40,8 + 25,2 + ~5 µs. Medido en la 2080 Ti (2026-12-14), lo que manda es:
//   - cargas de 4 bytes (half2) y no de 16: en esa tarjeta las de 16 leen a la mitad (~225 frente a
//     ~460 GB/s en trozos contiguos), y más cargas en vuelo por hilo no ayudan;
//   - muchos bloques pequeños: con una fila larga por bloque (el down son 256 bloques en 68 SM) la
//     última tanda deja la tarjeta medio vacía. Las filas largas se parten en trozos de K, cada bloque
//     deja su parcial y el último en acabar los suma en orden (determinista, sin atómicas de coma
//     flotante).
// Acumula en FP32, como el GemmEx de cuBLAS.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace helios {
namespace kernels {

constexpr int kGemvFp16MaxRows = 4;
constexpr int kSplitThreads = 128;
constexpr int kSplitWords = 4 * kSplitThreads;          // half2 por trozo: cuatro cargas por hilo
constexpr int kSplitMaxParts = 64 * 1024;               // N · trozos

// Parciales y contadores de los trozos. Cada llamada los deja como los encontró (el último bloque de
// cada fila pone su contador a cero), así que valen dentro de un CUDA Graph. Dos GEMV partidos a la vez
// en el mismo dispositivo los pisarían: el motor lanza las capas de un modelo en un solo stream.
__device__ float g_split_partial[kGemvFp16MaxRows * kSplitMaxParts];
__device__ unsigned g_split_count[kSplitMaxParts];

// Filas cortas: `tpr` hilos por fila (potencia de 2, hasta 256) y 256 / tpr filas por bloque.
template<int M>
__global__ void gemv_fp16_rows_kernel(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
                                      int K, int N, int tpr) {
    const int row = blockIdx.x * (blockDim.x / tpr) + threadIdx.x / tpr;
    const int lane = threadIdx.x % tpr;
    const int words = K / 2;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    if (row < N) {
        const half2* wr = reinterpret_cast<const half2*>(w + size_t(row) * K);
        for (int v = lane; v < words; v += tpr) {
            const float2 a = __half22float2(__ldg(wr + v));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float2 b = __half22float2(__ldg(reinterpret_cast<const half2*>(x + size_t(m) * K) + v));
                acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
            }
        }
    }
    const int span = tpr < 32 ? tpr : 32;
#pragma unroll
    for (int m = 0; m < M; ++m)
        for (int o = span / 2; o > 0; o /= 2) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
    if (tpr > 32) {
        __shared__ float partial[8][M];
        const int warp = threadIdx.x / 32;
        if (threadIdx.x % 32 == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) partial[warp][m] = acc[m];
        }
        __syncthreads();
        if (lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = 0.0f;
                for (int i = 0; i < tpr / 32; ++i) s += partial[warp + i][m];
                acc[m] = s;
            }
        }
    }
    if (lane == 0 && row < N) {
#pragma unroll
        for (int m = 0; m < M; ++m) y[size_t(m) * N + row] = __float2half(acc[m]);
    }
}

// Filas largas: bloque (fila, trozo) de kSplitThreads hilos sobre kSplitWords half2 de la fila.
template<int M>
__global__ void gemv_fp16_split_kernel(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y,
                                       int K, int N) {
    const int row = blockIdx.x, part = blockIdx.y, parts = gridDim.y;
    const int words = K / 2, begin = part * kSplitWords;
    const int end = begin + kSplitWords < words ? begin + kSplitWords : words;
    const half2* wr = reinterpret_cast<const half2*>(w + size_t(row) * K);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int v = begin + threadIdx.x; v < end; v += kSplitThreads) {
        const float2 a = __half22float2(__ldg(wr + v));
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float2 b = __half22float2(__ldg(reinterpret_cast<const half2*>(x + size_t(m) * K) + v));
            acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
        }
    }
    __shared__ float partial[kSplitThreads / 32][M];
    __shared__ bool last;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        for (int o = 16; o > 0; o /= 2) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o);
        if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32][m] = acc[m];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const size_t slot = size_t(row) * parts + part;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
            for (int i = 0; i < kSplitThreads / 32; ++i) s += partial[i][m];
            // Volátil, como la lectura de abajo: otro bloque lee este parcial y la escritura
            // tiene que salir a memoria antes del contador.
            *static_cast<volatile float*>(g_split_partial + size_t(m) * kSplitMaxParts + slot) = s;
        }
        __threadfence();
        last = atomicAdd(&g_split_count[row], 1u) == unsigned(parts - 1);
    }
    __syncthreads();
    if (last && threadIdx.x < M) {
        // El último bloque de la fila suma los trozos en orden: el resultado no depende de cuál acabó antes.
        __threadfence();
        const int m = threadIdx.x;
        const volatile float* p = g_split_partial + size_t(m) * kSplitMaxParts + size_t(row) * parts;
        float s = 0.0f;
        for (int i = 0; i < parts; ++i) s += p[i];
        y[size_t(m) * N + row] = __float2half(s);
        __syncwarp();
        if (m == 0) g_split_count[row] = 0;
    }
}

// Sirve si hay pocas filas, K es par y los punteros admiten cargas de 4 bytes.
bool gemv_fp16_supported(const half* x, const half* w, int M, int K) {
    return M >= 1 && M <= kGemvFp16MaxRows && K >= 2 && K % 2 == 0 &&
           reinterpret_cast<uintptr_t>(x) % 4 == 0 && reinterpret_cast<uintptr_t>(w) % 4 == 0;
}

template<int M>
static void launch_rows_or_split(const half* x, const half* w, half* y, int K, int N, cudaStream_t stream) {
    // Unas cuatro palabras por hilo; si así salen menos de 1024 bloques y la fila da para varios
    // trozos, se parte.
    const int words = K / 2;
    int tpr = 1;
    while (tpr * 2 <= 256 && tpr * 2 * 4 <= words) tpr *= 2;
    const int rows_per_block = 256 / tpr;
    const int blocks = (N + rows_per_block - 1) / rows_per_block;
    const int parts = (words + kSplitWords - 1) / kSplitWords;
    if (blocks < 1024 && parts > 1 && size_t(N) * parts <= size_t(kSplitMaxParts)) {
        gemv_fp16_split_kernel<M><<<dim3(N, parts), kSplitThreads, 0, stream>>>(x, w, y, K, N);
    } else {
        gemv_fp16_rows_kernel<M><<<blocks, 256, 0, stream>>>(x, w, y, K, N, tpr);
    }
}

void launch_gemv_fp16(const half* x, const half* w, half* y, int M, int K, int N, cudaStream_t stream) {
    switch (M) {
        case 1: launch_rows_or_split<1>(x, w, y, K, N, stream); break;
        case 2: launch_rows_or_split<2>(x, w, y, K, N, stream); break;
        case 3: launch_rows_or_split<3>(x, w, y, K, N, stream); break;
        default: launch_rows_or_split<4>(x, w, y, K, N, stream); break;
    }
}

} // namespace kernels
} // namespace helios
