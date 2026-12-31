// tools/bench/bench_gemv_hq44.cu
// Micro-banco del GEMV HQ44 de decode con las formas del Qwen 3.5 9B.
//
// Compara las cuatro geometrías de producción (hqs_v4::launch_gemv2) con un núcleo que
// solo lee los mismos bytes (el techo de la memoria) y con variantes en prueba. Cada
// medida rota entre copias de la matriz que juntas no caben en la L2, para medir con la
// L2 fría como en el decode. Escribe GB/s efectivos (bytes de pesos / tiempo).
//
//     nvcc -O3 -std=c++17 -arch=native -Ikernels -Ikernels/matmul -o bench_gemv_hq44 tools/bench/bench_gemv_hq44.cu
#include "hqs_v4_gemv.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace helios::kernels;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::printf("CUDA %s en %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); std::exit(1); } } while (0)

// El techo: cada hilo lee 16 bytes seguidos de la matriz y los mezcla; sin cuentas.
__global__ void read_only_kernel(const uint4* __restrict__ w, size_t n16, unsigned* __restrict__ sink) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = w[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

// Variante 8B: cada hilo lee 8 bytes de códigos (un grupo de 16 pesos) y un warp hace
// dos superbloques seguidos por lectura; U pares en vuelo antes de las cuentas.
template<int U>
__device__ __forceinline__ float hq44_pairs(const uint8_t* row_weights, const half* x, int sb, int lane) {
    const int s = lane >> 4, g = lane & 15;
    uint32_t header[U];
    uint2 codes[U];
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        const uint8_t* block = row_weights + size_t(sb + 2 * u + s) * hqs_v4::BLOCK_BYTES;
        header[u] = g < 6 ? *reinterpret_cast<const uint32_t*>(block + g * 4) : 0u;
        codes[u] = *reinterpret_cast<const uint2*>(block + hqs_v4::HEADER_BYTES + g * 8);
    }
    const int sbit = 32 + g * 5, mbit = 112 + g * 5;
    const int base = s * 16;
    float acc = 0.0f;
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        const uint32_t w0 = __shfl_sync(0xffffffffu, header[u], base);
        const uint32_t s_lo = __shfl_sync(0xffffffffu, header[u], base + (sbit >> 5));
        const uint32_t s_hi = __shfl_sync(0xffffffffu, header[u], base + (sbit >> 5) + 1);
        const uint32_t m_lo = __shfl_sync(0xffffffffu, header[u], base + (mbit >> 5));
        const uint32_t m_hi = __shfl_sync(0xffffffffu, header[u], base + (mbit >> 5) + 1);
        const float d = __half2float(__ushort_as_half(uint16_t(w0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(w0 >> 16)));
        const float a = d * float(__funnelshift_r(s_lo, s_hi, sbit & 31) & 31u);
        const float m = dmin * float(__funnelshift_r(m_lo, m_hi, mbit & 31) & 31u);
        const float4* xp = reinterpret_cast<const float4*>(x + size_t(sb + 2 * u + s) * 256 + g * 16);
        const float4 r0 = xp[0], r1 = xp[1];
        const half2* h0 = reinterpret_cast<const half2*>(&r0);
        const half2* h1 = reinterpret_cast<const half2*>(&r1);
        float sq = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(h0[i]);
            const unsigned byte = (codes[u].x >> (i * 8)) & 0xffu;
            sq = fmaf(float(byte & 15u), v.x, sq);
            sq = fmaf(float(byte >> 4), v.y, sq);
            sx += v.x + v.y;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(h1[i]);
            const unsigned byte = (codes[u].y >> (i * 8)) & 0xffu;
            sq = fmaf(float(byte & 15u), v.x, sq);
            sq = fmaf(float(byte >> 4), v.y, sq);
            sx += v.x + v.y;
        }
        acc = fmaf(a, sq, acc);
        acc = fmaf(-m, sx, acc);
    }
    return acc;
}

template<int RPB, int U>
__global__ void gemv_hq44_8b_kernel(const half* __restrict__ x, const uint8_t* __restrict__ w,
                                    half* __restrict__ out, int K, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + warp;
    if (row >= N) return;
    const int total = K / 256;
    const uint8_t* row_weights = w + size_t(row) * total * hqs_v4::BLOCK_BYTES;
    float acc = 0.0f;
    int sb = 0;
    for (; sb + 2 * U <= total; sb += 2 * U) acc += hq44_pairs<U>(row_weights, x, sb, lane);
    for (; sb + 2 <= total; sb += 2) acc += hq44_pairs<1>(row_weights, x, sb, lane);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = __float2half(acc);
}

template<int RPB, int U>
static void launch_8b(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t st) {
    gemv_hq44_8b_kernel<RPB, U><<<(N + RPB - 1) / RPB, RPB * 32, 0, st>>>(in, w, out, K, N);
}

using Fn = void (*)(const half*, const uint8_t*, half*, int, int, cudaStream_t);
struct Variant { const char* name; Fn fn; };

int main() {
    struct Shape { const char* name; int N, K; };
    const Shape shapes[] = {{"gate/up 12288x4096", 12288, 4096}, {"down 4096x12288", 4096, 12288},
                            {"qkv lineal 8192x4096", 8192, 4096}, {"o 4096x4096", 4096, 4096},
                            {"kv 1024x4096", 1024, 4096}, {"lm_head 248320x4096", 248320, 4096}};
    const Variant variants[] = {
        {"prod 1x8u4", hqs_v4::launch_gemv2<1, 8, 4>}, {"prod 2x8u2", hqs_v4::launch_gemv2<2, 8, 2>},
        {"prod 2x4u2", hqs_v4::launch_gemv2<2, 4, 2>}, {"prod 4x2u2", hqs_v4::launch_gemv2<4, 2, 2>},
        {"8B r8u2", launch_8b<8, 2>}, {"8B r8u4", launch_8b<8, 4>}, {"8B r4u4", launch_8b<4, 4>},
        {"8B r8u8", launch_8b<8, 8>},
    };
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, L2 %d MB\n", prop.name, prop.l2CacheSize >> 20);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    unsigned* sink;
    CK(cudaMalloc(&sink, 4));

    for (const Shape& sh : shapes) {
        const size_t bytes = size_t(sh.N) * (sh.K / 256) * hqs_v4::BLOCK_BYTES;
        // Copias suficientes para pasar de 3 veces la L2 entre una lectura y la siguiente.
        const int copies = int(std::max<size_t>(2, (size_t(prop.l2CacheSize) * 3) / bytes + 1));
        std::vector<uint8_t> host(bytes);
        unsigned seed = 12345;
        for (size_t i = 0; i < bytes; ++i) { seed = seed * 1103515245u + 12345u; host[i] = uint8_t(seed >> 16); }
        // Cabeceras con escalas FP16 razonables para que el resultado sea finito.
        for (size_t b = 0; b < bytes / hqs_v4::BLOCK_BYTES; ++b) {
            const uint16_t d = 0x2000, dm = 0x1c00;
            std::memcpy(&host[b * hqs_v4::BLOCK_BYTES], &d, 2);
            std::memcpy(&host[b * hqs_v4::BLOCK_BYTES + 2], &dm, 2);
        }
        std::vector<uint8_t*> w(copies);
        for (auto& p : w) { CK(cudaMalloc(&p, bytes)); CK(cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice)); }
        std::vector<half> hx(sh.K);
        for (int i = 0; i < sh.K; ++i) hx[i] = __float2half(float((i * 37) % 101 - 50) / 64.0f);
        half *x, *out, *ref;
        CK(cudaMalloc(&x, sh.K * 2));
        CK(cudaMalloc(&out, sh.N * 2));
        CK(cudaMalloc(&ref, sh.N * 2));
        CK(cudaMemcpy(x, hx.data(), sh.K * 2, cudaMemcpyHostToDevice));
        hqs_v4::launch_gemv2<1, 8, 4>(x, w[0], ref, sh.K, sh.N, st);
        std::vector<half> href(sh.N), hout(sh.N);
        CK(cudaMemcpy(href.data(), ref, sh.N * 2, cudaMemcpyDeviceToHost));

        const int reps = std::max(20, int(400e6 / bytes));
        auto time_it = [&](auto&& launch) {
            for (int i = 0; i < copies; ++i) launch(i);
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(e0, st));
            for (int r = 0; r < reps; ++r) launch(r % copies);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return double(bytes) * reps / (ms * 1e-3) / 1e9;
        };
        std::printf("\n%-22s %6.1f MB, %d copias\n", sh.name, bytes / 1e6, copies);
        const double ceiling = time_it([&](int i) {
            read_only_kernel<<<prop.multiProcessorCount * 8, 256, 0, st>>>(
                reinterpret_cast<const uint4*>(w[i]), bytes / 16, sink);
        });
        std::printf("  %-12s %7.1f GB/s\n", "solo leer", ceiling);
        for (const Variant& v : variants) {
            const double gbs = time_it([&](int i) { v.fn(x, w[i], out, sh.K, sh.N, st); });
            v.fn(x, w[0], out, sh.K, sh.N, st);
            CK(cudaMemcpy(hout.data(), out, sh.N * 2, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (int i = 0; i < sh.N; ++i) {
                const double a = __half2float(hout[i]), b = __half2float(href[i]);
                worst = std::max(worst, std::abs(a - b) / std::max(1.0, std::abs(b)));
            }
            std::printf("  %-12s %7.1f GB/s  %5.1f %%  dif.max %.2e\n", v.name, gbs, 100 * gbs / ceiling, worst);
        }
        for (auto p : w) CK(cudaFree(p));
        CK(cudaFree(x));
        CK(cudaFree(out));
        CK(cudaFree(ref));
    }
    return 0;
}
