// tools/bench/bench_gemv_hq31.cu
// Micro-banco del GEMV de hq31_g16 de decode con las formas del Qwen 3.5 9B.
//
// Compara el GEMV que elige el motor (launch_gemv_hq31_geometry, las tres geometrías) con las
// geometrías del GEMV nuevo (hq31_g16_gemv.cuh) y con un núcleo que solo lee los mismos bytes
// (el techo de la memoria). Cada medida rota entre copias de la matriz que juntas no caben en la
// L2, como en el decode. Escribe GB/s efectivos (bytes de pesos / tiempo).
#include "kernels/hq31_g16_gemv.cuh"
#include "kernels/kernels_matmul.hpp"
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

template<int G>
static void old_geometry(const half* in, const uint8_t* w, half* out, int K, int N, cudaStream_t st) {
    launch_gemv_hq31_geometry(G, true, in, w, out, K, N, st);
}

using Fn = void (*)(const half*, const uint8_t*, half*, int, int, cudaStream_t);
struct Variant { const char* name; Fn fn; };

int main() {
    struct Shape { const char* name; int N, K; };
    const Shape shapes[] = {{"gate/up 12288x4096", 12288, 4096}, {"down 4096x12288", 4096, 12288},
                            {"qkv lineal 8192x4096", 8192, 4096}, {"o 4096x4096", 4096, 4096},
                            {"kv 1024x4096", 1024, 4096}};
    const Variant variants[] = {
        {"antes 4x4", old_geometry<0>}, {"antes 2x8", old_geometry<1>}, {"antes 4x1", old_geometry<2>},
        {"1x8u1", hq31_g16::launch_gemv<1, 8, 1>}, {"1x8u2", hq31_g16::launch_gemv<1, 8, 2>},
        {"2x4u1", hq31_g16::launch_gemv<2, 4, 1>}, {"4x2u1", hq31_g16::launch_gemv<4, 2, 1>},
        {"4x2u2", hq31_g16::launch_gemv<4, 2, 2>},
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
        const size_t bytes = size_t(sh.N) * (sh.K / 256) * hq31_g16::BLOCK_BYTES;
        const int copies = int(std::max<size_t>(2, (size_t(prop.l2CacheSize) * 3) / bytes + 1));
        std::vector<uint8_t> host(bytes);
        unsigned seed = 12345;
        for (size_t i = 0; i < bytes; ++i) { seed = seed * 1103515245u + 12345u; host[i] = uint8_t(seed >> 16); }
        // Cabeceras con escalas FP16 razonables para que el resultado sea finito.
        for (size_t b = 0; b < bytes / hq31_g16::BLOCK_BYTES; ++b) {
            const uint16_t h[3] = {0x2000, 0x1c00, 0xa000};
            std::memcpy(&host[b * hq31_g16::BLOCK_BYTES], h, 6);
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
        old_geometry<0>(x, w[0], ref, sh.K, sh.N, st);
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
