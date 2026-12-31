// FQ4MatmulTest: launch_matmul_fq4 (los 4 bits de Muse Glimmer con la entrada en INT8) contra la CPU, escrita desde
// la descripción del formato (docs/HNFV10.md §29 del conversor y qat_quantization_spec.json del modelo).
//
// Sin argumentos usa pesos al azar. Con `<fichero> <offset> <N> <K>`, un tensor fq4_g256 de verdad.
#include "kernels_matmul.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

using namespace helios::kernels;

namespace {

float at(const std::vector<half>& v, size_t i) { return __half2float(v[i]); }

std::vector<uint8_t> random_weights(int N, int K, std::mt19937& rng) {
    const size_t codes = size_t(N) * K / 2, groups = size_t(N) * K / 256;
    std::vector<uint8_t> w(codes + groups * 4);
    for (size_t i = 0; i < codes; i++) w[i] = uint8_t(rng());
    std::uniform_real_distribution<float> scale(0.001f, 0.005f), offset(-9.5f, -5.5f);
    for (size_t g = 0; g < groups; g++) {
        const half pair[2] = {__float2half(scale(rng)), __float2half(offset(rng))};
        std::memcpy(w.data() + codes + 4 * g, pair, 4);
    }
    return w;
}

bool check(const std::vector<uint8_t>& w, int M, int K, int N, std::mt19937& rng) {
    std::normal_distribution<float> normal;
    std::vector<half> x(size_t(M) * K), y(size_t(M) * N);
    for (auto& v : x) v = __float2half(normal(rng));
    std::fill(x.begin(), x.begin() + K, __float2half(M > 1 ? 0.0f : 0.25f));   // una fila a cero no puede dar NaN
    uint8_t* dw; half *dx, *dy; void* input;
    // Una fila de guarda detrás de la salida: el kernel no puede escribir en ella.
    const half mark = __float2half(123.0f);
    std::vector<half> guard(N, mark);
    if (cudaMalloc(&dw, w.size()) || cudaMalloc(&dx, x.size() * 2) || cudaMalloc(&dy, (y.size() + N) * 2) ||
        cudaMalloc(&input, fq4_input_bytes(M, K))) return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dy + y.size(), guard.data(), guard.size() * 2, cudaMemcpyHostToDevice);
    launch_quantize_fq4_input(dx, input, M, K);
    launch_matmul_fq4(input, dw, dy, M, K, N);
    cudaMemcpy(guard.data(), dy + y.size(), guard.size() * 2, cudaMemcpyDeviceToHost);
    bool ok = cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    for (half g : guard) ok = ok && __half2float(g) == 123.0f;
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(input);

    const size_t G = K / 256, stride = size_t(K) / 2;
    const half* pairs = reinterpret_cast<const half*>(w.data() + size_t(N) * stride);
    double error = 0, total = 0;
    std::vector<int> a(K);
    for (int m = 0; m < M; m++) {
        float peak = 0;
        for (int k = 0; k < K; k++) peak = std::max(peak, std::fabs(at(x, size_t(m) * K + k)));
        const float scale = __half2float(__float2half(std::max(peak / 127.0f, 5.9604644775390625e-8f)));
        for (int k = 0; k < K; k++) a[k] = int(std::clamp(std::nearbyintf(at(x, size_t(m) * K + k) / scale), -127.0f, 127.0f));
        for (int n = 0; n < N; n += std::max(1, N / 97)) {
            double sum = 0;
            for (size_t g = 0; g < G; g++) {
                long dot = 0, group = 0;
                for (size_t k = g * 256; k < (g + 1) * 256; k++) {
                    dot += ((w[n * stride + k / 2] >> (4 * (k & 1))) & 15) * a[k];
                    group += a[k];
                }
                sum += double(__half2float(pairs[2 * (n * G + g)])) * (dot + double(__half2float(pairs[2 * (n * G + g) + 1])) * group);
            }
            const double difference = sum * scale - at(y, size_t(m) * N + n);
            error += difference * difference;
            total += sum * scale * sum * scale;
        }
    }
    const double relative = std::sqrt(error / total);
    // El redondeo de la salida a FP16 es 2-3e-4. Las tandas largas van por cuBLAS, que acumula en FP16: 2-5e-3.
    ok = ok && relative < (M >= 160 ? 1e-2 : 6e-4);
    std::printf("%s M=%d K=%d N=%d: error relativo %.1e\n", ok ? "ok  " : "FAIL", M, K, N, relative);
    return ok;
}

// La tabla de embebidos: cada fila descomprimida a FP16, bit a bit.
bool check_embedding(int V, int D, std::mt19937& rng) {
    const std::vector<uint8_t> w = random_weights(V, D, rng);
    const std::vector<int32_t> ids{0, V - 1, V / 2, 0, 7};
    std::vector<half> y(ids.size() * D);
    uint8_t* dw; int32_t* di; half* dy;
    if (cudaMalloc(&dw, w.size()) || cudaMalloc(&di, ids.size() * 4) || cudaMalloc(&dy, y.size() * 2)) return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    launch_embedding_fq4(di, dw, dy, 1, int(ids.size()), V, D);
    bool ok = cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess && cudaGetLastError() == cudaSuccess;
    cudaFree(dw); cudaFree(di); cudaFree(dy);
    const half* pairs = reinterpret_cast<const half*>(w.data() + size_t(V) * D / 2);
    size_t different = 0;
    for (size_t i = 0; i < ids.size(); i++)
        for (int d = 0; d < D; d++) {
            const size_t row = size_t(ids[i]), pair = 2 * (row * (D / 256) + d / 256);
            const int code = (w[row * D / 2 + d / 2] >> (4 * (d & 1))) & 15;
            const half expected = __float2half(__half2float(pairs[pair]) * (float(code) + __half2float(pairs[pair + 1])));
            different += std::memcmp(&expected, &y[i * D + d], 2) != 0;
        }
    ok = ok && different == 0;
    std::printf("%s tabla de embebidos %dx%d: %zu valores distintos\n", ok ? "ok  " : "FAIL", V, D, different);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::mt19937 rng(7);
    bool ok = true;
    if (argc == 5) {
        const int N = std::atoi(argv[3]), K = std::atoi(argv[4]);
        std::vector<uint8_t> w(size_t(N) * K / 256 * 132);
        std::ifstream file(argv[1], std::ios::binary);
        file.seekg(std::atoll(argv[2]));
        if (!file.read(reinterpret_cast<char*>(w.data()), w.size())) return 1;
        for (int M : {1, 16}) ok = check(w, M, K, N, rng) && ok;
        return ok ? 0 : 1;
    }
    const int shapes[][3] = {{1, 6656, 256}, {3, 4096, 6656}, {8, 6656, 4096}, {9, 6656, 256}, {16, 19968, 6656},
                             {16, 256, 8}, {17, 1024, 24}, {21, 6656, 4096}, {32, 512, 40},
                             // Tandas largas: descomprimir y cuBLAS.
                             {64, 6656, 4096}, {300, 4096, 6656}, {1024, 19968, 6656}, {1024, 6656, 256}};
    for (const auto& s : shapes) ok = check(random_weights(s[2], s[1], rng), s[0], s[1], s[2], rng) && ok;
    ok = check_embedding(64, 6656, rng) && ok;
    return ok ? 0 : 1;
}
