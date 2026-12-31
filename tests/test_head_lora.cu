// La LoRA de la cabeza (kernels/matmul/head_lora.cu) contra una cuenta en CPU en FP64, sin modelo (HeadLoraTest):
// tamaños que no son múltiplo del bloque, varias filas y dos veces seguidas con los mismos bits.
#include "kernels_matmul.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using helios::kernels::launch_head_lora;

namespace {

std::mt19937 rng(11);

std::vector<half> noise(size_t n, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v) x = __float2half(normal(rng));
    return v;
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

bool check(int rows, int K, int N, int rank) {
    const std::vector<half> x = noise(size_t(rows) * K, 1.0f), down = noise(size_t(rank) * K, 0.05f), up = noise(size_t(rank) * N, 0.5f),
                            logits = noise(size_t(rows) * N, 6.0f);
    half *gx = upload(x), *gd = upload(down), *gu = upload(up);
    float* mid = upload(std::vector<float>(size_t(rows) * rank));
    std::vector<half> out[2];
    for (auto& o : out) {
        half* y = upload(logits);
        launch_head_lora(gx, gd, gu, mid, y, rows, K, N, rank);
        o.resize(logits.size());
        cudaMemcpy(o.data(), y, o.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaFree(y);
    }
    for (void* p : {(void*)gx, (void*)gd, (void*)gu, (void*)mid}) cudaFree(p);
    if (cudaGetLastError() != cudaSuccess) { std::printf("error de CUDA\n"); return false; }

    double worst = 0, moved = 0;
    bool same = true;
    for (int m = 0; m < rows; ++m) {
        std::vector<double> z(rank, 0.0);
        for (int r = 0; r < rank; ++r)
            for (int k = 0; k < K; ++k) z[r] += double(__half2float(x[size_t(m) * K + k])) * __half2float(down[size_t(r) * K + k]);
        for (int n = 0; n < N; ++n) {
            double delta = 0;
            for (int r = 0; r < rank; ++r) delta += z[r] * __half2float(up[size_t(r) * N + n]);
            const size_t i = size_t(m) * N + n;
            const double want = __half2float(logits[i]) + delta, got = __half2float(out[0][i]);
            // Medio paso de FP16 en el resultado, y las sumas en FP32.
            worst = std::max(worst, std::abs(got - want) / std::max(1.0, std::abs(want)));
            moved = std::max(moved, std::abs(delta));
            same = same && __half2float(out[1][i]) == __half2float(out[0][i]);
        }
    }
    const bool ok = worst < 6e-4 && moved > 0.05 && same;
    std::printf("%s filas %d, ancho %d, palabras %d, rango %d: error %.2g\n", ok ? "bien" : "MAL ", rows, K, N, rank, worst);
    return ok;
}

}  // namespace

int main() {
    bool ok = check(1, 2048, 248320, 37);
    ok = check(1, 512, 1000, 1) && ok;
    ok = check(3, 777, 2049, 5) && ok;
    ok = check(64, 256, 4096, 16) && ok;
    return ok ? 0 : 1;
}
