// GlimmerAttentionTest: la atención de unas pocas filas (kernels/models/glimmer_attention.cu) contra la CPU en FP64, sin
// modelo: toda la conversación, con ventana, con el anillo dado la vuelta y sin máscara; K/V en FP16 y en 8 bits.
// `bench` la compara en tiempo con la de prefill.
#include "kernels_attention.hpp"
#include "kernels_glimmer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace helios::kernels;

namespace {

constexpr int D = 128;

template <typename T>
struct Gpu {
    T* ptr = nullptr;
    size_t count;
    explicit Gpu(size_t n) : count(n) { cudaMalloc(&ptr, n * sizeof(T)); cudaMemset(ptr, 0, n * sizeof(T)); }
    ~Gpu() { cudaFree(ptr); }
    Gpu(const Gpu&) = delete;
    void write(const std::vector<T>& v) { cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> read() const { std::vector<T> v(count); cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};

std::vector<half> normal(size_t n, float scale) {
    static std::mt19937 rng(7);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v) x = __float2half(d(rng));
    return v;
}

struct Case { const char* name; int rows, past, heads, kv, window, slots; bool full; };

struct Setup {
    Gpu<half> q, k, v, out;
    Gpu<uint8_t> k8, v8, work;
    explicit Setup(const Case& c)
        : q(size_t(c.rows) * c.heads * D), k(size_t(c.slots) * c.kv * D), v(k.count), out(q.count), k8(k.count / 256 * 272), v8(k8.count),
          work(glimmer_few_rows_workspace_bytes(c.heads)) {
        q.write(normal(q.count, 1.0f));
        k.write(normal(k.count, 1.0f));
        v.write(normal(v.count, 1.0f));
        launch_kv8_store(k.ptr, v.ptr, k8.ptr, v8.ptr, c.slots, c.kv, D, c.slots, 0, nullptr, nullptr);
    }
};

bool check(const Case& c, bool eight) {
    Setup s(c);
    const float scale = 0.3f;   // con filas de norma ~11, puntuaciones de ±40: el máximo cambia de trozo en trozo
    const bool ran = eight ? launch_glimmer_few_rows(s.q.ptr, s.k8.ptr, s.v8.ptr, s.out.ptr, s.work.ptr, c.rows, c.past, c.heads, c.kv, scale, c.window, c.slots, c.full, nullptr)
                           : launch_glimmer_few_rows(s.q.ptr, s.k.ptr, s.v.ptr, s.out.ptr, s.work.ptr, c.rows, c.past, c.heads, c.kv, scale, c.window, c.slots, c.full, nullptr);
    if (eight) {   // la CPU parte de lo que hay en la caché
        launch_kv8_expand(s.k8.ptr, s.k.ptr, c.slots, c.kv * D, nullptr);
        launch_kv8_expand(s.v8.ptr, s.v.ptr, c.slots, c.kv * D, nullptr);
    }
    const auto q = s.q.read(), k = s.k.read(), v = s.v.read(), out = s.out.read();
    double error = 0, norm = 0;
    for (int r = 0; r < c.rows; r++)
        for (int h = 0; h < c.heads; h++) {
            const int pos = c.past + r, last = c.full ? c.past + c.rows - 1 : pos, kvh = h / (c.heads / c.kv);
            const int first = std::max({0, c.past + c.rows - c.slots, c.window ? pos - c.window + 1 : 0});
            std::vector<double> p(last - first + 1);
            double top = -1e300, sum = 0;
            const auto at = [&](int key) { return (size_t(key % c.slots) * c.kv + kvh) * D; };
            for (int key = first; key <= last; key++) {
                double dot = 0;
                for (int i = 0; i < D; i++) dot += double(__half2float(q[(size_t(r) * c.heads + h) * D + i])) * __half2float(k[at(key) + i]);
                p[key - first] = dot * scale;
                top = std::max(top, dot * scale);
            }
            for (double& x : p) sum += x = std::exp(x - top);
            for (int i = 0; i < D; i++) {
                double want = 0;
                for (int key = first; key <= last; key++) want += p[key - first] * __half2float(v[at(key) + i]);
                want /= sum;
                const double got = __half2float(out[(size_t(r) * c.heads + h) * D + i]);
                error += (got - want) * (got - want);
                norm += want * want;
            }
        }
    const double relative = std::sqrt(error / norm);
    const bool ok = ran && relative < 2e-3;
    std::printf("%-34s %-6s %.1e %s\n", c.name, eight ? "8 bits" : "FP16", relative, ok ? "ok" : "MAL");
    return ok;
}

void bench(int heads, int kv) {
    for (const int past : {500, 2048, 8000, 21000, 60000}) {
        const Case c{"", 16, past, heads, kv, 0, past + 16, false};
        Setup s(c);
        const auto time = [&](auto run) {
            for (int i = 0; i < 3; i++) run();
            cudaEvent_t a, b;
            cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            for (int i = 0; i < 20; i++) run();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return ms / 20;
        };
        const float scale = 0.09f;
        std::printf("%6d claves: 8 bits %.3f ms (prefill %.3f), FP16 %.3f (prefill %.3f)\n", past + 16,
            time([&] { launch_glimmer_few_rows(s.q.ptr, s.k8.ptr, s.v8.ptr, s.out.ptr, s.work.ptr, 16, past, heads, kv, scale, 0, c.slots, false, nullptr); }),
            time([&] { launch_attention_prefill_flash_kv8(s.q.ptr, s.k8.ptr, s.v8.ptr, s.out.ptr, 16, past, heads, kv, D, scale, 0, nullptr, c.slots, 0, 0); }),
            time([&] { launch_glimmer_few_rows(s.q.ptr, s.k.ptr, s.v.ptr, s.out.ptr, s.work.ptr, 16, past, heads, kv, scale, 0, c.slots, false, nullptr); }),
            time([&] { launch_attention_prefill_flash_fp16(s.q.ptr, s.k.ptr, s.v.ptr, s.out.ptr, 16, past, heads, kv, D, c.slots, scale, 0, nullptr, c.slots, 0, 0); }));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "bench")) {
        bench(argc > 3 ? std::atoi(argv[2]) : 48, argc > 3 ? std::atoi(argv[3]) : 2);
        return 0;
    }
    bool ok = true;
    for (const Case& c : {Case{"al empezar", 16, 0, 8, 2, 0, 512, false}, Case{"menos filas", 5, 77, 8, 2, 0, 512, false},
                          Case{"muchos trozos", 16, 9001, 8, 2, 0, 9100, false}, Case{"ventana", 16, 3000, 8, 2, 2048, 4000, false},
                          Case{"ventana y anillo dado la vuelta", 16, 7003, 8, 2, 2048, 2560, false},
                          Case{"sin máscara", 16, 1500, 16, 4, 0, 2000, true},
                          Case{"dos cabezas por grupo", 16, 1500, 4, 2, 0, 2000, false}, Case{"seis por grupo", 16, 700, 12, 2, 64, 1000, false}})
        for (const bool eight : {false, true}) ok = check(c, eight) && ok;
    return ok ? 0 : 1;
}
