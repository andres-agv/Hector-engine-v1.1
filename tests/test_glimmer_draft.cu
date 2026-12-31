// GlimmerDraftKernelsTest: lo propio del borrador de Muse Glimmer (kernels/models/glimmer_draft.cu) contra la CPU, sin
// modelo: la convolución dentro del bloque, los mejores de cada fila (con empates y valores negativos) y el recorrido.
#include "kernels_glimmer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace helios::kernels;

namespace {

template <typename T>
struct Gpu {
    T* ptr = nullptr;
    size_t count;
    explicit Gpu(const std::vector<T>& v) : count(v.size()) {
        cudaMalloc(&ptr, count * sizeof(T));
        cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice);
    }
    ~Gpu() { cudaFree(ptr); }
    std::vector<T> read() const {
        std::vector<T> v(count);
        cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

std::mt19937 rng(5);

std::vector<half> normal(size_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v) x = __float2half(d(rng));
    return v;
}

float f(half h) { return __half2float(h); }

bool conv(int side, bool add) {
    const int T = 16, H = 512, taps = 2, group = 16, width = 2 * taps * (H / group);
    const auto x = normal(T * H, 1), delta = normal(T * width, 0.3f), base = normal(2 * taps * H, 0.5f);
    std::vector<float> residual(T * H, 0.25f);
    Gpu<half> gx(x), gd(delta), gb(base), out(std::vector<half>(T * H, __float2half(0)));
    Gpu<float> gr(residual);
    launch_draft_conv(gx.ptr, gd.ptr + side * taps * (H / group), gb.ptr + side * taps * H, add ? nullptr : out.ptr, add ? gr.ptr : nullptr, T, H,
                      taps, group, width, nullptr);
    const auto y16 = out.read();
    const auto y32 = gr.read();
    double worst = 0;
    for (int t = 0; t < T; t++)
        for (int c = 0; c < H; c++) {
            double want = add ? 0.25 : 0;
            for (int j = 0; j < taps && j <= t; j++)
                want += (double(f(base[(side * taps + j) * H + c])) + f(delta[t * width + (side * taps + j) * (H / group) + c / group])) * f(x[(t - j) * H + c]);
            worst = std::max(worst, std::fabs(want - (add ? y32[t * H + c] : f(y16[t * H + c]))));
        }
    std::printf("convolución, lado %d, %s: %.1e\n", side, add ? "sumada" : "sola", worst);
    return worst < (add ? 1e-5 : 5e-3);
}

bool topk_and_select(int vocab) {
    const int rows = 15, k = 16, rank = 64;
    auto logits = normal(size_t(rows) * vocab, 3);
    for (int i = 0; i < vocab; i++) {
        logits[size_t(vocab) + i] = __float2half(float(i % 7));                    // muchos empates
        logits[size_t(2) * vocab + i] = __float2half(-1.0f - float(i % 1000));      // todos negativos
    }
    Gpu<half> g(logits);
    Gpu<int32_t> ids{std::vector<int32_t>(rows * k)}, path{std::vector<int32_t>(rows)}, anchor{std::vector<int32_t>{vocab - 1}};
    Gpu<float> values{std::vector<float>(rows * k)};
    launch_draft_topk(g.ptr, ids.ptr, values.ptr, rows, vocab, k, nullptr);
    const auto got = ids.read();
    const auto got_values = values.read();
    std::vector<int> order(vocab);
    for (int r = 0; r < rows; r++) {
        const half* row = logits.data() + size_t(r) * vocab;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return f(row[a]) != f(row[b]) ? f(row[a]) > f(row[b]) : a < b; });
        for (int i = 0; i < k; i++)
            if (got[r * k + i] != order[i] || got_values[r * k + i] != f(row[order[i]])) {
                std::printf("fila %d, puesto %d: %d y en la CPU %d\n", r, i, got[r * k + i], order[i]);
                return false;
            }
    }
    const auto state = normal(rows * rank, 1), before = normal(size_t(vocab) * rank, 1), after = normal(size_t(vocab) * rank, 1);
    Gpu<half> gs(state), gb(before), ga(after);
    launch_draft_select(anchor.ptr, ids.ptr, values.ptr, gs.ptr, gb.ptr, ga.ptr, path.ptr, rows, k, rank, nullptr);
    const auto chosen = path.read();
    int previous = vocab - 1, moved = 0;
    for (int r = 0; r < rows; r++) {
        int best = 0;
        double best_score = -1e30;
        for (int c = 0; c < k; c++) {
            double score = got_values[r * k + c];
            for (int i = 0; i < rank; i++)
                score += double(f(before[size_t(previous) * rank + i])) * f(state[r * rank + i]) * f(after[size_t(got[r * k + c]) * rank + i]);
            if (score > best_score) { best_score = score; best = c; }
        }
        previous = got[r * k + best];
        moved += best != 0;
        if (chosen[r] != previous) {
            std::printf("recorrido, fila %d: %d y en la CPU %d\n", r, chosen[r], previous);
            return false;
        }
    }
    std::printf("vocabulario %d: los %d mejores y el recorrido, como la CPU (%d de %d no son el primero)\n", vocab, k, moved, rows);
    return moved > 0;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
        std::printf("sin GPU\n");
        return 77;
    }
    const bool ok = conv(0, false) && conv(1, true) && topk_and_select(202048) && topk_and_select(2000) && cudaGetLastError() == cudaSuccess;
    std::printf(ok ? "ok\n" : "FALLA\n");
    return ok ? 0 : 1;
}
