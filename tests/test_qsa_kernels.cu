// La elección del indexador QSA y el flash decode que solo lee lo elegido (QsaKernelTest), sin modelo:
//
// - launch_qsa_select: con las puntuaciones que deja en la GPU, la máscara tiene que ser la de los
//   `keep` mejores, con los empates en el umbral por orden de grupo, y la lista del decode, esos
//   mismos grupos en orden. Hay grupos repetidos y grupos a cero para que haya empates de verdad. Una tanda de filas
//   (prefill) tiene que dar en cada fila la máscara de esa fila sola.
// - launch_attention_flash_decode_dp con la lista: contra una atención en FP64 sobre las claves de
//   los grupos elegidos y las del grupo sin completar, y con la lista [0, 0] (se miran todas) contra
//   la de todo el contexto. En CUDA Graph capturado una vez, como en el motor.
#include "kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios::kernels;

namespace {

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template <class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(cudaMalloc(&p, count * sizeof(T))); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        ck(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
float rnd(uint32_t& s) { s = 1664525u * s + 1013904223u; return float((s >> 8) & 65535) / 32768.f - 1.f; }

constexpr int kHeads = 4, kDim = 64, kRatio = 4, kKeep = 16;

// Los `keep` mejores por puntuación, y entre iguales los de grupo menor.
std::vector<int> best(const std::vector<float>& scores, int G) {
    std::vector<int> order(G);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
    order.resize(kKeep);
    std::sort(order.begin(), order.end());
    return order;
}

bool check_select() {
    const int max_groups = 4096, words = 1 + (max_groups + 31) / 32, rows = 5;
    uint32_t seed = 11;
    std::vector<float> c(size_t(max_groups) * kDim), q(size_t(rows) * kHeads * kDim);
    for (int g = 0; g < max_groups; ++g)
        for (int d = 0; d < kDim; ++d) {
            // Uno de cada tres grupos repite la clave de otro: empates exactos en la puntuación.
            const int from = g % 3 == 2 ? (g * 7) % (g + 1) : g;
            c[size_t(g) * kDim + d] = from == g ? rnd(seed) : c[size_t(from) * kDim + d];
            // Y uno de cada cinco puntúa 0: con 17 grupos, dos de los tres ceros entran empatados en el umbral.
            if (g % 5 == 4) c[size_t(g) * kDim + d] = 0.f;
        }
    for (auto& x : q) x = rnd(seed);
    Device<float> dq(q.size()), dc(c.size()), scores(size_t(64) * max_groups);
    Device<uint32_t> mask(size_t(rows) * words), one(words);
    Device<int> list(kKeep + 2);
    dq.put(q);
    dc.put(c);
    bool ok = true;
    for (int pos : {3, 10, 63, 64, 67, 200, 1001, 4095, 4 * max_groups - 1 - rows}) {
        // Una tanda de `rows` filas desde `pos` y cada fila sola (decode, con lista).
        launch_qsa_select(dq.p, dc.p, scores.p, 64, max_groups, mask.p, nullptr, rows, kHeads, kDim, kRatio, kKeep,
                          words, pos, nullptr, nullptr);
        const auto batch = mask.get(size_t(rows) * words);
        for (int r = 0; r < rows; ++r) {
            launch_qsa_select(dq.p + size_t(r) * kHeads * kDim, dc.p, scores.p, 64, max_groups, one.p, list.p, 1,
                              kHeads, kDim, kRatio, kKeep, words, pos + r, nullptr, nullptr);
            const auto m = one.get(words);
            const auto l = list.get(kKeep + 2);
            const int G = (pos + r + 1) / kRatio;
            std::vector<int> want;
            if (G > kKeep) want = best(scores.get(G), G);
            std::vector<int> from_mask;
            for (int g = 0; g < (m[0] ? G : 0); ++g)
                if ((m[1 + g / 32] >> (g % 32)) & 1u) from_mask.push_back(g);
            const std::vector<int> from_list(l.begin() + 2, l.begin() + 2 + l[1]);
            const bool same_batch = std::equal(m.begin(), m.begin() + 1 + (m[0] ? (G + 31) / 32 : 0),
                                               batch.begin() + size_t(r) * words);
            const bool pass = m[0] == uint32_t(G > kKeep ? G : 0) && l[0] == int(m[0]) && from_mask == want &&
                              from_list == want && same_batch;
            ok &= pass;
            if (!pass)
                std::printf("selección pos=%d fila=%d G=%d: máscara %zu, lista %d, esperados %zu, tanda %s FAIL\n",
                            pos, r, G, from_mask.size(), l[1], want.size(), same_batch ? "igual" : "distinta");
        }
    }
    std::printf("selección: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// La atención de una consulta sobre `keys` posiciones, en FP64.
void reference(const std::vector<half>& q, const std::vector<half>& k, const std::vector<half>& v,
               const std::vector<int>& keys, std::vector<double>& out, int heads, int kvh, int hd, float scale) {
    std::vector<double> s(keys.size());
    for (int h = 0; h < heads; ++h) {
        const int kh = h / (heads / kvh);
        double mx = -1e300;
        for (size_t i = 0; i < keys.size(); ++i) {
            const size_t base = (size_t(keys[i]) * kvh + kh) * hd;
            double dot = 0;
            for (int d = 0; d < hd; ++d) dot += double(__half2float(q[size_t(h) * hd + d])) * __half2float(k[base + d]);
            s[i] = dot * scale;
            mx = std::max(mx, s[i]);
        }
        double sum = 0;
        for (auto& x : s) { x = std::exp(x - mx); sum += x; }
        for (int d = 0; d < hd; ++d) {
            double acc = 0;
            for (size_t i = 0; i < keys.size(); ++i)
                acc += s[i] * __half2float(v[(size_t(keys[i]) * kvh + kh) * hd + d]);
            out[size_t(h) * hd + d] = acc / sum;
        }
    }
}

bool check_decode() {
    // Las capas de atención del Qwen4 35B: 16 cabezas, 2 de K/V, 256 por cabeza.
    const int heads = 16, kvh = 2, hd = 256, slots = 16384, splits = 64, min_chunk = 64, keep = 512;
    const size_t qn = size_t(heads) * hd, kn = size_t(slots) * kvh * hd;
    uint32_t seed = 5;
    std::vector<half> q(qn), k(kn), v(kn);
    for (auto& x : q) x = __float2half(rnd(seed) * 2.f);
    for (auto& x : k) x = __float2half(rnd(seed) * 2.f);
    for (auto& x : v) x = __float2half(rnd(seed));
    Device<half> dq(qn), dk(kn), dv(kn), dout(qn);
    Device<int32_t> dlen(1);
    Device<int> dlist(keep + 2);
    Device<float> work(attention_flash_decode_workspace_bytes(heads, hd, splits) / sizeof(float));
    dq.put(q);
    dk.put(k);
    dv.put(v);
    const float scale = 1.f / std::sqrt(float(hd));
    cudaStream_t st;
    ck(cudaStreamCreate(&st));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch_attention_flash_decode_dp(dq.p, dk.p, dv.p, dout.p, work.p, dlen.p, heads, kvh, hd, scale, 0, slots,
                                     splits, min_chunk, st, dlist.p, kRatio);
    ck(cudaStreamEndCapture(st, &graph));
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    bool ok = true;
    std::vector<double> exact(qn);
    for (int len : {1, 5, 2048, 2051, 2052, 3000, 9999, 16384}) {
        const int G = len / kRatio;
        std::vector<int> list = {0, 0}, keys;
        if (G > keep) {
            // `keep` grupos al azar, en orden, y el grupo sin completar.
            std::vector<int> all(G);
            std::iota(all.begin(), all.end(), 0);
            for (int i = 0; i < keep; ++i) std::swap(all[i], all[i + int((rnd(seed) + 1.f) * 0.5f * float(G - i - 1))]);
            all.resize(keep);
            std::sort(all.begin(), all.end());
            list = {G, keep};
            for (int g : all) {
                list.push_back(g);
                for (int j = 0; j < kRatio; ++j) keys.push_back(g * kRatio + j);
            }
            for (int p = G * kRatio; p < len; ++p) keys.push_back(p);
        } else {
            for (int p = 0; p < len; ++p) keys.push_back(p);
        }
        dlist.put(list);
        ck(cudaMemcpy(dlen.p, &len, 4, cudaMemcpyHostToDevice));
        ck(cudaGraphLaunch(exec, st));
        ck(cudaStreamSynchronize(st));
        const auto out = dout.get(qn);
        reference(q, k, v, keys, exact, heads, kvh, hd, scale);
        double err = 0;
        for (size_t i = 0; i < qn; ++i) {
            const double f = __half2float(out[i]);
            err = std::isfinite(f) ? std::max(err, std::fabs(f - exact[i])) : INFINITY;
        }
        const bool pass = err <= 2e-3;   // salida FP16: unos pocos ulp cerca de 1
        ok &= pass;
        std::printf("decode len=%5d claves=%5zu error=%.2e %s\n", len, keys.size(), err, pass ? "OK" : "FAIL");
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    return ok;
}

// Con `bench`: lo que tarda la elección de una fila del decode con el indexador del Qwen4 35B (4 cabezas
// de 128, 512 grupos de 4) según los grupos que haya.
void bench_select() {
    const int heads = 4, dim = 128, keep = 512, max_groups = 32768, words = 1 + max_groups / 32;
    uint32_t seed = 3;
    std::vector<float> c(size_t(max_groups) * dim), q(size_t(heads) * dim);
    for (auto& x : c) x = rnd(seed);
    for (auto& x : q) x = rnd(seed);
    Device<float> dq(q.size()), dc(c.size()), scores(size_t(64) * max_groups);
    Device<uint32_t> mask(words);
    Device<int> list(keep + 2);
    dq.put(q);
    dc.put(c);
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    for (int groups : {4096, 8192, 16384, 32767}) {
        const auto run = [&] {
            launch_qsa_select(dq.p, dc.p, scores.p, 64, max_groups, mask.p, list.p, 1, heads, dim, kRatio, keep,
                              words, groups * kRatio, nullptr, nullptr);
        };
        run();
        ck(cudaEventRecord(a));
        for (int i = 0; i < 50; ++i) run();
        ck(cudaEventRecord(b));
        ck(cudaEventSynchronize(b));
        float ms;
        ck(cudaEventElapsedTime(&ms, a, b));
        std::printf("elección con %5d grupos: %6.1f us\n", groups, ms * 1000.f / 50);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "bench") {
            bench_select();
            return 0;
        }
        const bool ok = check_select() & check_decode();
        std::printf(ok ? "PASS QsaKernelTest\n" : "FAIL QsaKernelTest\n");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("FAIL QsaKernelTest: %s\n", e.what());
        return 1;
    }
}
