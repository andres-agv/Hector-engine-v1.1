// El KV en 8 bits (kernels/attention/kv8.cuh), sin modelo: lo guardado contra la cuenta en CPU, bit a bit y dando la
// vuelta al anillo, y cada kernel que lo lee contra el mismo kernel en FP16 con los valores ya redondeados.
// "bench" mide además los dos.
#include "kernels.hpp"
#include "kv8.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios::kernels;

namespace {

std::mt19937 rng(9);
bool ok = true;

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

std::vector<half> noise(size_t n, float scale) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half(u(rng) * scale * (1.0f + float(i / 32 % 5)) * (i % 97 ? 1.0f : 6.0f));
    return v;
}

template <typename T> struct Gpu {
    T* p = nullptr;
    size_t n;
    explicit Gpu(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); ck(cudaMemset(p, 0, n * sizeof(T))); }
    explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { ck(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    ~Gpu() { cudaFree(p); }
    Gpu(const Gpu&) = delete;
    std::vector<T> host() const { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};

void check(bool good, const std::string& what) {
    if (!good) ok = false;
    std::printf("%s %s\n", good ? "bien " : "FALLO", what.c_str());
}

// Lo que tiene que quedar guardado de una fila.
void encode(const half* x, uint8_t* out, int values) {
    for (int g = 0; g < values; g += 32) {
        float peak = 0.0f;
        for (int i = 0; i < 32; ++i) peak = std::max(peak, std::fabs(__half2float(x[g + i])));
        const float ideal = peak / 127.0f;
        half step = __float2half(ideal);
        if (__half2float(step) < ideal) step = __ushort_as_half(__half_as_ushort(step) + 1);
        *reinterpret_cast<half*>(out + kv8::step_at(g)) = step;
        const float s = __half2float(step);
        for (int i = 0; i < 32; ++i)
            out[kv8::code_at(g + i)] = uint8_t(128 + int(s > 0 ? std::round(__half2float(x[g + i]) / s) : 0.0f));
    }
}

void test_store(int kvh, int hd, int rows, int slots, int position, bool device_position) {
    const int values = kvh * hd;
    const size_t bytes = kv8::row_bytes(values);
    std::vector<half> k = noise(size_t(rows) * values, 1.0f), v = noise(size_t(rows) * values, 0.3f);
    for (int i = 0; i < 32; ++i) k[i] = __float2half(0.0f);   // un grupo a cero
    Gpu<half> dk(k), dv(v);
    Gpu<uint8_t> ck8(slots * bytes), cv8(slots * bytes);
    Gpu<int32_t> dp(std::vector<int32_t>{position});
    launch_kv8_store(dk.p, dv.p, ck8.p, cv8.p, rows, kvh, hd, slots, device_position ? 0 : position, device_position ? dp.p : nullptr, nullptr);
    std::vector<uint8_t> want_k(slots * bytes, 0), want_v(slots * bytes, 0);
    for (int r = 0; r < rows; ++r) {
        encode(&k[size_t(r) * values], &want_k[size_t((position + r) % slots) * bytes], values);
        encode(&v[size_t(r) * values], &want_v[size_t((position + r) % slots) * bytes], values);
    }
    check(ck8.host() == want_k && cv8.host() == want_v, "guardar " + std::to_string(kvh) + " x " + std::to_string(hd) + ", " +
          std::to_string(rows) + " filas en " + std::to_string(position) + " de " + std::to_string(slots));
}

double difference(const std::vector<half>& a, const std::vector<half>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = __half2float(a[i]), y = __half2float(b[i]);
        if (!(std::isfinite(x) && std::isfinite(y))) return INFINITY;
        num += (x - y) * (x - y); den += y * y;
    }
    return std::sqrt(num / den);
}

struct Geometry { const char* name; int heads, kvh, hd, window, slots; };

// La fila `past` en FP64 con los valores exactos de los códigos. Es la vara del decode: el FP16 con el que se compara
// redondea cada valor al expandirlo, y con puntuaciones grandes eso pesa más que lo que se quiere medir.
std::vector<double> exact_row(const Geometry& g, const std::vector<half>& q, const std::vector<uint8_t>& k8,
                              const std::vector<uint8_t>& v8, int past, double scale) {
    const size_t row = kv8::row_bytes(g.kvh * g.hd);
    const auto value = [&](const std::vector<uint8_t>& c, int p, int e) {
        const uint8_t* at = &c[size_t(p % g.slots) * row];
        return double(int(at[kv8::code_at(e)]) - 128) * __half2float(*reinterpret_cast<const half*>(at + kv8::step_at(e)));
    };
    std::vector<double> out(size_t(g.heads) * g.hd), s(past + 1);
    const int first = std::max({0, past + 1 - g.slots, g.window ? past + 1 - g.window : 0});
    for (int h = 0; h < g.heads; ++h) {
        const int at = h / (g.heads / g.kvh) * g.hd;
        double top = -1e300, sum = 0.0;
        for (int p = first; p <= past; ++p) {
            double d = 0.0;
            for (int j = 0; j < g.hd; ++j) d += double(__half2float(q[size_t(h) * g.hd + j])) * value(k8, p, at + j);
            top = std::max(top, s[p] = d * scale);
        }
        for (int p = first; p <= past; ++p) {
            const double w = std::exp(s[p] - top);
            sum += w;
            for (int j = 0; j < g.hd; ++j) out[size_t(h) * g.hd + j] += w * value(v8, p, at + j);
        }
        for (int j = 0; j < g.hd; ++j) out[size_t(h) * g.hd + j] /= sum;
    }
    return out;
}

double difference(const std::vector<half>& a, const std::vector<double>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = __half2float(a[i]) - b[i];
        num += d * d; den += b[i] * b[i];
    }
    return std::sqrt(num / den);
}

double time_us(const std::function<void()>& f) {
    std::vector<double> t;
    for (int i = 0; i < 40; ++i) {
        ck(cudaDeviceSynchronize());
        const auto a = std::chrono::steady_clock::now();
        for (int j = 0; j < 5; ++j) f();
        ck(cudaDeviceSynchronize());
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 5);
    }
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}

void test_readers(const Geometry& g, int past, int seq, bool bench) {
    const int values = g.kvh * g.hd;
    const std::vector<half> k = noise(size_t(g.slots) * values, 0.6f), v = noise(size_t(g.slots) * values, 0.5f);
    const std::vector<half> q = noise(size_t(seq) * g.heads * g.hd, 0.15f);
    Gpu<half> dq(q), dk(k), dv(v), a(q.size()), b(q.size());
    Gpu<uint8_t> k8(g.slots * kv8::row_bytes(values)), v8(g.slots * kv8::row_bytes(values));
    launch_kv8_store(dk.p, dv.p, k8.p, v8.p, g.slots, g.kvh, g.hd, g.slots, 0, nullptr, nullptr);
    launch_kv8_expand(k8.p, dk.p, g.slots, values, nullptr);
    launch_kv8_expand(v8.p, dv.p, g.slots, values, nullptr);
    const float scale = 1.0f / std::sqrt(float(g.hd));
    const auto compare = [&](const char* name, const std::function<bool()>& fp16, const std::function<bool()>& kv8) {
        ck(cudaMemset(a.p, 0, a.n * 2)); ck(cudaMemset(b.p, 0, b.n * 2));
        const bool r16 = fp16(), r8 = kv8();
        if (!r16 && !r8) return;
        ck(cudaDeviceSynchronize());
        double d = r16 && r8 ? difference(b.host(), a.host()) : INFINITY;
        char line[200];
        std::string text;
        if (seq == 1) {
            const std::vector<double> exact = exact_row(g, q, k8.host(), v8.host(), past, scale);
            const double d16 = difference(a.host(), exact);
            d = difference(b.host(), exact);
            std::snprintf(line, sizeof line, " de lo exacto (en FP16, %.1e)", d16);
            text = line;
        }
        std::snprintf(line, sizeof line, "%-10s %-15s %5d + %3d: diferencia %.1e", name, g.name, past, seq, d);
        text = line + text;
        if (bench) {
            const double t16 = time_us([&] { fp16(); }), t8 = time_us([&] { kv8(); });
            std::snprintf(line, sizeof line, " | FP16 %.1f us, 8 bits %.1f us (%.2fx)", t16, t8, t16 / t8);
            text += line;
        }
        check(d < 5e-4, text);
    };
    if (seq == 1) {
        constexpr int splits = 32;
        Gpu<float> partials(attention_flash_decode_workspace_bytes(g.heads, g.hd, splits) / 4);
        Gpu<int32_t> total(std::vector<int32_t>{past + 1});
        compare("decode", [&] { launch_attention_flash_decode_dp(dq.p, dk.p, dv.p, a.p, partials.p, total.p, g.heads, g.kvh, g.hd,
                                                                 scale, g.window, g.slots, splits, 64, nullptr); return true; },
                [&] { return launch_attention_flash_decode_kv8_dp(dq.p, k8.p, v8.p, b.p, partials.p, total.p, g.heads, g.kvh, g.hd,
                                                                  scale, g.window, g.slots, splits, 64, nullptr); });
        return;
    }
    {
        compare("flash", [&] { return launch_attention_prefill_flash_fp16(dq.p, dk.p, dv.p, a.p, seq, past, g.heads, g.kvh, g.hd,
                                                                          g.slots, scale, g.window, nullptr, g.slots); },
                [&] { return launch_attention_prefill_flash_kv8(dq.p, k8.p, v8.p, b.p, seq, past, g.heads, g.kvh, g.hd, scale,
                                                                g.window, nullptr, g.slots); });
    }
    compare("gemm", [&] { return launch_attention_prefill_gemm_fp16(dq.p, dk.p, dv.p, a.p, seq, past, g.heads, g.kvh, g.hd, g.slots,
                                                                    scale, g.window, nullptr, g.slots); },
            [&] { return launch_attention_prefill_gemm_kv8(dq.p, k8.p, v8.p, b.p, seq, past, g.heads, g.kvh, g.hd, g.slots, scale,
                                                           g.window, nullptr, g.slots); });
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    for (const bool device_position : {false, true}) {
        test_store(4, 256, 37, 64, 11, device_position);
        test_store(4, 256, 1, 64, 63, device_position);
        test_store(2, 128, 5, 16, 14, device_position);   // dos cabezas por bloque, dando la vuelta al anillo
        test_store(1, 512, 20, 48, 40, device_position);
    }
    const Geometry geometries[] = {
        {"qwen3.5-9b", 16, 4, 256, 0, 16896}, {"qwen3-8b", 32, 8, 128, 0, 16896}, {"e4b-global", 8, 2, 512, 0, 16896},
        {"e4b-local", 8, 2, 256, 512, 1536}, {"12b-global", 16, 1, 512, 0, 16896},
        {"glimmer", 32, 2, 128, 0, 16896}, {"glimmer-ventana", 32, 2, 128, 2048, 3072},
    };
    for (const Geometry& g : geometries) {
        for (const auto& [past, seq] : {std::pair<int, int>{0, 1}, {77, 1}, {900, 1}, {16000, 1}, {0, 12}, {3, 97}, {15900, 16}, {700, 512}, {15872, 512}}) {
            if (bench && past < 900 && !(past == 700)) continue;
            test_readers(g, past, seq, bench);
        }
    }
    std::printf(ok ? "PASS\n" : "FALLO\n");
    return ok ? 0 : 1;
}
