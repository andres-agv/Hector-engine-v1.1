// GlimmerVisionKernelsTest: lo propio de la visión de Muse Glimmer (kernels/models/glimmer_vision.cu y la preparación de
// glimmer_vision.cpp) contra la CPU, sin modelo.
#include "glimmer_vision.hpp"
#include "kernels_glimmer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace helios;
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

std::mt19937 rng(7);
float f(half h) { return __half2float(h); }

std::vector<half> normal(size_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v) x = __float2half(d(rng));
    return v;
}
std::vector<half> zeros(size_t n) { return std::vector<half>(n, __float2half(0)); }

bool report(const char* what, double worst, double limit) {
    std::printf("%s: %.2e (tope %.0e)\n", what, worst, limit);
    return worst <= limit;
}

float bf16(float v) {   // al par, como torch
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    const uint32_t low = bits & 0xFFFF;
    bits &= 0xFFFF0000u;
    if (low > 0x8000 || (low == 0x8000 && (bits >> 16 & 1))) bits += 0x10000;
    std::memcpy(&v, &bits, 4);
    return v;
}

bool dequant(bool four) {
    const int rows = 37, columns = 96, blocks = rows * columns / 32, bytes = four ? 20 : 34;
    std::vector<uint8_t> packed(size_t(blocks) * bytes);
    for (uint8_t& b : packed) b = uint8_t(rng());
    std::vector<half> want(size_t(rows) * columns);
    for (int b = 0; b < blocks; ++b) {
        uint8_t* block = packed.data() + b * bytes;
        const half scale = __float2half(0.01f + 0.0001f * float(b % 50)), low = __float2half(-0.1f - 0.001f * float(b % 30));
        std::memcpy(block, &scale, 2);
        if (four) std::memcpy(block + 2, &low, 2);
        for (int c = 0; c < 32; ++c) {
            const float v = four ? float(c % 2 ? block[4 + c / 2] >> 4 : block[4 + c / 2] & 15) * f(scale) + f(low) : float(int8_t(block[2 + c])) * f(scale);
            want[size_t(b) * 32 + c] = __float2half(bf16(v));
        }
    }
    Gpu<uint8_t> in(packed);
    Gpu<half> out(zeros(want.size()));
    launch_glimmer_vision_dequant(in.ptr, four, out.ptr, rows, columns, nullptr);
    const auto got = out.read();
    size_t bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += __half_as_ushort(got[i]) != __half_as_ushort(want[i]);
    return report(four ? "4 bits, pesos distintos" : "8 bits, pesos distintos", double(bad), 0);
}

bool norm_and_residual() {
    const int rows = 19, width = 1536;
    std::normal_distribution<float> d(3.0f, 500.0f);
    std::vector<float> x(size_t(rows) * width);
    for (float& v : x) v = d(rng);
    x[5] = 197628.0f;   // lo que llega a valer en la última capa: no cabe en FP16
    const auto weight = normal(width, 1), bias = normal(width, 0.5f), y = normal(x.size(), 20);
    Gpu<float> gx(x);
    Gpu<half> gw(weight), gb(bias), gy(y), out(zeros(x.size()));
    launch_glimmer_vision_norm(gx.ptr, gw.ptr, gb.ptr, out.ptr, rows, width, 1e-5f, nullptr);
    const auto got = out.read();
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int c = 0; c < width; ++c) mean += x[size_t(r) * width + c] / double(width);
        for (int c = 0; c < width; ++c) var += std::pow(x[size_t(r) * width + c] - mean, 2) / width;
        for (int c = 0; c < width; ++c) {
            const double want = (x[size_t(r) * width + c] - mean) / std::sqrt(var + 1e-5) * f(weight[c]) + f(bias[c]);
            worst = std::max(worst, std::fabs(f(got[size_t(r) * width + c]) - want) / (1 + std::fabs(want)));
        }
    }
    bool ok = report("norma", worst, 1e-3);
    launch_glimmer_vision_residual(gx.ptr, gy.ptr, gb.ptr, rows, width, 16.0f, nullptr);
    const auto sum = gx.read();
    worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double want = double(x[i]) + 16.0 * f(y[i]) + f(bias[i % width]);
        worst = std::max(worst, std::fabs(sum[i] - want) / (1 + std::fabs(want)));
    }
    return report("residuo", worst, 1e-5) && ok;
}

bool gelu() {
    const int rows = 9, width = 640;
    const auto x = normal(size_t(rows) * width, 2), bias = normal(width, 1);
    bool ok = true;
    for (const bool with : {true, false}) {
        Gpu<half> gx(x), gb(bias);
        launch_glimmer_vision_bias_gelu(gx.ptr, with ? gb.ptr : nullptr, rows, width, nullptr);
        const auto got = gx.read();
        double worst = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double v = f(x[i]) + (with ? f(bias[i % width]) : 0.0f);
            worst = std::max(worst, std::fabs(f(got[i]) - 0.5 * v * std::erfc(-v / std::sqrt(2.0))));
        }
        ok = report(with ? "GELU con sesgo" : "GELU", worst, 5e-3) && ok;
    }
    return ok;
}

bool heads(int count, int dim) {
    const int rows = 50, width = count * dim, half_dim = dim / 2;
    const auto x = normal(size_t(rows) * width, 1), bias = normal(width, 0.3f);
    std::vector<int32_t> positions(size_t(rows) * 2);
    for (int32_t& p : positions) p = int32_t(rng() % 128) + 1;
    Gpu<half> gx(x), gb(bias), out(zeros(size_t(rows) * count * 128)), back(zeros(x.size()));
    Gpu<int32_t> gp(positions);
    bool ok = true;
    for (const bool turn : {true, false}) {
        launch_glimmer_vision_heads(gx.ptr, gb.ptr, turn ? gp.ptr : nullptr, out.ptr, rows, count, dim, 10000.0f, nullptr);
        const auto got = out.read();
        double worst = 0;
        for (int r = 0; r < rows; ++r)
            for (int h = 0; h < count; ++h)
                for (int c = 0; c < 128; ++c) {
                    const auto at = [&](int k) { return double(f(x[size_t(r) * width + h * dim + k])) + f(bias[h * dim + k]); };
                    double want = 0;
                    if (c < dim) {
                        const int j = c % half_dim, quarter = half_dim / 2;
                        const double angle = turn ? positions[2 * r + (j >= quarter)] * std::pow(10000.0, -double(2 * (j % quarter)) / half_dim) : 0.0;
                        want = c < half_dim ? at(c) * std::cos(angle) - at(c + half_dim) * std::sin(angle)
                                            : at(c) * std::cos(angle) + at(c - half_dim) * std::sin(angle);
                    }
                    worst = std::max(worst, std::fabs(f(got[(size_t(r) * count + h) * 128 + c]) - want));
                }
        ok = report(turn ? "cabezas con RoPE" : "cabezas", worst, 4e-3) && ok;
    }
    launch_glimmer_vision_unpad(out.ptr, back.ptr, rows, count, dim, nullptr);
    const auto padded = out.read(), got = back.read();
    size_t bad = 0;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < count; ++h)
            for (int c = 0; c < dim; ++c)
                bad += __half_as_ushort(got[size_t(r) * width + h * dim + c]) != __half_as_ushort(padded[(size_t(r) * count + h) * 128 + c]);
    return report("quitar el relleno, distintos", double(bad), 0) && ok;
}

bool gather() {
    const int rows = 24, width = 70, taps = 4;
    const auto x = normal(size_t(rows) * taps * width, 1);
    std::vector<int32_t> order(size_t(rows) * taps);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    Gpu<half> gx(x), out(zeros(x.size()));
    Gpu<int32_t> go(order);
    launch_glimmer_vision_gather(gx.ptr, go.ptr, out.ptr, rows, width, taps, nullptr);
    const auto got = out.read();
    size_t bad = 0;
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < width; ++c)
            for (int s = 0; s < taps; ++s)
                bad += __half_as_ushort(got[size_t(t) * width * taps + c * taps + s]) != __half_as_ushort(x[size_t(order[t * taps + s]) * width + c]);
    return report("juntar los cuatro parches, distintos", double(bad), 0);
}

// Las rejillas de smart_resize de transformers, en tokens. Las cuadradas empatan y se queda la mayor.
bool grids() {
    GlimmerVisionConfig config;
    config.patch = 14; config.merge = 2; config.frames = 2; config.max_tokens = 4096;
    struct Case { uint32_t width, height, rows, columns; };
    bool ok = true;
    for (const Case& c : std::initializer_list<Case>{{640, 420, 15, 23}, {1900, 1000, 36, 68}, {4000, 3000, 55, 73}, {3000, 4000, 73, 55}, {10, 500, 18, 1},
                                                       {28, 28, 1, 1}, {8000, 1200, 24, 165}, {300, 218, 8, 11}, {20, 20, 1, 1}, {900, 900, 33, 33}}) {
        uint32_t rows = 0, columns = 0;
        glimmer_vision_grid(c.width, c.height, config, rows, columns);
        if (rows == c.rows && columns == c.columns) continue;
        std::printf("rejilla de %ux%u: %ux%u, y se espera %ux%u\n", c.width, c.height, rows, columns, c.rows, c.columns);
        ok = false;
    }
    for (const auto& [width, height] : {std::pair<uint32_t, uint32_t>{8192, 1}, {1, 8192}, {8192, 8192}, {1, 1}}) {
        uint32_t rows = 0, columns = 0;
        glimmer_vision_grid(width, height, config, rows, columns);
        if (rows && columns && rows * columns <= config.max_tokens) continue;
        std::printf("rejilla de %ux%u: %ux%u no vale\n", width, height, rows, columns);
        ok = false;
    }
    // Sin cambio de tamaño, cada valor del parche es el del píxel, primero el cuadro, luego el color y luego el sitio.
    std::vector<uint8_t> pixels(56 * 28 * 3);
    for (uint8_t& p : pixels) p = uint8_t(rng());
    const GlimmerVisionInput in = glimmer_vision_prepare({pixels.data(), 56, 28, 0}, config);
    size_t bad = in.rows != 2 || in.columns != 4;
    for (uint32_t p = 0; !bad && p < 8; ++p)
        for (uint32_t i = 0; i < config.patch_values(); ++i) {
            const uint32_t channel = i / 196 % 3, y = p / 4 * 14 + i % 196 / 14, x = p % 4 * 14 + i % 14;
            const float want = pixels[(y * 56 + x) * 3 + channel] / 127.5f - 1.0f;
            bad += std::fabs(f(in.values[size_t(p) * config.patch_values() + i]) - want) > 1e-3f;
        }
    return report("parches distintos", double(bad), 0) && ok;
}

}  // namespace

int main() {
    bool ok = dequant(true);
    ok = dequant(false) && ok;
    ok = norm_and_residual() && ok;
    ok = gelu() && ok;
    ok = heads(16, 96) && ok;
    ok = heads(2, 32) && ok;
    ok = gather() && ok;
    ok = grids() && ok;
    std::puts(ok ? "ok" : "FALLA");
    return ok ? 0 : 1;
}
