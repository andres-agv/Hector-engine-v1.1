// Los kernels propios de Wan 2.2 contra una cuenta en CPU en FP64, sin modelo (Wan22KernelsTest):
// la atención cruzada (más o menos claves que consultas), la del UMT5 con su sesgo relativo, la
// RMSNorm sobre la fila entera con RoPE, la convolución causal 3×3×3 y el paso de Euler.
#include "wan22_photo.hpp"
#include "kernels_flux2.hpp"
#include "kernels_wan22.hpp"
#include "wan22_text_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

std::mt19937 rng(7);

std::vector<half> noise(size_t n, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v) x = __float2half(normal(rng));
    return v;
}

template <typename T> struct Gpu {
    T* ptr = nullptr;
    size_t count;
    explicit Gpu(size_t n) : count(n) { if (cudaMalloc(&ptr, n * sizeof(T)) != cudaSuccess) throw std::runtime_error("sin VRAM"); }
    explicit Gpu(const std::vector<T>& v) : Gpu(v.size()) { cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice); }
    ~Gpu() { cudaFree(ptr); }
    std::vector<T> host() const { std::vector<T> v(count); cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};

float f(half x) { return __half2float(x); }
float f(float x) { return x; }

template <typename T> void compare(const std::string& what, const std::vector<T>& got, const std::vector<double>& want, double limit) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < want.size(); ++i) { diff += (f(got[i]) - want[i]) * (f(got[i]) - want[i]); norm += want[i] * want[i]; }
    const double error = std::sqrt(diff / norm);
    std::printf("%s: %.2e\n", what.c_str(), error);
    if (!(error < limit)) throw std::runtime_error(what + " se aparta de la CPU");
}

// Atención de referencia; `bias(h, q, k)` se suma a las puntuaciones.
template <typename B>
std::vector<double> attention(const std::vector<half>& q, const std::vector<half>& k, const std::vector<half>& v, int nq, int nk, int heads,
                              int dim, double scale, B&& bias) {
    const int width = heads * dim;
    std::vector<double> out(size_t(nq) * width), p(nk);
    for (int h = 0; h < heads; ++h)
        for (int a = 0; a < nq; ++a) {
            double top = -1e300, sum = 0;
            for (int b = 0; b < nk; ++b) {
                double s = 0;
                for (int d = 0; d < dim; ++d) s += double(f(q[a * width + h * dim + d])) * f(k[b * width + h * dim + d]);
                top = std::max(top, p[b] = s * scale + bias(h, a, b));
            }
            for (double& x : p) sum += x = std::exp(x - top);
            for (int d = 0; d < dim; ++d) {
                double o = 0;
                for (int b = 0; b < nk; ++b) o += p[b] * f(v[b * width + h * dim + d]);
                out[a * width + h * dim + d] = o / sum;
            }
        }
    return out;
}

void cross(int nq, int nk) {
    const int heads = 3, dim = 128;
    const auto q = noise(size_t(nq) * heads * dim, 1), k = noise(size_t(nk) * heads * dim, 1), v = noise(size_t(nk) * heads * dim, 1);
    Gpu<half> gq(q), gk(k), gv(v), out(q.size());
    const float scale = 1.0f / std::sqrt(float(dim));
    const auto want = attention(q, k, v, nq, nk, heads, dim, scale, [](int, int, int) { return 0.0; });
    for (const bool fp16_sums : {false, true}) {
        if (!kernels::launch_attention_cross_flash_fp16(gq.ptr, gk.ptr, gv.ptr, out.ptr, nq, nk, heads, dim, scale, nullptr, fp16_sums))
            throw std::runtime_error("la atención no corre en esta GPU");
        compare("atención " + std::to_string(nq) + " x " + std::to_string(nk) + (fp16_sums ? ", sumas FP16" : ""), out.host(), want, 2e-3);
    }
}

void text_attention(int n) {
    const int heads = 4, dim = 64, buckets = 32;
    const auto q = noise(size_t(n) * heads * dim, 0.3f), k = noise(size_t(n) * heads * dim, 0.3f), v = noise(size_t(n) * heads * dim, 1);
    const auto bias = noise(size_t(buckets) * heads, 2);
    std::vector<uint8_t> table(size_t(n) * n);
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) table[a * n + b] = uint8_t(Wan22TextEncoder::bucket(b - a, buckets, 128));
    Gpu<half> gq(q), gk(k), gv(v), gb(bias), out(q.size());
    Gpu<uint8_t> gt(table);
    kernels::launch_wan_text_attention(gq.ptr, gk.ptr, gv.ptr, gt.ptr, gb.ptr, out.ptr, n, heads, dim, nullptr);
    compare("atención del UMT5, " + std::to_string(n) + " tokens", out.host(),
            attention(q, k, v, n, n, heads, dim, 1.0, [&](int h, int a, int b) { return double(f(bias[table[a * n + b] * heads + h])); }), 2e-3);
}

// Los cubos de T5 bidireccional con 32 y distancia 128, sacados de transformers.
void bucket_table() {
    const std::pair<int, uint32_t> known[] = {{0, 0}, {-1, 1}, {1, 17}, {-7, 7}, {7, 23}, {-8, 8}, {8, 24}, {-15, 9}, {16, 26}, {-40, 12}, {127, 31}, {-500, 15}};
    for (const auto& [distance, bucket] : known)
        if (Wan22TextEncoder::bucket(distance, 32, 128) != bucket) throw std::runtime_error("cubo de la distancia " + std::to_string(distance));
}

void qk_norm() {
    const int rows = 37, heads = 5, dim = 128, width = heads * dim;
    const auto x = noise(size_t(rows) * width, 4), bias = noise(width, 1), weight = noise(width, 1);
    std::uniform_real_distribution<float> angle(0, 6.28f);
    std::vector<float> co(size_t(rows) * dim), si(co.size());
    for (size_t i = 0; i < co.size(); i += 2) { const float a = angle(rng); co[i] = co[i + 1] = std::cos(a); si[i] = si[i + 1] = std::sin(a); }
    for (const bool rope : {false, true}) {
        Gpu<half> gx(x), gb(bias), gw(weight);
        Gpu<float> gc(co), gs(si);
        kernels::launch_wan_qk_norm(gx.ptr, gb.ptr, gw.ptr, rope ? gc.ptr : nullptr, rope ? gs.ptr : nullptr, rows, width, dim, 1e-6f, nullptr);
        std::vector<double> want(x.size());
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int c = 0; c < width; ++c) { const double v = f(x[r * width + c]) + double(f(bias[c])); sum += v * v; want[r * width + c] = v; }
            for (int c = 0; c < width; ++c) want[r * width + c] *= f(weight[c]) / std::sqrt(sum / width + 1e-6);
            for (int c = 0; rope && c < width; c += 2) {
                double &a = want[r * width + c], &b = want[r * width + c + 1];
                const double cs = co[r * dim + c % dim], sn = si[r * dim + c % dim], a0 = a;
                a = a0 * cs - b * sn;
                b = b * cs + a0 * sn;
            }
        }
        compare(rope ? "RMSNorm de la fila entera y RoPE" : "RMSNorm de la fila entera", gx.host(), want, 1e-3);
    }
}

void conv3(size_t workspace_bytes) {
    const int Ci = 5, Co = 7, H = 18, W = 22;
    const size_t hw = H * W;
    std::vector<std::vector<half>> frames;
    for (int t = 0; t < 3; ++t) frames.push_back(noise(Ci * hw, 1));
    const auto weight = noise(size_t(Co) * 3 * Ci * 9, 0.2f), bias = noise(Co, 1);
    Gpu<half> f1(frames[1]), f2(frames[2]), gw(weight), gb(bias), work(workspace_bytes / 2);
    std::vector<float> start(Co * hw, 0.5f);
    Gpu<float> out(start);
    // El más antiguo, nulo: ceros, como al principio de un vídeo. Se suma a lo que había.
    const half* const in[3] = {nullptr, f1.ptr, f2.ptr};
    kernels::launch_wan_vae_conv3(in, gw.ptr, gb.ptr, out.ptr, Ci, Co, H, W, true, work.ptr, workspace_bytes, nullptr);
    std::vector<double> want(Co * hw);
    for (int o = 0; o < Co; ++o)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                double s = 0.5 + f(bias[o]);
                for (int t = 1; t < 3; ++t)
                    for (int c = 0; c < Ci; ++c)
                        for (int k = 0; k < 9; ++k) {
                            const int sy = y + k / 3 - 1, sx = x + k % 3 - 1;
                            if (sy >= 0 && sy < H && sx >= 0 && sx < W)
                                s += double(f(weight[(size_t(o) * 3 * Ci + t * Ci + c) * 9 + k])) * f(frames[t][(size_t(c) * H + sy) * W + sx]);
                        }
                want[(size_t(o) * H + y) * W + x] = s;
            }
    compare("convolución causal, " + std::to_string(workspace_bytes) + " bytes", out.host(), want, 1e-3);
}

void euler() {
    const int channels = 3, patch = 4;
    const size_t count = 5 * channels * patch;
    const auto velocity = noise(count, 1);
    std::vector<float> start(count, 2.0f);
    Gpu<float> lat(start);
    Gpu<half> low(count), gv(velocity);
    kernels::launch_wan_euler(lat.ptr, low.ptr, gv.ptr, -0.25f, count, channels, patch, nullptr);
    std::vector<double> want(count);
    for (size_t r = 0; r < 5; ++r)
        for (int c = 0; c < channels; ++c)
            for (int p = 0; p < patch; ++p) want[r * channels * patch + c * patch + p] = 2.0 - 0.25 * f(velocity[r * channels * patch + p * channels + c]);
    compare("Euler", lat.host(), want, 1e-6);
}

// La atención del VAE por tandas de consultas, contra hacerlas todas a la vez.
void vae_attention(int tokens, int dim, int rows) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> qkv(size_t(3) * tokens * dim);
    for (float& x : qkv) x = normal(rng);
    const size_t plane = size_t(tokens) * dim;
    Gpu<float> in(qkv), whole(plane), sliced(plane), all(size_t(tokens) * tokens), some(size_t(tokens) * rows);
    kernels::launch_vae_attention_f32(in.ptr, in.ptr + plane, in.ptr + 2 * plane, whole.ptr, tokens, dim, all.ptr, nullptr);
    kernels::launch_vae_attention_f32(in.ptr, in.ptr + plane, in.ptr + 2 * plane, sliced.ptr, tokens, dim, some.ptr, nullptr, rows);
    const auto want = whole.host();
    compare("atención del VAE, " + std::to_string(tokens) + " puestos de " + std::to_string(rows) + " en " + std::to_string(rows),
            sliced.host(), std::vector<double>(want.begin(), want.end()), 1e-5);
}

// La foto de un vídeo I2V: el tamaño que le toca y su encaje.
void photo() {
    const auto size = [](uint32_t w, uint32_t h, uint32_t want_w, uint32_t want_h, uint32_t ask_w = 0, uint32_t ask_h = 0) {
        Wan22Photo p;
        p.width = w;
        p.height = h;
        const auto [got_w, got_h] = wan22_size_for(p, 832 * 480, 16, ask_w, ask_h);
        if (got_w != want_w || got_h != want_h)
            throw std::runtime_error("una foto de " + std::to_string(w) + "x" + std::to_string(h) + " da un vídeo de " + std::to_string(got_w) + "x" + std::to_string(got_h));
    };
    size(1664, 960, 832, 480);
    size(480, 832, 480, 832);
    size(1000, 1000, 624, 624);
    size(4000, 10, 1088, 352);           // las tiras se recortan a 3:1
    size(1664, 960, 416, 240, 416);
    size(1664, 960, 416, 240, 0, 240);
    size(1664, 960, 320, 320, 320, 320); // los dos pedidos: se respetan
    // Izquierda roja, centro verde y derecha azul: al recortar a un cuadrado queda el verde.
    Wan22Photo p;
    p.width = 300;
    p.height = 100;
    p.rgb.resize(300 * 100 * 3);
    for (size_t i = 0; i < 300 * 100; ++i) p.rgb[i * 3 + (i % 300 < 100 ? 0 : i % 300 < 200 ? 1 : 2)] = 255;
    const std::vector<float> fitted = wan22_fit_photo(p, 32, 32);
    std::vector<double> want(3 * 32 * 32, -1.0);
    std::fill(want.begin() + 32 * 32, want.begin() + 2 * 32 * 32, 1.0);
    compare("foto encajada", fitted, want, 1e-6);
}

}  // namespace

int main() {
    try {
        photo();
        bucket_table();
        cross(200, 70);
        cross(50, 512);
        cross(64, 64);
        text_attention(1);
        text_attention(23);
        text_attention(512);
        qk_norm();
        conv3(size_t(1) << 20);
        conv3(64 * 2 * 5 * 27);   // en franjas de 64 píxeles
        vae_attention(1000, 384, 300);   // la última tanda, más corta
        vae_attention(6240, 384, 2912);
        euler();
        std::printf("PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
