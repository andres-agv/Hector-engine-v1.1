// GPTQ sobre rejilla fija (src/quant/gptq.hpp) contra una referencia de CPU en FP64.
// Uso: test_gptq [carpeta]. Con carpeta compara además con una matriz real exportada por
// la referencia de NumPy: dims.txt (filas columnas amortiguación), w.f64, h.f64, a.f32,
// m.f32 y codes.u8.
#include <cuda_fp16.h>
#include "gptq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios::gptq;

static int g_levels = 15;   // 7 para hq31_g16

static double snap(double w, double a, double m, double& q) {
    q = a > 0 ? std::fmin(std::fmax(std::nearbyint((w + m) / a), 0.0), double(g_levels)) : 0.0;
    return a * q - m;
}

// La misma recurrencia que gptq_codes() de gptq_full.py, sin bloques diferidos.
static std::vector<uint8_t> reference(std::vector<double> w, std::vector<double> h, const std::vector<float>& a,
                                      const std::vector<float>& m, int rows, int cols, double damp) {
    double mean = 0;
    for (int i = 0; i < cols; ++i) { double& d = h[size_t(i) * cols + i]; if (d == 0) d = 1; mean += d; }
    mean /= cols;
    for (int i = 0; i < cols; ++i) h[size_t(i) * cols + i] += damp * mean;
    // L L' = H, H⁻¹ = L⁻ᵀ L⁻¹, y U superior con U'U = H⁻¹.
    std::vector<double> l(size_t(cols) * cols, 0.0);
    for (int j = 0; j < cols; ++j) {
        double s = h[size_t(j) * cols + j];
        for (int k = 0; k < j; ++k) s -= l[size_t(j) * cols + k] * l[size_t(j) * cols + k];
        l[size_t(j) * cols + j] = std::sqrt(s);
        for (int i = j + 1; i < cols; ++i) {
            double t = h[size_t(i) * cols + j];
            for (int k = 0; k < j; ++k) t -= l[size_t(i) * cols + k] * l[size_t(j) * cols + k];
            l[size_t(i) * cols + j] = t / l[size_t(j) * cols + j];
        }
    }
    std::vector<double> linv(size_t(cols) * cols, 0.0);
    for (int c = 0; c < cols; ++c)
        for (int i = c; i < cols; ++i) {
            double s = i == c ? 1.0 : 0.0;
            for (int k = c; k < i; ++k) s -= l[size_t(i) * cols + k] * linv[size_t(k) * cols + c];
            linv[size_t(i) * cols + c] = s / l[size_t(i) * cols + i];
        }
    std::vector<double> inv(size_t(cols) * cols, 0.0);
    for (int i = 0; i < cols; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = 0;
            for (int k = i; k < cols; ++k) s += linv[size_t(k) * cols + i] * linv[size_t(k) * cols + j];
            inv[size_t(i) * cols + j] = inv[size_t(j) * cols + i] = s;
        }
    // Cholesky de la inversa: G G' = H⁻¹, U = G'.
    std::vector<double> g(size_t(cols) * cols, 0.0);
    for (int j = 0; j < cols; ++j) {
        double s = inv[size_t(j) * cols + j];
        for (int k = 0; k < j; ++k) s -= g[size_t(j) * cols + k] * g[size_t(j) * cols + k];
        g[size_t(j) * cols + j] = std::sqrt(s);
        for (int i = j + 1; i < cols; ++i) {
            double t = inv[size_t(i) * cols + j];
            for (int k = 0; k < j; ++k) t -= g[size_t(i) * cols + k] * g[size_t(j) * cols + k];
            g[size_t(i) * cols + j] = t / g[size_t(j) * cols + j];
        }
    }
    auto u = [&](int i, int j) { return g[size_t(j) * cols + i]; };
    std::vector<uint8_t> codes(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        double* row = w.data() + size_t(r) * cols;
        for (int i = 0; i < cols; ++i) {
            double q;
            const double value = snap(row[i], a[size_t(r) * cols + i], m[size_t(r) * cols + i], q);
            codes[size_t(r) * cols + i] = uint8_t(q);
            const double e = (row[i] - value) / u(i, i);
            for (int j = i; j < cols; ++j) row[j] -= e * u(i, j);
        }
    }
    return codes;
}

template <class T>
static std::vector<T> read_file(const std::string& path, size_t count) {
    std::vector<T> out(count);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(T)));
    if (!f) throw std::runtime_error("no leo " + path);
    return out;
}

static int compare(const char* name, const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, double min_equal) {
    size_t equal = 0;
    for (size_t i = 0; i < got.size(); ++i) equal += got[i] == want[i];
    const double share = double(equal) / got.size();
    std::printf("%-34s %.5f %% de códigos iguales\n", name, share * 100);
    return share >= min_equal ? 0 : 1;
}

int main(int argc, char** argv) try {
    int failures = 0;
    std::mt19937 rng(20261102);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int rows = 96, cols = 384;
    std::vector<double> w(size_t(rows) * cols);
    for (auto& v : w) v = nd(rng) * 0.02;
    std::vector<float> a(w.size()), m(w.size());
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < cols / 16; ++g) {
            double lo = 1e9, hi = -1e9;
            for (int i = 0; i < 16; ++i) { const double v = w[size_t(r) * cols + g * 16 + i]; lo = std::fmin(lo, v); hi = std::fmax(hi, v); }
            for (int i = 0; i < 16; ++i) { a[size_t(r) * cols + g * 16 + i] = float((hi - lo) / 15); m[size_t(r) * cols + g * 16 + i] = float(-lo); }
        }
    // Columnas de cero en una fila: paso nulo, código 0.
    for (int c = 0; c < 16; ++c) a[size_t(5) * cols + c] = 0.f;
    Quantizer quantizer(4096, 2816);

    // 1. H = identidad: cada código es el redondeo independiente.
    std::vector<double> eye(size_t(cols) * cols, 0.0);
    for (int i = 0; i < cols; ++i) eye[size_t(i) * cols + i] = 1.0;
    std::vector<uint8_t> rtn(w.size());
    for (size_t i = 0; i < w.size(); ++i) { double q; snap(w[i], a[i], m[i], q); rtn[i] = uint8_t(q); }
    failures += compare("H identidad frente a redondeo", quantizer.run_host(w, eye, a, m, rows, cols, 1.0), rtn, 1.0);

    // 2. H densa con columnas muertas frente a la referencia de CPU.
    const int samples = 300;
    std::vector<double> x(size_t(samples) * cols);
    for (int s = 0; s < samples; ++s)
        for (int c = 0; c < cols; ++c) x[size_t(s) * cols + c] = (c % 97 == 3) ? 0.0 : nd(rng) * (0.2 + 3.0 * c / cols);
    std::vector<double> h(size_t(cols) * cols, 0.0);
    for (int i = 0; i < cols; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = 0;
            for (int k = 0; k < samples; ++k) s += x[size_t(k) * cols + i] * x[size_t(k) * cols + j];
            h[size_t(i) * cols + j] = h[size_t(j) * cols + i] = s;
        }
    for (double damp : {0.01, 1.0}) {
        const auto got = quantizer.run_host(w, h, a, m, rows, cols, damp);
        failures += compare(damp < 0.1 ? "H densa, amortiguación 0,01" : "H densa, amortiguación 1",
                            got, reference(w, h, a, m, rows, cols, damp), 0.999);
    }

    // 2b. Lo mismo con 8 niveles (hq31_g16): la rejilla cubre el grupo con 7 pasos.
    {
        std::vector<float> a3(a);
        for (auto& v : a3) v *= 15.0f / 7.0f;
        g_levels = 7;
        failures += compare("H densa, 8 niveles", quantizer.run_host(w, h, a3, m, rows, cols, 0.01, 7),
                            reference(w, h, a3, m, rows, cols, 0.01), 0.999);
        g_levels = 15;
    }

    // 2c. Orden por importancia: lo mismo que la referencia con las columnas ya reordenadas de
    // mayor a menor diagonal de H, y los códigos devueltos a su sitio.
    {
        std::vector<int> order(cols);
        for (int i = 0; i < cols; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
            const double dx = h[size_t(x) * cols + x] == 0 ? 1 : h[size_t(x) * cols + x];
            const double dy = h[size_t(y) * cols + y] == 0 ? 1 : h[size_t(y) * cols + y];
            return dx > dy;
        });
        std::vector<double> wp(w.size()), hp(h.size());
        std::vector<float> ap(a.size()), mp(m.size());
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < cols; ++j) {
                const size_t to = size_t(r) * cols + j, from = size_t(r) * cols + order[j];
                wp[to] = w[from]; ap[to] = a[from]; mp[to] = m[from];
            }
        for (int i = 0; i < cols; ++i)
            for (int j = 0; j < cols; ++j) hp[size_t(i) * cols + j] = h[size_t(order[i]) * cols + order[j]];
        const auto permuted = reference(wp, hp, ap, mp, rows, cols, 0.01);
        std::vector<uint8_t> want(permuted.size());
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < cols; ++j) want[size_t(r) * cols + order[j]] = permuted[size_t(r) * cols + j];
        failures += compare("H densa, orden por importancia", quantizer.run_host(w, h, a, m, rows, cols, 0.01, 15, true),
                            want, 0.999);
    }

    // 3. Empaquetado HQ44: leer la rejilla y los códigos y volver a escribirlos.
    std::vector<uint8_t> blocks(size_t(2) * 3 * HQ44_BLOCK_BYTES);
    for (auto& b : blocks) b = uint8_t(rng());
    for (size_t b = 0; b < blocks.size(); b += HQ44_BLOCK_BYTES) { blocks[b + 1] = 0x20; blocks[b + 3] = 0x18; }
    std::vector<uint8_t> codes(size_t(2) * 768), back(codes.size());
    hq44_codes(blocks.data(), 2, 768, codes.data());
    std::vector<uint8_t> logical(size_t(2) * 704), copy = blocks;
    for (auto& c : logical) c = uint8_t(rng() & 15);
    hq44_set_codes(copy.data(), logical.data(), 2, 768, 704);
    hq44_codes(copy.data(), 2, 768, back.data());
    size_t wrong = 0;
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 768; ++c)
            wrong += back[size_t(r) * 768 + c] != (c < 704 ? logical[size_t(r) * 704 + c] : codes[size_t(r) * 768 + c]);
    for (size_t b = 0; b < blocks.size(); b += HQ44_BLOCK_BYTES)
        for (int i = 0; i < 24; ++i) wrong += copy[b + i] != blocks[b + i];
    std::printf("%-34s %zu errores\n", "empaquetado HQ44", wrong);
    failures += wrong != 0;
    std::vector<float> ga(size_t(2) * 768), gm(ga.size());
    hq44_grid(blocks.data(), 2, 768, ga.data(), gm.data());
    failures += !(std::isfinite(ga[0]) && std::isfinite(gm[767]));

    // 3b. Empaquetado hq31_g16: la rejilla y los códigos frente al decodificador de g16.rs del conversor.
    {
        std::vector<uint8_t> b3(size_t(2) * 3 * HQ31G16_BLOCK_BYTES);
        for (auto& b : b3) b = uint8_t(rng());
        for (size_t b = 0; b < b3.size(); b += HQ31G16_BLOCK_BYTES) {
            b3[b + 1] = 0x24; b3[b + 3] = 0x20; b3[b + 5] = 0xA0;   // FP16 finitos: ~0,016, ~0,008, ~-0,008
            b3[b + 6] = b3[b + 7] = 0;
        }
        auto f16 = [](const uint8_t* p) {
            const uint16_t h = uint16_t(p[0] | p[1] << 8);
            const int e = (h >> 10) & 31, f = h & 1023;
            const double v = e ? std::ldexp(1.0 + f / 1024.0, e - 15) : std::ldexp(f / 1024.0, -14);
            return float(h & 0x8000 ? -v : v);
        };
        std::vector<uint8_t> c3(size_t(2) * 768), back3(c3.size());
        std::vector<float> a3(c3.size()), m3(c3.size());
        hq31g16_codes(b3.data(), 2, 768, c3.data());
        hq31g16_grid(b3.data(), 2, 768, a3.data(), m3.data());
        size_t bad = 0;
        for (size_t k = 0; k < c3.size(); ++k) {
            const uint8_t* b = b3.data() + (k / 256) * HQ31G16_BLOCK_BYTES;
            const int j = int(k % 256), g = j / 16, shift = g % 2 == 0 ? 4 : 0;
            const float step = f16(b) * (float((b[8 + g / 2] >> shift) & 15) / 15.0f) / 7.0f;
            const float low = f16(b + 4) + f16(b + 2) * (float((b[16 + g / 2] >> shift) & 15) / 15.0f);
            const uint32_t bits = b[24 + (j / 8) * 3] | b[25 + (j / 8) * 3] << 8 | b[26 + (j / 8) * 3] << 16;
            const uint32_t q = (bits >> ((j % 8) * 3)) & 7;
            const float want = float(q) * step + low, got = a3[k] * float(c3[k]) - m3[k];
            bad += q != c3[k] || std::fabs(got - want) > 1e-6f * (1.0f + std::fabs(want));
        }
        std::vector<uint8_t> logical(size_t(2) * 704), copy = b3;
        for (auto& c : logical) c = uint8_t(rng() & 7);
        hq31g16_set_codes(copy.data(), logical.data(), 2, 768, 704);
        hq31g16_codes(copy.data(), 2, 768, back3.data());
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 768; ++c)
                bad += back3[size_t(r) * 768 + c] != (c < 704 ? logical[size_t(r) * 704 + c] : c3[size_t(r) * 768 + c]);
        for (size_t b = 0; b < b3.size(); b += HQ31G16_BLOCK_BYTES)
            for (int i = 0; i < 24; ++i) bad += copy[b + i] != b3[b + i];
        std::printf("%-34s %zu errores\n", "empaquetado hq31_g16", bad);
        failures += bad != 0;
    }

    // 3c. Rejilla dinámica de hq31_g16 con H identidad (sin reparto de error): cada grupo elige
    // los nibbles con menos error cuadrático, igual que esta búsqueda en la CPU, y los bloques
    // que salen (nibbles y códigos escritos) se decodifican a los mismos valores.
    {
        const int r3 = 24, c3n = 512, per_row = c3n / 256;
        std::vector<double> w3(size_t(r3) * c3n);
        for (auto& v : w3) v = nd(rng) * 0.02;
        std::vector<uint8_t> b3(size_t(r3) * per_row * HQ31G16_BLOCK_BYTES, 0);
        std::vector<float> params(size_t(r3) * per_row * 3);
        for (int r = 0; r < r3; ++r)
            for (int b = 0; b < per_row; ++b) {
                double lo = 1e9, hi = -1e9;
                for (int i = 0; i < 256; ++i) { const double v = w3[size_t(r) * c3n + b * 256 + i]; lo = std::fmin(lo, v); hi = std::fmax(hi, v); }
                uint8_t* blk = b3.data() + (size_t(r) * per_row + b) * HQ31G16_BLOCK_BYTES;
                const __half hs[3] = {__float2half(float(hi - lo)), __float2half(float(0.5 * (hi - lo))), __float2half(float(lo))};
                for (int k = 0; k < 3; ++k) {
                    const uint16_t bits = __half_as_ushort(hs[k]);
                    blk[2 * k] = uint8_t(bits); blk[2 * k + 1] = uint8_t(bits >> 8);
                }
            }
        hq31g16_block_params(b3.data(), r3, c3n, params.data());
        std::vector<double> eye3(size_t(c3n) * c3n, 0.0);
        for (int i = 0; i < c3n; ++i) eye3[size_t(i) * c3n + i] = 1.0;
        std::vector<uint8_t> nib;
        const auto got = quantizer.run_host_dynamic(w3, eye3, params, r3, c3n, 0.01, nib);
        std::vector<uint8_t> want_codes(w3.size()), want_nib(w3.size() / 16);
        for (size_t g = 0; g < want_nib.size(); ++g) {
            const size_t row = g / (c3n / 16), first = (g % (c3n / 16)) * 16;
            const float* p = params.data() + (row * per_row + first / 256) * 3;
            float best = INFINITY; int bs = 0, bm = 0;
            for (int mi = 0; mi < 16; ++mi)
                for (int s = 0; s < 16; ++s) {
                    const float step = p[0] * (float(s) / 15.0f) / 7.0f, low = p[2] + p[1] * (float(mi) / 15.0f);
                    float e = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const float v = float(w3[row * c3n + first + j]);
                        const float q = step > 0.0f ? std::fmin(std::fmax(std::nearbyint((v - low) / step), 0.0f), 7.0f) : 0.0f;
                        e += (v - (q * step + low)) * (v - (q * step + low));
                    }
                    if (e < best) { best = e; bs = s; bm = mi; }
                }
            want_nib[g] = uint8_t(bs | bm << 4);
            const float step = p[0] * (float(bs) / 15.0f) / 7.0f, low = p[2] + p[1] * (float(bm) / 15.0f);
            for (int j = 0; j < 16; ++j) {
                const double v = w3[row * c3n + first + j];
                want_codes[row * c3n + first + j] = uint8_t(step > 0.0f ? std::fmin(std::fmax(std::nearbyint((v - low) / step), 0.0), 7.0) : 0.0);
            }
        }
        // La GPU contrae multiplicaciones y sumas (FMA): en un empate casi exacto puede quedarse
        // con otros nibbles. Vale si su error es el mínimo, y entonces se toma su elección.
        size_t ties = 0, worse = 0;
        for (size_t g = 0; g < want_nib.size(); ++g) {
            if (nib[g] == want_nib[g]) continue;
            const size_t row = g / (c3n / 16), first = (g % (c3n / 16)) * 16;
            const float* p = params.data() + (row * per_row + first / 256) * 3;
            auto err_of = [&](uint8_t n) {
                const float step = p[0] * (float(n & 15) / 15.0f) / 7.0f, low = p[2] + p[1] * (float(n >> 4) / 15.0f);
                double e = 0;
                for (int j = 0; j < 16; ++j) {
                    const float v = float(w3[row * c3n + first + j]);
                    const float q = step > 0.0f ? std::fmin(std::fmax(std::nearbyint((v - low) / step), 0.0f), 7.0f) : 0.0f;
                    e += double(v - (q * step + low)) * double(v - (q * step + low));
                }
                return e;
            };
            const double eg = err_of(nib[g]), ec = err_of(want_nib[g]);
            if (eg > ec * (1.0 + 1e-4) + 1e-12) { ++worse; continue; }
            ++ties;
            want_nib[g] = nib[g];
            const float step = p[0] * (float(nib[g] & 15) / 15.0f) / 7.0f, low = p[2] + p[1] * (float(nib[g] >> 4) / 15.0f);
            for (int j = 0; j < 16; ++j) {
                const double v = w3[row * c3n + first + j];
                want_codes[row * c3n + first + j] = uint8_t(step > 0.0f ? std::fmin(std::fmax(std::nearbyint((v - low) / step), 0.0), 7.0) : 0.0);
            }
        }
        std::printf("%-34s %zu empates, %zu peores\n", "rejilla dinámica: nibbles", ties, worse);
        failures += worse != 0;
        failures += compare("rejilla dinámica: códigos", got, want_codes, 1.0);
        hq31g16_set_nibbles(b3.data(), nib.data(), r3, c3n);
        hq31g16_set_codes(b3.data(), got.data(), r3, c3n, c3n);
        std::vector<uint8_t> back_codes(w3.size());
        std::vector<float> ga3(w3.size()), gm3(w3.size());
        hq31g16_codes(b3.data(), r3, c3n, back_codes.data());
        hq31g16_grid(b3.data(), r3, c3n, ga3.data(), gm3.data());
        size_t bad = 0;
        for (size_t k = 0; k < w3.size(); ++k) {
            const size_t g = k / 16;
            const float* p = params.data() + ((k / c3n) * per_row + (k % c3n) / 256) * 3;
            const float step = p[0] * (float(want_nib[g] & 15) / 15.0f) / 7.0f, low = p[2] + p[1] * (float(want_nib[g] >> 4) / 15.0f);
            const float want = float(want_codes[k]) * step + low, have = ga3[k] * float(back_codes[k]) - gm3[k];
            bad += std::fabs(want - have) > 1e-6f * (1.0f + std::fabs(want));
        }
        std::printf("%-34s %zu errores\n", "rejilla dinámica: empaquetado", bad);
        failures += bad != 0;
    }

    // 4. Opcional: matriz real exportada por la referencia de NumPy.
    if (argc > 1) {
        const std::string dir = argv[1];
        int rr, cc; double damp;
        std::ifstream dims(dir + "/dims.txt");
        if (!(dims >> rr >> cc >> damp)) throw std::runtime_error("dims.txt");
        const size_t n = size_t(rr) * cc;
        const auto got = quantizer.run_host(read_file<double>(dir + "/w.f64", n), read_file<double>(dir + "/h.f64", size_t(cc) * cc),
                                            read_file<float>(dir + "/a.f32", n), read_file<float>(dir + "/m.f32", n), rr, cc, damp);
        failures += compare("matriz real frente a NumPy", got, read_file<uint8_t>(dir + "/codes.u8", n), 0.999);
    }
    std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 1; }
