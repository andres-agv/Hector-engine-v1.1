// Kernels de FLUX.2 frente a un cálculo en CPU en doble precisión. Del DiT (kernels/flux2.cu):
// LayerNorm modulada, residuo con puerta, SwiGLU de mitades con zancadas, RMSNorm + RoPE de pares
// intercalados por cabeza (también en el sitio), el paso de Euler y la atención flash sin máscara
// (toda la secuencia en un bloque bidireccional, también en Turing). Del VAE (kernels/flux2_vae.cu):
// la convolución 3×3 con y sin GroupNorm dentro, con aumento y con reducción, por franjas, y la 1×1
// que escribe encima de su entrada.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace helios::kernels;

namespace {

void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

float noise(uint32_t& seed) {
    seed = 1664525u * seed + 1013904223u;
    return float((seed >> 8) & 65535) / 32768.f - 1.f;
}

template <class T> T* upload(const std::vector<T>& host) {
    T* p = nullptr;
    ck(cudaMalloc(&p, host.size() * sizeof(T)));
    ck(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <class T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> host(n);
    ck(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

std::vector<half> halves(size_t n, uint32_t seed, float scale) {
    std::vector<half> v(n);
    for (auto& x : v) x = __float2half(noise(seed) * scale);
    return v;
}

void check(const char* what, double error, double limit) {
    if (!(error < limit)) throw std::runtime_error(std::string(what) + ": error " + std::to_string(error));
    std::printf("PASS %s: error máximo %.3g\n", what, error);
}

void ln_mod_and_gate() {
    const int rows = 5, width = 3072;
    uint32_t seed = 7;
    std::vector<float> x(size_t(rows) * width);
    for (auto& v : x) v = noise(seed) * 40.f + 3.f;
    const std::vector<half> mod = halves(3 * width, 11, 0.5f), y = halves(x.size(), 13, 2.f);
    float* dx = upload(x);
    half* dmod = upload(mod);
    half* dy = upload(y);
    half* dout = nullptr;
    ck(cudaMalloc(&dout, x.size() * 2));
    launch_flux2_ln_mod(dx, dmod + width, dmod, dout, rows, width, 1e-6f, nullptr);   // shift en el trozo 1, scale en el 0
    launch_flux2_gated_add(dx, dmod + 2 * width, dy, rows, width, nullptr);
    const std::vector<half> out = download(dout, x.size());
    const std::vector<float> h = download(dx, x.size());
    double ln_error = 0, gate_error = 0;
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int c = 0; c < width; ++c) mean += x[size_t(r) * width + c];
        mean /= width;
        for (int c = 0; c < width; ++c) var += std::pow(x[size_t(r) * width + c] - mean, 2);
        const double rstd = 1.0 / std::sqrt(var / width + 1e-6);
        for (int c = 0; c < width; ++c) {
            const size_t i = size_t(r) * width + c;
            const double want = (x[i] - mean) * rstd * (1.0 + __half2float(mod[c])) + __half2float(mod[width + c]);
            ln_error = std::max(ln_error, std::fabs(want - __half2float(out[i])));
            gate_error = std::max(gate_error, std::fabs(x[i] + double(__half2float(mod[2 * width + c])) * __half2float(y[i]) - h[i]));
        }
    }
    check("ln_mod", ln_error, 0.01);
    check("gated_add", gate_error, 1e-4);
    cudaFree(dx); cudaFree(dmod); cudaFree(dy); cudaFree(dout);
}

void swiglu() {
    const int rows = 3, half_width = 9216, in_stride = 3 * 3072 + 2 * half_width, in_offset = 3 * 3072;
    const int out_stride = 3072 + half_width, out_offset = 3072;
    const std::vector<half> in = halves(size_t(rows) * in_stride, 17, 4.f);
    half* din = upload(in);
    half* dout = upload(std::vector<half>(size_t(rows) * out_stride, __float2half(0.f)));
    launch_flux2_swiglu(din + in_offset, in_stride, dout + out_offset, out_stride, rows, half_width, nullptr);
    const std::vector<half> out = download(dout, size_t(rows) * out_stride);
    double error = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < out_stride; ++c) {
            const float got = __half2float(out[size_t(r) * out_stride + c]);
            if (c < out_offset) { error = std::max(error, double(std::fabs(got))); continue; }   // no se toca
            const double g = __half2float(in[size_t(r) * in_stride + in_offset + c - out_offset]);
            const double u = __half2float(in[size_t(r) * in_stride + in_offset + half_width + c - out_offset]);
            error = std::max(error, std::fabs(g / (1.0 + std::exp(-g)) * u - got));
        }
    }
    check("swiglu", error, 0.02);
    cudaFree(din); cudaFree(dout);
}

void qk_prep() {
    const int rows = 6, heads = 3, head_dim = 128, width = heads * head_dim, row0 = 2, table_rows = row0 + rows;
    const std::vector<half> q = halves(size_t(rows) * width, 19, 3.f), k = halves(q.size(), 23, 3.f), v = halves(q.size(), 29, 1.f);
    const std::vector<half> qn = halves(head_dim, 31, 1.f), kn = halves(head_dim, 37, 1.f);
    std::vector<float> cos(size_t(table_rows) * head_dim), sin(cos.size());
    for (size_t i = 0; i < cos.size(); i += 2) {
        const double angle = 0.37 * double(i / head_dim) * (1.0 + double(i % head_dim) / head_dim);
        cos[i] = cos[i + 1] = float(std::cos(angle));
        sin[i] = sin[i + 1] = float(std::sin(angle));
    }
    // q y k en el sitio (bloques dobles); v a otro búfer (bloques simples).
    half* dq = upload(q);
    half* dk = upload(k);
    half* dv = upload(v);
    half* dv_out = nullptr;
    ck(cudaMalloc(&dv_out, v.size() * 2));
    half* dqn = upload(qn);
    half* dkn = upload(kn);
    float* dcos = upload(cos);
    float* dsin = upload(sin);
    launch_flux2_qk_prep(dq, dk, dv, width, dq, dk, dv_out, width, dqn, dkn, dcos, dsin, row0, rows, heads, head_dim, 1e-6f, nullptr);
    const std::vector<half> q2 = download(dq, q.size()), k2 = download(dk, k.size()), v2 = download(dv_out, v.size());
    double error = 0;
    for (int which = 0; which < 2; ++which) {
        const std::vector<half>& in = which ? k : q;
        const std::vector<half>& out = which ? k2 : q2;
        const std::vector<half>& w = which ? kn : qn;
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                const size_t base = size_t(r) * width + h * head_dim;
                double ss = 0;
                for (int d = 0; d < head_dim; ++d) ss += std::pow(__half2float(in[base + d]), 2);
                const double rms = 1.0 / std::sqrt(ss / head_dim + 1e-6);
                for (int d = 0; d < head_dim; d += 2) {
                    const double a = __half2float(in[base + d]) * rms * __half2float(w[d]);
                    const double b = __half2float(in[base + d + 1]) * rms * __half2float(w[d + 1]);
                    const size_t t = size_t(row0 + r) * head_dim + d;
                    error = std::max(error, std::fabs(a * cos[t] - b * sin[t] - __half2float(out[base + d])));
                    error = std::max(error, std::fabs(b * cos[t + 1] + a * sin[t + 1] - __half2float(out[base + d + 1])));
                }
            }
        }
    }
    for (size_t i = 0; i < v.size(); ++i) error = std::max(error, double(std::fabs(__half2float(v[i]) - __half2float(v2[i]))));
    check("qk_prep", error, 0.01);
    for (void* p : {(void*)dq, (void*)dk, (void*)dv, (void*)dv_out, (void*)dqn, (void*)dkn, (void*)dcos, (void*)dsin}) cudaFree(p);
}

void euler() {
    uint32_t seed = 41;
    std::vector<float> lat(1000);
    for (auto& x : lat) x = noise(seed) * 2.f;
    const std::vector<half> vel = halves(lat.size(), 43, 3.f);
    float* dl = upload(lat);
    half* dv = upload(vel);
    half* d16 = nullptr;
    ck(cudaMalloc(&d16, lat.size() * 2));
    launch_flux2_euler(dl, d16, dv, -0.25f, lat.size(), nullptr);
    const std::vector<float> got = download(dl, lat.size());
    const std::vector<half> got16 = download(d16, lat.size());
    double error = 0;
    for (size_t i = 0; i < lat.size(); ++i) {
        const double want = lat[i] - 0.25 * __half2float(vel[i]);
        error = std::max(error, std::fabs(want - got[i]));
        error = std::max(error, std::fabs(double(__half2float(__float2half(got[i]))) - __half2float(got16[i])));
    }
    check("euler", error, 1e-5);
    cudaFree(dl); cudaFree(dv); cudaFree(d16);
}

// Atención sin máscara, head_dim 128, con un número de filas que no es múltiplo del bloque.
void flash_full() {
    if (!device_has_mma_turing()) { std::printf("SKIP atención flash sin máscara: hace falta sm_75\n"); return; }
    const int S = 200, heads = 3, hd = 128;
    const size_t n = size_t(S) * heads * hd;
    const std::vector<half> q = halves(n, 51, 1.f), k = halves(n, 52, 1.f), v = halves(n, 53, 1.f);
    half* dq = upload(q); half* dk = upload(k); half* dv = upload(v);
    half* dout = nullptr;
    ck(cudaMalloc(&dout, n * 2));
    const float scale = 1.f / std::sqrt(float(hd));
    if (!launch_attention_prefill_flash_fp16(dq, dk, dv, dout, S, 0, heads, heads, hd, S, scale, 0, nullptr, S, 0, S))
        throw std::runtime_error("la atención flash sin máscara no se lanzó");
    const std::vector<half> got = download(dout, n);
    double error = 0;
    for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < S; ++i) {
            std::vector<double> w(S);
            double top = -1e300, sum = 0;
            for (int j = 0; j < S; ++j) {
                double d = 0;
                for (int c = 0; c < hd; ++c)
                    d += double(__half2float(q[(size_t(i) * heads + h) * hd + c])) * __half2float(k[(size_t(j) * heads + h) * hd + c]);
                w[j] = d * scale;
                top = std::max(top, w[j]);
            }
            for (int j = 0; j < S; ++j) { w[j] = std::exp(w[j] - top); sum += w[j]; }
            for (int c = 0; c < hd; ++c) {
                double o = 0;
                for (int j = 0; j < S; ++j) o += w[j] / sum * __half2float(v[(size_t(j) * heads + h) * hd + c]);
                error = std::max(error, std::fabs(o - __half2float(got[(size_t(i) * heads + h) * hd + c])));
            }
        }
    }
    check("atención flash sin máscara", error, 4e-3);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
}

// Convolución 3×3 de referencia sobre [ci, ih, iw] → [co, oh, ow], con la norma de grupo (afín y
// SiLU) aplicada a la entrada si `groups`; mode como launch_vae_conv.
std::vector<double> conv_ref(const std::vector<float>& x, const std::vector<half>& w, const std::vector<half>& b, int ci, int co,
                             int oh, int ow, int mode, int groups, const std::vector<half>& gamma, const std::vector<half>& beta) {
    const int ih = mode == 1 ? oh / 2 : mode == 2 ? oh * 2 : oh, iw = mode == 1 ? ow / 2 : mode == 2 ? ow * 2 : ow;
    std::vector<double> in(x.begin(), x.end());
    if (groups) {
        const int cpg = ci / groups;
        const size_t plane = size_t(ih) * iw;
        for (int g = 0; g < groups; ++g) {
            double s = 0, ss = 0;
            for (size_t i = g * cpg * plane; i < (g + 1) * cpg * plane; ++i) { s += x[i]; ss += double(x[i]) * x[i]; }
            const double count = double(cpg * plane), mean = s / count, rstd = 1.0 / std::sqrt(ss / count - mean * mean + 1e-6);
            for (int c = g * cpg; c < (g + 1) * cpg; ++c) {
                for (size_t p = 0; p < plane; ++p) {
                    double y = (x[c * plane + p] - mean) * rstd * __half2float(gamma[c]) + __half2float(beta[c]);
                    in[c * plane + p] = y / (1.0 + std::exp(-y));
                }
            }
        }
    }
    std::vector<double> out(size_t(co) * oh * ow);
    for (int o = 0; o < co; ++o) {
        for (int y = 0; y < oh; ++y) {
            for (int xx = 0; xx < ow; ++xx) {
                double acc = __half2float(b[o]);
                for (int c = 0; c < ci; ++c) {
                    for (int k = 0; k < 9; ++k) {
                        int sy, sx;
                        if (mode == 2) {
                            sy = 2 * y + k / 3; sx = 2 * xx + k % 3;
                            if (sy >= ih || sx >= iw) continue;
                        } else {
                            const int py = y + k / 3 - 1, px = xx + k % 3 - 1;
                            if (py < 0 || py >= oh || px < 0 || px >= ow) continue;
                            sy = mode == 1 ? py / 2 : py; sx = mode == 1 ? px / 2 : px;
                        }
                        acc += in[(size_t(c) * ih + sy) * iw + sx] * __half2float(w[(size_t(o) * ci + c) * 9 + k]);
                    }
                }
                out[(size_t(o) * oh + y) * ow + xx] = acc;
            }
        }
    }
    return out;
}

void vae_conv() {
    const int ci = 64, co = 32, groups = 32;
    const std::vector<half> w = halves(size_t(co) * ci * 9, 61, 0.1f), b = halves(co, 62, 0.5f);
    const std::vector<half> gamma = halves(ci, 63, 1.f), beta = halves(ci, 64, 0.5f);
    half* dw = upload(w); half* db = upload(b); half* dg = upload(gamma); half* dbe = upload(beta);
    float* weight32 = nullptr;
    ck(cudaMalloc(&weight32, w.size() * 4));
    double* partial = nullptr;
    ck(cudaMalloc(&partial, 2 * size_t(groups) * 9 * sizeof(double)));
    float* affine = nullptr;
    ck(cudaMalloc(&affine, 2 * ci * sizeof(float)));
    // Un espacio de trabajo para unas 128 columnas: cuatro franjas o más.
    const size_t workspace_bytes = size_t(ci) * 9 * 128 * 4;
    void* workspace = nullptr;
    ck(cudaMalloc(&workspace, workspace_bytes));
    struct Case { const char* name; int mode; bool norm; };
    for (const Case& c : {Case{"convolución VAE", 0, false}, Case{"convolución VAE con norma", 0, true},
                          Case{"convolución VAE con aumento", 1, false}, Case{"convolución VAE con reducción", 2, false},
                          Case{"convolución VAE con norma y reducción", 2, true}}) {
        const int oh = c.mode == 2 ? 10 : 20, ow = c.mode == 2 ? 12 : 24;
        const int ih = c.mode == 1 ? oh / 2 : c.mode == 2 ? oh * 2 : oh, iw = c.mode == 1 ? ow / 2 : c.mode == 2 ? ow * 2 : ow;
        uint32_t seed = 70 + c.mode;
        std::vector<float> x(size_t(ci) * ih * iw);
        for (auto& v : x) v = noise(seed) * 3.f + 0.5f;
        float* dx = upload(x);
        float* dout = nullptr;
        ck(cudaMalloc(&dout, size_t(co) * oh * ow * 4));
        VaeConvNorm norm;
        if (c.norm) {
            norm.stats = launch_vae_group_stats(dx, ci, size_t(ih) * iw, groups, 1e-6f, partial, 8, nullptr);
            norm.gamma = dg; norm.beta = dbe; norm.affine = affine; norm.channels_per_group = ci / groups; norm.silu = true;
        }
        launch_vae_conv(dx, dw, db, dout, ci, co, oh, ow, 3, c.mode, false, workspace, workspace_bytes, weight32, nullptr,
                        c.norm ? &norm : nullptr);
        const std::vector<float> got = download(dout, size_t(co) * oh * ow);
        const std::vector<double> want = conv_ref(x, w, b, ci, co, oh, ow, c.mode, c.norm ? groups : 0, gamma, beta);
        double error = 0, scale = 0;
        for (size_t i = 0; i < want.size(); ++i) { error = std::max(error, std::fabs(want[i] - got[i])); scale = std::max(scale, std::fabs(want[i])); }
        check(c.name, error / scale, 3e-3);
        cudaFree(dx); cudaFree(dout);
    }
    // 1×1 encima de su entrada: la salida empieza en la entrada o pegada a su final.
    for (int at_end = 0; at_end < 2; ++at_end) {
        const size_t pixels = 400;
        uint32_t seed = 80 + at_end;
        std::vector<float> x(size_t(ci) * pixels);
        for (auto& v : x) v = noise(seed) * 3.f;
        const std::vector<half> w1 = halves(size_t(co) * ci, 82, 0.2f);
        half* dw1 = upload(w1);
        float* dx = upload(x);
        float* out = dx + (at_end ? size_t(ci - co) * pixels : 0);
        launch_vae_conv1x1_over(dx, dw1, db, out, ci, co, pixels, workspace, size_t(co) * 128 * 4, weight32, nullptr);
        const std::vector<float> got = download(out, size_t(co) * pixels);
        double error = 0, scale = 0;
        for (int o = 0; o < co; ++o) {
            for (size_t p = 0; p < pixels; ++p) {
                double want = __half2float(b[o]);
                for (int c = 0; c < ci; ++c) want += double(x[c * pixels + p]) * __half2float(w1[size_t(o) * ci + c]);
                error = std::max(error, std::fabs(want - got[o * pixels + p]));
                scale = std::max(scale, std::fabs(want));
            }
        }
        check(at_end ? "convolución VAE 1×1 encima del final de su entrada" : "convolución VAE 1×1 encima de su entrada", error / scale, 3e-3);
        cudaFree(dx); cudaFree(dw1);
    }
    for (void* p : {(void*)dw, (void*)db, (void*)dg, (void*)dbe, (void*)weight32, (void*)partial, (void*)affine, workspace}) cudaFree(p);
}

}  // namespace

int main() {
    try {
        ln_mod_and_gate();
        swiglu();
        qk_prep();
        euler();
        flash_full();
        vae_conv();
        ck(cudaDeviceSynchronize());
        std::printf("PASS: kernels de FLUX.2\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
