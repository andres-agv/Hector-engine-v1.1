// Kernels de FLUX.2 y Qwen-Image-2.1 frente a un cálculo en CPU en doble precisión. Del DiT (kernels/models/flux2.cu):
// LayerNorm modulada, residuo con puerta, SwiGLU de mitades con zancadas, RMSNorm + RoPE de pares
// intercalados por cabeza (también en el sitio), el paso de Euler y la atención flash sin máscara
// (toda la secuencia en un bloque bidireccional, también en Turing). Del VAE (kernels/models/flux2_vae.cu):
// la convolución 3×3 con y sin GroupNorm dentro, con aumento y con reducción, por franjas, y la 1×1
// que escribe encima de su entrada. De Qwen-Image-2.1: la norma modulada sin desplazamiento, la
// puerta con tanh, la norma RMS por píxel (sola y dentro de la convolución), el atajo DupUp y la
// atención FP32 de una cabeza ancha.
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
    // Sin desplazamiento y con la puerta por tanh (Qwen-Image-2.1), sobre el h ya actualizado.
    const std::vector<float> h0 = download(dx, x.size());
    launch_flux2_ln_mod(dx, nullptr, dmod, dout, rows, width, 1e-6f, nullptr);
    launch_flux2_gated_add(dx, dmod + 2 * width, dy, rows, width, nullptr, true);
    const std::vector<half> out2 = download(dout, x.size());
    const std::vector<float> h2 = download(dx, x.size());
    ln_error = gate_error = 0;
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int c = 0; c < width; ++c) mean += h0[size_t(r) * width + c];
        mean /= width;
        for (int c = 0; c < width; ++c) var += std::pow(h0[size_t(r) * width + c] - mean, 2);
        const double rstd = 1.0 / std::sqrt(var / width + 1e-6);
        for (int c = 0; c < width; ++c) {
            const size_t i = size_t(r) * width + c;
            ln_error = std::max(ln_error, std::fabs((h0[i] - mean) * rstd * (1.0 + __half2float(mod[c])) - __half2float(out2[i])));
            const double g = std::tanh(double(__half2float(mod[2 * width + c])));
            gate_error = std::max(gate_error, std::fabs(h0[i] + g * __half2float(y[i]) - h2[i]));
        }
    }
    check("ln_mod sin desplazamiento", ln_error, 0.01);
    check("gated_add con tanh", gate_error, 1e-4);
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

// Piezas del VAE de Qwen-Image-2.1: norma RMS por píxel (aplicada y dentro de una convolución),
// DupUp y la atención FP32 de una cabeza ancha.
void qimage_vae() {
    const int C = 48, H = 6, W = 10, P = H * W;
    uint32_t seed = 90;
    std::vector<float> x(size_t(C) * P);
    for (auto& v : x) v = noise(seed) * 3.f;
    const std::vector<half> gamma = halves(C, 91, 1.f);
    float* dx = upload(x);
    float* dscale = nullptr;
    float* dout = nullptr;
    ck(cudaMalloc(&dscale, P * 4));
    ck(cudaMalloc(&dout, x.size() * 4));
    half* dg = upload(gamma);
    launch_vae_rms_scale(dx, C, P, dscale, nullptr);
    launch_vae_rms_apply(dx, dscale, dg, dout, C, P, nullptr);
    std::vector<float> got = download(dout, x.size());
    std::vector<double> normed(x.size());
    double error = 0;
    for (int p = 0; p < P; ++p) {
        double ss = 0;
        for (int c = 0; c < C; ++c) ss += double(x[size_t(c) * P + p]) * x[size_t(c) * P + p];
        const double scale = std::sqrt(double(C)) / std::max(std::sqrt(ss), 1e-12);
        for (int c = 0; c < C; ++c) {
            const size_t i = size_t(c) * P + p;
            normed[i] = x[i] * scale;
            error = std::max(error, std::fabs(normed[i] * __half2float(gamma[c]) - got[i]));
        }
    }
    check("norma RMS por píxel", error, 1e-4);

    // Convolución 3×3 con la norma RMS (y SiLU) dentro: frente a normalizar en CPU y convolucionar.
    const int Co = 16;
    const std::vector<half> w = halves(size_t(Co) * C * 9, 92, 0.1f), b = halves(Co, 93, 0.3f);
    half* dw = upload(w); half* db = upload(b);
    float* weight32 = nullptr; float* affine = nullptr; void* workspace = nullptr; float* dconv = nullptr;
    ck(cudaMalloc(&weight32, w.size() * 4)); ck(cudaMalloc(&affine, 2 * C * 4));
    ck(cudaMalloc(&workspace, size_t(C) * 9 * 64 * 2)); ck(cudaMalloc(&dconv, size_t(Co) * P * 4));
    VaeConvNorm norm;
    norm.gamma = dg; norm.affine = affine; norm.silu = true; norm.pixel_scale = dscale;
    launch_vae_conv(dx, dw, db, dconv, C, Co, H, W, 3, 0, false, workspace, size_t(C) * 9 * 64 * 2, weight32, nullptr, &norm);
    got = download(dconv, size_t(Co) * P);
    std::vector<float> activated(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = normed[i] * __half2float(gamma[i / P]);
        activated[i] = float(v / (1.0 + std::exp(-v)));
    }
    const std::vector<half> no_gamma(C, __float2half(0.f));
    const std::vector<double> want = conv_ref(activated, w, b, C, Co, H, W, 0, 0, no_gamma, no_gamma);
    error = 0;
    double top = 0;
    for (size_t i = 0; i < want.size(); ++i) { error = std::max(error, std::fabs(want[i] - got[i])); top = std::max(top, std::fabs(want[i])); }
    check("convolución con norma RMS", error / top, 3e-3);

    // DupUp: [Cin, H/2, W/2] → [Cout, H, W] sumado, con 2 copias temporales (la última).
    const int Cin = 24, Cout = 12, ft = 2, h2 = 3, w2 = 5;
    std::vector<float> small(size_t(Cin) * h2 * w2);
    for (auto& v : small) v = noise(seed);
    std::vector<float> base(size_t(Cout) * H * W);
    for (auto& v : base) v = noise(seed);
    float* dsmall = upload(small);
    float* dbase = upload(base);
    launch_vae_dup_up_add(dsmall, dbase, Cin, Cout, H, W, ft, nullptr);
    got = download(dbase, base.size());
    const int repeats = Cout * ft * 4 / Cin;
    error = 0;
    for (int c = 0; c < Cout; ++c)
        for (int y = 0; y < H; ++y)
            for (int xx = 0; xx < W; ++xx) {
                const int k = ((c * ft + ft - 1) * 2 + y % 2) * 2 + xx % 2;
                const double want_v = base[(size_t(c) * H + y) * W + xx] + small[(size_t(k / repeats) * h2 + y / 2) * w2 + xx / 2];
                error = std::max(error, std::fabs(want_v - got[(size_t(c) * H + y) * W + xx]));
            }
    check("DupUp", error, 1e-6);

    // Atención de una cabeza: q, k, v [dim, tokens] planos.
    const int tokens = 37, dim = 96;
    std::vector<float> q(size_t(dim) * tokens), k(q.size()), v(q.size());
    for (auto& t : q) t = noise(seed);
    for (auto& t : k) t = noise(seed);
    for (auto& t : v) t = noise(seed);
    float* dq = upload(q); float* dk = upload(k); float* dv = upload(v);
    float* dattn = nullptr; float* dscores = nullptr;
    ck(cudaMalloc(&dattn, q.size() * 4)); ck(cudaMalloc(&dscores, size_t(tokens) * tokens * 4));
    launch_vae_attention_f32(dq, dk, dv, dattn, tokens, dim, dscores, nullptr);
    got = download(dattn, q.size());
    error = 0;
    for (int i = 0; i < tokens; ++i) {
        std::vector<double> s(tokens);
        double top_s = -1e300, sum = 0;
        for (int j = 0; j < tokens; ++j) {
            double d = 0;
            for (int c = 0; c < dim; ++c) d += double(q[size_t(c) * tokens + i]) * k[size_t(c) * tokens + j];
            s[j] = d / std::sqrt(double(dim));
            top_s = std::max(top_s, s[j]);
        }
        for (int j = 0; j < tokens; ++j) { s[j] = std::exp(s[j] - top_s); sum += s[j]; }
        for (int c = 0; c < dim; ++c) {
            double o = 0;
            for (int j = 0; j < tokens; ++j) o += s[j] / sum * v[size_t(c) * tokens + j];
            error = std::max(error, std::fabs(o - got[size_t(c) * tokens + i]));
        }
    }
    check("atención FP32 de una cabeza", error, 3e-3);
    for (void* p : {(void*)dx, (void*)dscale, (void*)dout, (void*)dg, (void*)dw, (void*)db, (void*)weight32, (void*)affine, workspace,
                    (void*)dconv, (void*)dsmall, (void*)dbase, (void*)dq, (void*)dk, (void*)dv, (void*)dattn, (void*)dscores})
        cudaFree(p);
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
        qimage_vae();
        ck(cudaDeviceSynchronize());
        std::printf("PASS: kernels de FLUX.2\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
