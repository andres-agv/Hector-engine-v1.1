// Kernels del DiT de FLUX.2 (kernels/flux2.cu) frente a un cálculo en CPU en doble precisión:
// LayerNorm modulada, residuo con puerta, SwiGLU de mitades con zancadas, RMSNorm + RoPE de pares
// intercalados por cabeza (también en el sitio) y el paso de Euler.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

}  // namespace

int main() {
    try {
        ln_mod_and_gate();
        swiglu();
        qk_prep();
        euler();
        ck(cudaDeviceSynchronize());
        std::printf("PASS: kernels de FLUX.2\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
