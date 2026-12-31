// Expertos NVFP4 y MXFP8 (kernels/moe/moe_fp4.cu) contra una cuenta en la CPU hecha desde la definición de
// los formatos (MoeFp4Test): códigos, escalas y factores al azar, sin modelo.
//
// - El GEMV indexado del decode: dos expertos elegidos, con y sin mapa de huecos (uno en la caché de
//   VRAM y otro leído de la copia), y la entrada de cada experto por su lado. Con 288 columnas las filas no
//   quedan alineadas (se leen byte a byte); con 384, múltiplo de 128, sí (se leen por palabras).
// - La descompresión a FP16 del prefill, que tiene que ser exacta (código · escala cabe en FP16).
// - El producto directo del prefill con pocos tokens por experto (launch_matmul_fp4_few), con 1 a 16
//   tokens, y el de muchos (descompresión y cuBLAS con el factor como alpha), contra la CPU.
// - El camino del prefill entero (run_moe_experts_reference) frente al decode, con el factor como alpha.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios::kernels;

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

float e2m1(uint32_t c) {
    const float m[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (c & 8) ? -m[c & 7] : m[c & 7];
}

float e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return (b & 0x80) ? -v : v;
}

// Una matriz [rows, cols] en el formato, al azar, y sus valores (sin el factor).
struct Matrix {
    std::vector<uint8_t> bytes;
    std::vector<float> values;
};

// Cada fila, sus códigos y detrás sus escalas. `e8m0_low`: la escala MXFP8 más pequeña (2^(e8m0_low-127)
// a 2^(e8m0_low-123)).
Matrix random_matrix(MoeWeights format, int rows, int cols, std::mt19937& rng, int e8m0_low = 119) {
    const bool fp4 = format == MoeWeights::NVFP4;
    const size_t codes = fp4 ? cols / 2 : cols, scales = fp4 ? cols / 16 : cols / 32;
    Matrix m;
    m.bytes.resize(size_t(rows) * (codes + scales));
    m.values.resize(size_t(rows) * cols);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int r = 0; r < rows; ++r) {
        uint8_t* p = m.bytes.data() + size_t(r) * (codes + scales);
        uint8_t* s = p + codes;
        if (fp4) {
            for (size_t i = 0; i < codes; ++i) p[i] = uint8_t(byte(rng));
            // Escalas E4M3 positivas y moderadas (exponente 3-9), como las de un checkpoint.
            for (size_t i = 0; i < scales; ++i) s[i] = uint8_t(((3 + byte(rng) % 7) << 3) | (byte(rng) & 7));
            for (int i = 0; i < cols; ++i) {
                const uint32_t c = i % 2 ? p[i / 2] >> 4 : p[i / 2] & 15;
                m.values[size_t(r) * cols + i] = e2m1(c) * e4m3(s[i / 16]);
            }
        } else {
            // Códigos E4M3 finitos (sin el 0x7F/0xFF, que son NaN).
            for (size_t i = 0; i < codes; ++i) { p[i] = uint8_t(byte(rng)); if ((p[i] & 0x7F) == 0x7F) p[i] ^= 1; }
            for (size_t i = 0; i < scales; ++i) s[i] = uint8_t(e8m0_low + byte(rng) % 5);
            for (int i = 0; i < cols; ++i) {
                m.values[size_t(r) * cols + i] = e4m3(p[i]) * std::ldexp(1.0f, int(s[i / 32]) - 127);
            }
        }
    }
    return m;
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    require(cudaMalloc(&d, v.size() * sizeof(T)) == cudaSuccess, "cudaMalloc");
    require(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess, "subir");
    return d;
}

std::vector<float> to_float(const half* d, size_t n) {
    std::vector<half> h(n);
    require(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "bajar");
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __half2float(h[i]);
    return out;
}

double rel(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) { num += (got[i] - want[i]) * (got[i] - want[i]); den += want[i] * want[i]; }
    return std::sqrt(num / den);
}

// `cols` 288 (filas sin alinear, se leen byte a byte) o 384 (múltiplo de 128: palabras alineadas).
void check_format(MoeWeights format, const char* name, int cols) {
    std::mt19937 rng(format == MoeWeights::NVFP4 ? 1 : 2);
    const int E = 4, rows = 64;
    std::vector<Matrix> experts;
    std::vector<uint8_t> all;
    for (int e = 0; e < E; ++e) {
        experts.push_back(random_matrix(format, rows, cols, rng));
        all.insert(all.end(), experts.back().bytes.begin(), experts.back().bytes.end());
    }
    const size_t stride = experts[0].bytes.size();
    std::vector<float> factor = {0.5f, 0.0125f, 2.0f, 0.25f};
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    // Dos expertos elegidos (2 y 1), cada uno con su entrada.
    const std::vector<int32_t> chosen = {2, 1};
    std::vector<half> input(2 * cols);
    for (auto& x : input) x = __float2half(gauss(rng));
    std::vector<double> want(2 * rows);
    for (int k = 0; k < 2; ++k)
        for (int r = 0; r < rows; ++r) {
            double acc = 0;
            for (int c = 0; c < cols; ++c)
                acc += double(__half2float(input[size_t(k) * cols + c])) * experts[chosen[k]].values[size_t(r) * cols + c];
            want[size_t(k) * rows + r] = acc * (format == MoeWeights::NVFP4 ? factor[chosen[k]] : 1.0f);
        }
    uint8_t* d_all = upload(all);
    float* d_factor = upload(factor);
    int32_t* d_chosen = upload(chosen);
    half* d_input = upload(input);
    half* d_out = nullptr;
    require(cudaMalloc(&d_out, 2 * rows * 2) == cudaSuccess, "cudaMalloc");
    const float* f = format == MoeWeights::NVFP4 ? d_factor : nullptr;

    launch_gemv_fp4_indexed(d_input, d_chosen, d_all, format, d_out, stride, cols, 2, cols, rows, nullptr, nullptr, nullptr, f);
    const double plain = rel(to_float(d_out, 2 * rows), want);
    require(plain < 2e-3, std::string(name) + ": GEMV indexado con error " + std::to_string(plain));

    // Con caché: el experto 2 en el hueco 1 de la VRAM; el 1 se lee de la copia (sitio 1).
    std::vector<uint8_t> slots(2 * stride, 0);
    std::memcpy(slots.data() + stride, experts[2].bytes.data(), stride);
    const std::vector<int32_t> map = {-1, -2, 1, -4};
    uint8_t* d_slots = upload(slots);
    int32_t* d_map = upload(map);
    require(cudaMemset(d_out, 0, 2 * rows * 2) == cudaSuccess, "limpiar");
    launch_gemv_fp4_indexed(d_input, d_chosen, d_all, format, d_out, stride, cols, 2, cols, rows, nullptr, d_map, d_slots, f);
    const double cached = rel(to_float(d_out, 2 * rows), want);
    require(cached < 2e-3, std::string(name) + ": GEMV con caché con error " + std::to_string(cached));

    // Descompresión: exacta.
    half* d_dense = nullptr;
    require(cudaMalloc(&d_dense, size_t(rows) * cols * 2) == cudaSuccess, "cudaMalloc");
    launch_dequant_fp4(d_all + 3 * stride, format, d_dense, rows, cols, nullptr);
    const std::vector<float> dense = to_float(d_dense, size_t(rows) * cols);
    for (size_t i = 0; i < dense.size(); ++i) {
        require(dense[i] == experts[3].values[i], std::string(name) + ": la descompresión no es exacta en " + std::to_string(i));
    }
    // Prefill: M tokens contra el experto 3, por el producto directo (M ≤ kFp4FewRows) o descomprimido.
    const float f3 = format == MoeWeights::NVFP4 ? factor[3] : 1.0f;
    double worst = 0;
    for (int M : {1, 3, 7, 16, 21}) {
        std::vector<half> xs(size_t(M) * cols);
        for (auto& x : xs) x = __float2half(gauss(rng));
        std::vector<double> expect(size_t(M) * rows);
        for (int m = 0; m < M; ++m)
            for (int r = 0; r < rows; ++r) {
                double acc = 0;
                for (int c = 0; c < cols; ++c)
                    acc += double(__half2float(xs[size_t(m) * cols + c])) * experts[3].values[size_t(r) * cols + c];
                expect[size_t(m) * rows + r] = acc * f3;
            }
        half* d_xs = upload(xs);
        half* d_res = nullptr;
        require(cudaMalloc(&d_res, size_t(M) * rows * 2) == cudaSuccess, "cudaMalloc");
        if (M <= kFp4FewRows) {
            launch_matmul_fp4_few(d_xs, d_all + 3 * stride, format, d_res, M, cols, rows, f3, nullptr);
        } else {
            launch_dequant_fp4(d_all + 3 * stride, format, d_dense, rows, cols, nullptr);
            launch_matmul_fp16_cublas_scaled(d_xs, d_dense, d_res, M, cols, rows, f3, nullptr);
        }
        const double e = rel(to_float(d_res, size_t(M) * rows), expect);
        require(e < 2e-3, std::string(name) + ": prefill con " + std::to_string(M) + " tokens, error " + std::to_string(e));
        worst = std::max(worst, e);
        cudaFree(d_xs);
        cudaFree(d_res);
    }
    require(cudaDeviceSynchronize() == cudaSuccess, "sincronizar");
    std::printf("%s, %d columnas: GEMV %.2e, con caché %.2e, descompresión exacta, prefill %.2e\n", name, cols, plain,
                cached, worst);
    for (void* p : std::initializer_list<void*>{d_all, d_factor, d_chosen, d_input, d_out, d_slots, d_map, d_dense}) cudaFree(p);
}

// El MoE entero (gate_up y down) por el decode y por el prefill, que tienen que coincidir.
void check_moe(MoeWeights format, const char* name) {
    std::mt19937 rng(7);
    const int E = 4, H = 256, I = 288, P = 288, K = 2;
    std::vector<uint8_t> gate_up, down;
    for (int e = 0; e < E; ++e) {
        // Pesos MXFP8 de hasta 448·2^-10, como los de un checkpoint (con 2^-4 la capa oculta desborda FP16).
        const Matrix g = random_matrix(format, 2 * I, H, rng, 113), d = random_matrix(format, H, P, rng, 113);
        gate_up.insert(gate_up.end(), g.bytes.begin(), g.bytes.end());
        down.insert(down.end(), d.bytes.begin(), d.bytes.end());
    }
    std::vector<float> gf = {0.01f, 0.02f, 0.005f, 0.015f}, df = {0.02f, 0.01f, 0.03f, 0.005f};
    std::normal_distribution<float> gauss(0.0f, 0.5f);
    std::vector<half> input(H);
    for (auto& x : input) x = __float2half(gauss(rng));
    const std::vector<int32_t> ids = {3, 0};
    const std::vector<float> weights = {0.7f, 0.3f};
    uint8_t* d_gu = upload(gate_up);
    uint8_t* d_down = upload(down);
    float* d_gf = upload(gf);
    float* d_df = upload(df);
    half* d_in = upload(input);
    int32_t* d_ids = upload(ids);
    float* d_w = upload(weights);
    half *s1, *s2, *s3, *out_decode, *out_prefill;
    for (half** p : {&s1, &s2, &s3, &out_decode, &out_prefill}) require(cudaMalloc(p, size_t(K) * 2 * I * 2) == cudaSuccess, "cudaMalloc");
    const MoeFactors factors = format == MoeWeights::NVFP4 ? MoeFactors{d_gf, d_df} : MoeFactors{};
    launch_moe_experts_decode(d_in, d_ids, d_w, d_gu, format, d_down, format, s1, s2, s3, out_decode, K, H, I, P, nullptr,
                              MoeActivation(true), nullptr, factors);
    run_moe_experts_reference(d_in, d_ids, d_w, d_gu, format, d_down, format, out_prefill, 1, E, K, H, I, P, nullptr,
                              MoeActivation(true), nullptr, factors);
    const std::vector<float> a = to_float(out_decode, H), b = to_float(out_prefill, H);
    std::vector<double> bd(b.begin(), b.end());
    const double r = rel(a, bd);
    double norm = 0;
    for (float v : b) norm += double(v) * v;
    require(norm > 0 && std::isfinite(norm), std::string(name) + ": salida vacía o no finita");
    require(r < 5e-3, std::string(name) + ": decode y prefill se apartan " + std::to_string(r));
    std::printf("%s: MoE por decode y por prefill, %.2e\n", name, r);
    for (void* p : std::initializer_list<void*>{d_gu, d_down, d_gf, d_df, d_in, d_ids, d_w, s1, s2, s3, out_decode, out_prefill}) cudaFree(p);
}

}  // namespace

// El prefill de un experto NVFP4: pesos descomprimidos sin su factor (hasta 6·448) y el factor como alpha
// del GEMM. Con el `down` del Inkling 2 (47 tokens, 1152 → 2304) cuBLAS partía K en Turing y juntaba
// los trozos en FP16 antes de aplicar alpha: salía infinito («MoE expertos: índice fuera de rango» en la
// capa siguiente). La suma tiene que hacerse en FP32 (launch_matmul_fp16_cublas_scaled).
void check_scaled_gemm() {
    constexpr int M = 47, K = 1152, N = 2304;
    constexpr float alpha = 1.4e-4f;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> weight(-2688.0f, 2688.0f), input(0.0f, 30.0f);
    std::vector<half> w(size_t(N) * K), x(size_t(M) * K);
    for (auto& v : w) v = __float2half(weight(rng));
    for (auto& v : x) v = __float2half(input(rng));
    // Las filas de pesos con el mismo signo: sumas de ~1e8 antes de alpha, como las de verdad.
    for (int n = 0; n < N; n += 7)
        for (int k = 0; k < K; ++k) w[size_t(n) * K + k] = __float2half(fabsf(__half2float(w[size_t(n) * K + k])));
    std::vector<double> expect(size_t(M) * N);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            for (int k = 0; k < K; ++k)
                acc += double(__half2float(x[size_t(m) * K + k])) * double(__half2float(w[size_t(n) * K + k]));
            expect[size_t(m) * N + n] = acc * alpha;
        }
    half* d_w = upload(w);
    half* d_x = upload(x);
    half* d_out = nullptr;
    require(cudaMalloc(&d_out, size_t(M) * N * 2) == cudaSuccess, "cudaMalloc");
    launch_matmul_fp16_cublas_scaled(d_x, d_w, d_out, M, K, N, alpha, nullptr);
    const std::vector<float> got = to_float(d_out, size_t(M) * N);
    for (float v : got) require(std::isfinite(v), "GEMM escalado: salida no finita (la suma no se hizo en FP32)");
    const double e = rel(got, expect);
    require(e < 2e-3, "GEMM escalado: error " + std::to_string(e));
    std::printf("GEMM escalado con pesos sin factor (%dx%dx%d): error %.2e\n", M, K, N, e);
    for (void* p : std::initializer_list<void*>{d_w, d_x, d_out}) cudaFree(p);
}

int main() {
    try {
        for (int cols : {288, 384}) {
            check_format(MoeWeights::NVFP4, "NVFP4", cols);
            check_format(MoeWeights::MXFP8, "MXFP8", cols);
        }
        check_moe(MoeWeights::NVFP4, "NVFP4");
        check_moe(MoeWeights::MXFP8, "MXFP8");
        check_scaled_gemm();
        std::printf("MoeFp4Test: bien\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MoeFp4Test: %s\n", e.what());
        return 1;
    }
}
