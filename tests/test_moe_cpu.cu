// Expertos de un MoE en la CPU (src/experts/moe_cpu.hpp, kernels/moe/moe_host.cu), sin modelo:
//   - los hilos hacen cada tarea una vez, también tras dormirse;
//   - el producto AVX2 da lo que dice el formato, con bloques al azar y con todo al máximo;
//   - el decode repartido da lo mismo que el de la GPU sola, con 0, 3 y 8 de 8 expertos en la VRAM.
#include "cpu_pool.hpp"
#include "kernels.hpp"
#include "moe_cpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;
using namespace helios::kernels;
using moe_cpu::Format;

namespace {

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

unsigned field5(const uint8_t* p, int bit) { return ((p[bit / 8] | unsigned(p[bit / 8 + 1]) << 8) >> (bit & 7)) & 31u; }
double half_at(const uint8_t* p) { return __half2float(__ushort_as_half(uint16_t(p[0] | p[1] << 8))); }

// El peso k de un superbloque, según kernels/matmul/hqs_v4_gemv.cuh y kernels/matmul/hqs_common.cuh.
double fp8(uint8_t b) {
    const int e = b >> 3 & 15, m = b & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : m * std::ldexp(1.0, -9);
    return b & 0x80 ? -v : v;
}
// Los de kernels/moe/moe_fp4.cu van por filas enteras: `row` es la fila y k la columna.
double weight_fp(Format f, const uint8_t* row, int columns, int k) {
    if (f == Format::MXFP8) return row[columns + k / 32] ? fp8(row[k]) * std::ldexp(1.0, row[columns + k / 32] - 127) : 0.0;
    static const double values[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const int code = k & 1 ? row[k / 2] >> 4 : row[k / 2] & 15;
    return (code & 8 ? -values[code & 7] : values[code]) * fp8(row[columns / 2 + k / 16]);
}
double weight(Format f, const uint8_t* b, int k) {
    if (f == Format::HQ31G16) {
        const int g = k / 16, shift = g % 2 == 0 ? 4 : 0;
        const int s = b[8 + g / 2] >> shift & 15, m = b[16 + g / 2] >> shift & 15;
        const int at = 24 + k / 8 * 3;
        const unsigned bits = b[at] | unsigned(b[at + 1]) << 8 | unsigned(b[at + 2]) << 16;
        const int q = int(bits >> (k % 8 * 3) & 7);
        return q * half_at(b) * s / 105.0 + half_at(b + 4) + half_at(b + 2) * m / 15.0;
    }
    if (f == Format::HQ52)
        return (double(field5(b + 24 + k / 8 * 5, k % 8 * 5)) - 16) * half_at(b) * field5(b + 4, k / 8 * 5) / 31.0;
    const int code = k & 1 ? b[24 + k / 2] >> 4 : b[24 + k / 2] & 15;
    return half_at(b) * field5(b + 4, k / 16 * 5) * code - half_at(b + 2) * field5(b + 4, 80 + k / 16 * 5);
}

bool is_fp(Format f) { return f == Format::NVFP4 || f == Format::MXFP8; }
const char* name_of(Format f) {
    return f == Format::HQ44 ? "hq44" : f == Format::HQ52 ? "hq52" : f == Format::HQ31G16 ? "hq31_g16"
         : f == Format::NVFP4 ? "nvfp4" : "mxfp8";
}

std::vector<uint8_t> random_weights(Format f, size_t rows, int columns, std::mt19937& rng) {
    if (is_fp(f)) {
        const size_t bytes = moe_cpu::row_bytes(f, columns), codes = size_t(f == Format::NVFP4 ? columns / 2 : columns);
        std::vector<uint8_t> w(rows * bytes);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = uint8_t(rng());
            if (i % bytes >= codes) w[i] = f == Format::NVFP4 ? uint8_t(8 + rng() % 40) : uint8_t(108 + rng() % 6);   // escalas
            else if (f == Format::MXFP8 && (w[i] & 0x7F) == 0x7F) w[i] ^= 1;   // 0x7F es NaN en E4M3
        }
        return w;
    }
    const size_t bytes = moe_cpu::block_bytes(f), blocks = rows * size_t(columns / 256);
    std::vector<uint8_t> w(blocks * bytes);
    for (auto& v : w) v = uint8_t(rng());
    std::uniform_real_distribution<float> scale(2e-4f, 8e-4f);
    for (size_t b = 0; b < blocks; ++b) {
        const uint16_t d = __half_as_ushort(__float2half(scale(rng) * (f == Format::HQ52 ? 31.0f : 1.0f)));
        const uint16_t low = __half_as_ushort(__float2half(scale(rng) * 7.5f));
        std::memcpy(&w[b * bytes], &d, 2);
        std::memcpy(&w[b * bytes + 2], &low, 2);
        if (f == Format::HQ31G16) {
            // min_base, el mínimo de todo el superbloque (negativo, como el que guarda el convertidor).
            const uint16_t base = __half_as_ushort(__float2half(-scale(rng) * 4.0f));
            std::memcpy(&w[b * bytes + 4], &base, 2);
        }
    }
    return w;
}

void test_pool() {
    for (int threads : {1, 2, 5, 0}) {
        CpuPool pool(threads);
        std::vector<int> hits(1000);
        for (int round = 0; round < 3000; ++round) {
            const int tasks = 1 + round % 37;
            pool.run(tasks, [&](int i) { ++hits[size_t(i)]; });
            if (round % 1000 == 999) std::this_thread::sleep_for(std::chrono::milliseconds(12));   // que se duerman
        }
        int expected = 0;
        for (int round = 0; round < 3000; ++round) expected += 1 + round % 37;
        int total = 0;
        for (int h : hits) total += h;
        require(total == expected && hits[0] == 3000, "CpuPool: tareas perdidas o repetidas");
    }
    std::cout << "hilos: OK" << std::endl;
}

void test_rows(Format f, int columns, bool extreme) {
    std::mt19937 rng(11);
    constexpr int ROWS = 96;
    auto w = random_weights(f, ROWS, columns, rng);
    std::vector<float> x(size_t(columns), 0.0f);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = extreme ? 3.0f : normal(rng) * (rng() % 101 == 0 ? 30.0f : 1.0f);
    if (extreme) {
        // Códigos y escalas al máximo y una entrada constante: la suma entera más grande posible.
        // hq31_g16 guarda min_base en los bytes 4-5: se deja como está.
        const size_t from = f == Format::HQ31G16 ? 6 : 4;
        for (size_t b = 0; b < w.size(); b += moe_cpu::block_bytes(f)) std::memset(&w[b + from], 0xFF, moe_cpu::block_bytes(f) - from);
    }
    moe_cpu::Input input;
    moe_cpu::prepare(x.data(), columns, input);
    std::vector<float> got(ROWS);
    moe_cpu::rows_dot(f, w.data(), ROWS, input, got.data());
    double error = 0, norm = 0;
    for (int r = 0; r < ROWS; ++r) {
        double sum = 0;
        for (int k = 0; k < columns; ++k)
            sum += x[size_t(k)] * (is_fp(f) ? weight_fp(f, &w[size_t(r) * moe_cpu::row_bytes(f, columns)], columns, k) : weight(f, &w[(size_t(r) * size_t(columns / 256) + size_t(k / 256)) * moe_cpu::block_bytes(f)], k % 256));
        error += (got[size_t(r)] - sum) * (got[size_t(r)] - sum);
        norm += sum * sum;
    }
    const double relative = std::sqrt(error / norm);
    std::cout << name_of(f) << " " << columns << (extreme ? " al máximo" : "") << ": error " << relative << std::endl;
    require(relative < 5e-4, "el producto de la CPU no da lo que dice el formato");
}

// Como la caché de expertos, pero con un reparto fijo: los primeros `resident` están en la VRAM.
struct FakeHost : MoeHostCompute {
    CpuPool pool{4};
    moe_cpu::Runner runner{pool};
    MoeHostBuffers staging;
    const uint8_t *gate_up, *down;
    size_t gate_bytes, down_bytes;
    Format gate_format, down_format;
    int resident;
    float gate_factor = 1.0f, down_factor = 1.0f;
    std::vector<moe_cpu::Expert> work;
    FakeHost(int H, int K) : staging(H, K) {}
    MoeHostBuffers& buffers(int, int) override { return staging; }
    int split(const int32_t*, MoeHostBuffers& b, int K) override {
        work.clear();
        int n = 0;
        for (int k = 0; k < K; ++k) {
            const int e = b.indices[k];
            if (e < resident) {
                b.gpu_indices[n] = e;
                b.gpu_weights[n++] = b.weights[k];
            } else {
                work.push_back({gate_up + size_t(e) * gate_bytes, down + size_t(e) * down_bytes, b.weights[k], gate_factor, down_factor});
            }
        }
        return n;
    }
    void compute(const int32_t*, MoeHostBuffers& b, const MoeHostShape& s) override {
        moe_cpu::Shape shape;
        shape.H = s.H;
        shape.I = s.I;
        shape.P = s.P;
        shape.gate_up = gate_format;
        shape.down = down_format;
        shape.act = s.act.kind == 2 ? moe_cpu::Activation::Inkling : s.act.kind == 1 ? moe_cpu::Activation::Silu : moe_cpu::Activation::Gelu;
        shape.gate_cap = s.act.gate_cap;
        shape.up_cap = s.act.up_cap;
        runner.run(shape, b.input, work.data(), int(work.size()), b.sums);
    }
};

template <typename T> T* to_device(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T)));
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

MoeWeights moe_weights(Format f) {
    return f == Format::HQ44 ? MoeWeights::HQ44 : f == Format::HQ52 ? MoeWeights::HQ52 : f == Format::HQ31G16 ? MoeWeights::HQ31G16
         : f == Format::NVFP4 ? MoeWeights::NVFP4 : MoeWeights::MXFP8;
}

void test_hybrid(Format gate_format, Format down_format, MoeActivation act, int H, int I, int P) {
    constexpr int E = 16, K = 8;
    std::mt19937 rng(5);
    const auto gate_up = random_weights(gate_format, size_t(E) * 2 * I, H, rng);
    const auto down = random_weights(down_format, size_t(E) * H, P, rng);
    std::normal_distribution<float> normal;
    std::vector<half> input(size_t(H), __float2half(0.0f));
    for (auto& v : input) v = __float2half(normal(rng));
    const std::vector<int32_t> ids = {1, 14, 0, 9, 2, 11, 7, 15};
    const std::vector<float> weights = {0.3f, 0.2f, 0.15f, 0.1f, 0.1f, 0.06f, 0.05f, 0.04f};
    std::vector<int32_t> map(E);
    for (int e = 0; e < E; ++e) map[size_t(e)] = e;
    half *dx = to_device(input), *s1, *s2, *s3, *out;
    int32_t *dids = to_device(ids), *dmap = to_device(map), *record;
    float* dweights = to_device(weights);
    uint8_t *dgate = to_device(gate_up), *ddown = to_device(down);
    ck(cudaMalloc(&s1, size_t(K) * 2 * I * 2));
    ck(cudaMalloc(&s2, size_t(K) * P * 2));
    ck(cudaMalloc(&s3, size_t(K) * H * 2));
    ck(cudaMalloc(&out, size_t(H) * 2));
    ck(cudaMalloc(&record, K * 4));
    const MoeExpertCache cache{dmap, dgate, ddown, record};
    // nvfp4 lleva un factor por experto, aquí el mismo para todos.
    const float gate_factor = gate_format == Format::NVFP4 ? 0.02f : 1.0f, down_factor = down_format == Format::NVFP4 ? 0.03f : 1.0f;
    float *dgf = to_device(std::vector<float>(E, gate_factor)), *ddf = to_device(std::vector<float>(E, down_factor));
    MoeFactors factors;
    if (gate_format == Format::NVFP4) factors.gate_up = dgf;
    if (down_format == Format::NVFP4) factors.down = ddf;
    const auto decode = [&] {
        ck(cudaMemset(out, 0x55, size_t(H) * 2));
        launch_moe_experts_decode(dx, dids, dweights, dgate, moe_weights(gate_format), ddown, moe_weights(down_format), s1, s2, s3, out, K, H, I, P, nullptr,
                                  act, &cache, factors);
        std::vector<half> y(static_cast<size_t>(H));
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(y.data(), out, y.size() * 2, cudaMemcpyDeviceToHost));
        return y;
    };
    const auto reference = decode();
    FakeHost host(H, K);
    host.gate_up = gate_up.data();
    host.down = down.data();
    host.gate_bytes = gate_up.size() / E;
    host.down_bytes = down.size() / E;
    host.gate_format = gate_format;
    host.gate_factor = gate_factor;
    host.down_factor = down_factor;
    host.down_format = down_format;
    set_moe_host_compute(dmap, &host);
    for (int resident : {0, 3, E}) {
        host.resident = resident;
        const auto got = decode();
        double error = 0, norm = 0;
        for (int h = 0; h < H; ++h) {
            const double a = __half2float(reference[size_t(h)]), b = __half2float(got[size_t(h)]);
            error += (a - b) * (a - b);
            norm += a * a;
        }
        const double relative = std::sqrt(error / norm);
        std::cout << "repartido H " << H << " I " << I << " P " << P << " " << name_of(gate_format) << "/" << name_of(down_format) << " act " << act.kind << ", " << K - int(host.work.size())
                  << " de " << K << " en la GPU: error " << relative << std::endl;
        require(norm > 0 && relative < 2e-3, "el decode repartido se aparta del de la GPU");
        if (resident == E) require(relative == 0, "con todo en la VRAM tiene que salir idéntico");
    }
    set_moe_host_compute(dmap, nullptr);
    for (void* p : {(void*)dx, (void*)s1, (void*)s2, (void*)s3, (void*)out, (void*)dids, (void*)dmap, (void*)record, (void*)dweights,
                    (void*)dgate, (void*)ddown, (void*)dgf, (void*)ddf})
        cudaFree(p);
}

}  // namespace

// El prefill corto (moe_cpu::run_batch): varios tokens por experto, cada trozo de pesos leído una vez. Tiene que
// dar, token a token, exactamente lo que da el Runner de un token con los mismos expertos en el mismo orden.
void test_batch(Format gate_format, Format down_format, int H, int I, int P) {
    constexpr int E = 6, L = 7;
    std::mt19937 rng(77);
    const size_t gate_bytes = moe_cpu::row_bytes(gate_format, H) * size_t(2 * I);
    const size_t down_bytes = moe_cpu::row_bytes(down_format, P) * size_t(H);
    const std::vector<uint8_t> gate_up = random_weights(gate_format, size_t(E) * 2 * I, H, rng);
    const std::vector<uint8_t> down = random_weights(down_format, size_t(E) * H, P, rng);
    std::vector<uint16_t> inputs(size_t(L) * H);
    for (uint16_t& v : inputs) v = __half_as_ushort(__float2half(float(int(rng() % 2001) - 1000) * 1.0e-3f));
    // Qué expertos usa cada token y con qué peso (el experto 4 no lo usa nadie).
    std::vector<std::vector<int>> tokens_of(E);
    std::vector<std::vector<float>> weights_of(E);
    for (int t = 0; t < L; ++t)
        for (int e : {t % 4, (t + 1) % 4, 5}) {
            tokens_of[size_t(e)].push_back(t);
            weights_of[size_t(e)].push_back(0.1f + 0.05f * float(t + e));
        }
    moe_cpu::Shape shape;
    shape.H = H;
    shape.I = I;
    shape.P = P;
    shape.gate_up = gate_format;
    shape.down = down_format;
    CpuPool pool{4};
    moe_cpu::Runner runner{pool};
    std::vector<float> want(size_t(L) * H);
    for (int t = 0; t < L; ++t) {
        std::vector<moe_cpu::Expert> work;
        for (int e = 0; e < E; ++e)
            for (size_t j = 0; j < tokens_of[size_t(e)].size(); ++j)
                if (tokens_of[size_t(e)][j] == t)
                    work.push_back({&gate_up[size_t(e) * gate_bytes], &down[size_t(e) * down_bytes], weights_of[size_t(e)][j]});
        runner.run(shape, &inputs[size_t(t) * H], work.data(), int(work.size()), &want[size_t(t) * H]);
    }
    std::vector<std::vector<int32_t>> tokens32(E);
    std::vector<moe_cpu::BatchExpert> batch;
    for (int e = 0; e < E; ++e) {
        if (tokens_of[size_t(e)].empty()) continue;
        tokens32[size_t(e)].assign(tokens_of[size_t(e)].begin(), tokens_of[size_t(e)].end());
        moe_cpu::BatchExpert b;
        b.gate_up = &gate_up[size_t(e) * gate_bytes];
        b.down = &down[size_t(e) * down_bytes];
        b.tokens = tokens32[size_t(e)].data();
        b.weights = weights_of[size_t(e)].data();
        b.count = int(tokens32[size_t(e)].size());
        batch.push_back(b);
    }
    std::vector<float> got(size_t(L) * H, 0.0f);
    moe_cpu::run_batch(pool, shape, batch.data(), int(batch.size()), inputs.data(), L, got.data());
    require(got == want, "run_batch no da lo mismo que el Runner token a token");
    std::cout << "  por lotes: " << L << " tokens y " << batch.size() << " expertos, iguales bit a bit al Runner" << std::endl;
}

int main() {
    try {
        test_pool();
        if (!moe_cpu::supported()) {
            std::cout << "SALTADA: esta CPU no tiene AVX2, FMA y F16C" << std::endl;
            return 0;
        }
        for (Format f : {Format::HQ44, Format::HQ52, Format::HQ31G16})
            for (int columns : {256, 512, 2048, 2816}) {
                test_rows(f, columns, false);
                test_rows(f, columns, true);
            }
        for (Format f : {Format::NVFP4, Format::MXFP8})
            for (int columns : {32, 352, 1152, 2048}) test_rows(f, columns, false);
        test_batch(Format::HQ44, Format::HQ52, 2048, 512, 512);
        test_batch(Format::HQ44, Format::HQ52, 2816, 704, 768);
        test_hybrid(Format::HQ44, Format::HQ52, true, 2048, 512, 512);    // Qwen 3.6 y Qwen4 35B
        test_hybrid(Format::HQ44, Format::HQ44, true, 2048, 512, 512);
        test_hybrid(Format::HQ44, Format::HQ52, false, 2816, 704, 768);   // Gemma 4 26B
        test_hybrid(Format::HQ31G16, Format::HQ44, true, 2048, 512, 512);   // Qwen4 35B hq3, capas 0-23
        test_hybrid(Format::HQ31G16, Format::HQ31G16, true, 2048, 512, 512);
        test_hybrid(Format::NVFP4, Format::NVFP4, MoeActivation::inkling(10.0f, 10.0f), 2048, 1152, 1152);   // Inkling 2
        test_hybrid(Format::MXFP8, Format::MXFP8, MoeActivation::inkling(10.0f, 10.0f), 2048, 1152, 1152);
    } catch (const std::exception& e) {
        std::cerr << "FALLA: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "test_moe_cpu: OK" << std::endl;
    return 0;
}
