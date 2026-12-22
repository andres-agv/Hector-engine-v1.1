// Qwen4 MoE: los kernels de las hyper-connections y de la PLE de n-gramas (kernels/hyper_conn.cu)
// contra un cálculo en CPU en doble precisión. Los ids de los n-gramas, contra los que da
// transformers (Qwen4MoeTextNGramEmbedding, rama main del 2026-12-04) para la misma secuencia,
// con el eos en medio, dos seguidos, el token 0 y el id más alto; y la propiedad de la que
// dependen prefill y decode: por partes, con la historia y el estado de la convolución
// dilatada, sale lo mismo que de golpe.
#include "kernels.hpp"
#include "../src/file_rows.hpp"
#include "../src/platform.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace helios::kernels;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { std::cerr << "FAIL: " << message << std::endl; std::exit(1); }
}
void ok(cudaError_t error, const std::string& where) {
    require(error == cudaSuccess, where + ": " + cudaGetErrorString(error));
}

template <typename T> struct Device {
    T* p = nullptr; size_t n = 0;
    explicit Device(size_t count) : n(count) { ok(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc"); ok(cudaMemset(p, 0, count * sizeof(T)), "memset"); }
    ~Device() { cudaFree(p); }
    void put(const std::vector<T>& v) { require(v.size() == n, "tamaño"); ok(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice), "subir"); }
    std::vector<T> get() const { std::vector<T> v(n); ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "bajar"); return v; }
};

// Los valores pasan por FP16 antes de usarse en la CPU: la referencia ve lo mismo que la GPU.
std::vector<half> halves(std::mt19937& rng, size_t n, float scale, std::vector<double>* seen, float center = 0.0f) {
    std::normal_distribution<float> d(center, scale);
    std::vector<half> v(n);
    seen->resize(n);
    for (size_t i = 0; i < n; ++i) { v[i] = __float2half(d(rng)); (*seen)[i] = double(__half2float(v[i])); }
    return v;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

double worst(const std::vector<half>& got, const std::vector<double>& want, const std::string& what) {
    require(got.size() == want.size(), what + ": tamaños distintos");
    double scale = 0.0, error = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        require(std::isfinite(__half2float(got[i])), what + ": valor no finito");
        scale = std::max(scale, std::abs(want[i]));
        error = std::max(error, std::abs(double(__half2float(got[i])) - want[i]));
    }
    return error / std::max(scale, 1e-9);
}
void close(const std::vector<half>& got, const std::vector<double>& want, const std::string& what) {
    const double e = worst(got, want, what);
    require(e < 4e-3, what + ": error " + std::to_string(e));
    std::cout << "  " << what << ": error " << e << std::endl;
}

constexpr int N = 4, D = 96, R = 24;
constexpr size_t ROWS = 5;

void hyper_connections(std::mt19937& rng) {
    std::vector<double> x, w, u, y, iw;
    Device<half> dx(ROWS * N * D), dw(N * D), dout(ROWS * N * D);
    dx.put(halves(rng, ROWS * N * D, 1.5f, &x));
    dw.put(halves(rng, N * D, 0.1f, &w, 1.0f));
    launch_hc_rmsnorm(dx.p, dw.p, dout.p, ROWS, D, N, 1e-6f, nullptr);
    std::vector<double> want(ROWS * N * D);
    for (size_t r = 0; r < ROWS; ++r) {
        for (int k = 0; k < N; ++k) {
            const double* g = &x[(r * N + k) * D];
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += g[d] * g[d];
            const double s = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int d = 0; d < D; ++d) want[(r * N + k) * D + d] = g[d] * s * w[k * D + d];
        }
    }
    close(dout.get(), want, "hc_rmsnorm");

    Device<half> dsmall(ROWS * D), dexp(ROWS * N * D);
    std::vector<double> small;
    dsmall.put(halves(rng, ROWS * D, 1.0f, &small));
    launch_hc_expand(dsmall.p, dexp.p, ROWS, N, D, nullptr);
    for (size_t i = 0; i < want.size(); ++i) want[i] = small[(i / (N * D)) * D + i % D];
    close(dexp.get(), want, "hc_expand");

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<double> a;
        Device<half> da(ROWS * R);
        da.put(halves(rng, ROWS * R, 2.0f, &a));
        launch_hc_act(da.p, ROWS * R, 0.25f, mode, nullptr);
        std::vector<double> want_a(a.size());
        for (size_t i = 0; i < a.size(); ++i) want_a[i] = mode == 0 ? silu(a[i] * 0.25) : 2.0 * sigmoid(a[i] * 0.25);
        close(da.get(), want_a, mode == 0 ? "hc_act silu" : "hc_act 2·sigmoide");
    }

    Device<half> du(ROWS * N * D), dmix(ROWS * D);
    du.put(halves(rng, ROWS * N * D, 2.0f, &u));
    launch_hc_mix(dx.p, du.p, dmix.p, ROWS, N, D, nullptr);
    std::vector<double> want_mix(ROWS * D, 0.0);
    for (size_t r = 0; r < ROWS; ++r)
        for (int k = 0; k < N; ++k)
            for (int d = 0; d < D; ++d)
                want_mix[r * D + d] += sigmoid(u[(r * N + k) * D + d]) * x[(r * N + k) * D + d] / N;
    close(dmix.get(), want_mix, "hc_mix");

    Device<half> dy(ROWS * D), diw(ROWS * N);
    dy.put(halves(rng, ROWS * D, 1.0f, &y));
    diw.put(halves(rng, ROWS * N, 0.5f, &iw, 1.0f));
    launch_hc_inject(dx.p, diw.p, dy.p, ROWS, N, D, nullptr);
    for (size_t i = 0; i < want.size(); ++i) {
        const size_t r = i / (N * D), k = (i / D) % N;
        want[i] = x[i] + iw[r * N + k] * y[r * D + i % D];
    }
    close(dx.get(), want, "hc_inject");
}

// Lo que da transformers para el sintético de tools/qwen4/qwen4_sintetico.py (vocabulario de
// 248.320, base 1.000, semilla 1234, capa PLE 0): multiplicadores, tamaños y desplazamientos de
// las 16 cabezas, y los ids de cada token de la secuencia.
const int64_t kMult[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
const int32_t kSizes[16] = {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097};
const int32_t kOffsets[16] = {0, 1009, 2022, 3041, 4062, 5093, 6126, 7165, 8214, 9265, 10326, 11389, 12458, 13545, 14636, 15729};
const std::vector<int32_t> kTokens = {760, 6511, 248044, 314, 9338, 0, 248319, 248044, 248044, 13, 0, 248044};
const int32_t kIds[12][16] = {
    {551, 1893, 2302, 3592, 4218, 5581, 6735, 7905, 8348, 9684, 11033, 12378, 12521, 14255, 15201, 15997},
    {859, 1941, 2853, 3306, 4165, 5392, 6573, 7962, 8752, 9422, 10397, 12368, 12602, 14122, 15461, 16549},
    {808, 1369, 2528, 3396, 4230, 5560, 7080, 7657, 8623, 9437, 10702, 12199, 13424, 13676, 15510, 15840},
    {836, 1927, 2637, 3499, 4848, 5962, 6201, 7991, 8561, 9598, 10822, 11661, 12763, 13874, 14843, 16359},
    {480, 1467, 2961, 3781, 4442, 5903, 6926, 7317, 9137, 9378, 10519, 11656, 13388, 14357, 15329, 16076},
    {897, 1032, 2106, 3504, 4104, 5531, 7113, 7661, 8500, 9425, 10517, 12426, 13169, 13691, 15379, 16382},
    {210, 1937, 2596, 3208, 4882, 5683, 6976, 7967, 8266, 9648, 11216, 12208, 12534, 14528, 14795, 16400},
    {524, 1219, 2409, 3086, 4284, 6051, 6134, 8014, 8588, 9425, 11254, 11587, 13366, 14151, 14646, 16138},
    {641, 1042, 2518, 3989, 4521, 5886, 6558, 8176, 9177, 9509, 10737, 12294, 13370, 13759, 14883, 15984},
    {829, 1781, 2326, 3701, 4833, 5469, 6497, 7806, 8416, 10176, 10931, 11715, 13226, 14408, 15426, 15739},
    {968, 1785, 2236, 3239, 4246, 5635, 6178, 8019, 8935, 10108, 10878, 12426, 13339, 13641, 14642, 16712},
    {669, 1106, 2795, 3227, 4602, 5877, 6444, 7397, 8769, 10165, 10356, 11697, 12753, 14376, 15035, 16651}};

void ngrams() {
    std::vector<int32_t> params = {3, 8, 248044, 248056};
    for (int64_t m : kMult) { params.push_back(int32_t(uint32_t(uint64_t(m)))); params.push_back(int32_t(uint64_t(m) >> 32)); }
    params.insert(params.end(), kSizes, kSizes + 16);
    params.insert(params.end(), kOffsets, kOffsets + 16);
    require(params.size() == PleParams::count(3, 16), "PleParams::count");
    const int L = int(kTokens.size());
    Device<int32_t> dparams(params.size()), dtokens(L), dids(size_t(L) * 16);
    dparams.put(params);
    dtokens.put(kTokens);
    // De golpe, y en tres partes con la historia de una a otra: el corte cae justo antes y
    // justo después de un eos.
    for (const std::vector<int>& parts : {std::vector<int>{L}, std::vector<int>{2, 1, 9}, std::vector<int>{8, 4}}) {
        Device<float> hist(2);
        int at = 0;
        for (int part : parts) {
            launch_ple_ngram(dtokens.p + at, hist.p, dparams.p, dids.p + size_t(at) * 16, part, nullptr);
            at += part;
        }
        const std::vector<int32_t> got = dids.get();
        for (int t = 0; t < L; ++t)
            for (int h = 0; h < 16; ++h)
                require(got[size_t(t) * 16 + h] == kIds[t][h],
                        "ple_ngram: token " + std::to_string(t) + " cabeza " + std::to_string(h) + " da " +
                        std::to_string(got[size_t(t) * 16 + h]) + " y transformers " + std::to_string(kIds[t][h]));
    }
    std::cout << "  ple_ngram: los ids de transformers, de golpe y por partes" << std::endl;

    // Las filas, de una tabla pequeña.
    const int row = 8;
    std::vector<double> table;
    std::mt19937 rng(3);
    Device<half> dtable(size_t(16800) * row), dout(size_t(L) * 16 * row);
    dtable.put(halves(rng, size_t(16800) * row, 1.0f, &table));
    launch_ple_lookup(dtable.p, PleTableFormat::FP16, dids.p, dout.p, size_t(L) * 16 * row, row, nullptr);
    std::vector<double> want(size_t(L) * 16 * row);
    for (size_t i = 0; i < want.size(); ++i) want[i] = table[size_t(kIds[i / (16 * row)][(i / row) % 16]) * row + i % row];
    close(dout.get(), want, "ple_lookup FP16");
    // La misma tabla en la RAM del proceso, como cuando la GPU no puede leer el fichero
    // mapeado: la CPU copia las filas y el resultado es idéntico.
    PleStaging staging;
    const auto same_from_host = [&](const void* host_table, size_t table_rows, PleTableFormat format, const int32_t* ids,
                                    size_t count, int width, const std::vector<half>& gpu, const std::string& what) {
        Device<half> host_out(count);
        staging.lookup(host_table, nullptr, table_rows, format, ids, host_out.p, count, width, nullptr);
        const std::vector<half> got = host_out.get();
        require(got.size() == gpu.size() && std::memcmp(got.data(), gpu.data(), got.size() * sizeof(half)) == 0,
                what + ": la tabla leída por la CPU no da lo mismo que la de la GPU");
    };
    const std::vector<half> host_fp16 = dtable.get();
    same_from_host(host_fp16.data(), 16800, PleTableFormat::FP16, dids.p, size_t(L) * 16 * row, row, dout.get(),
                   "ple_lookup FP16");

    // Por bloques de 32, con bytes al azar: Q8_0 (d y 32 i8) e IQ4_NL (d y 16 bytes de nibbles).
    const float kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int qrow = 64;                         // dos bloques por fila
    const size_t rows = 16800, blocks = rows * qrow / 32;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    for (const PleTableFormat format : {PleTableFormat::Q8, PleTableFormat::IQ4NL}) {
        const size_t width = format == PleTableFormat::Q8 ? 34 : 18;
        std::vector<uint8_t> raw(blocks * width);
        std::vector<double> values(rows * qrow);
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* block = &raw[b * width];
            const half d = __float2half(scale(rng));
            std::memcpy(block, &d, 2);
            for (size_t k = 2; k < width; ++k) block[k] = uint8_t(byte(rng));
            for (int j = 0; j < 32; ++j) {
                const double q = format == PleTableFormat::Q8
                    ? double(int8_t(block[2 + j]))
                    : double(kValues[j < 16 ? (block[2 + j % 16] & 15) : (block[2 + j % 16] >> 4)]);
                values[b * 32 + j] = double(__half2float(d)) * q;
            }
        }
        Device<uint8_t> dq(raw.size());
        dq.put(raw);
        Device<half> dqout(size_t(L) * 16 * qrow);
        launch_ple_lookup(dq.p, format, dids.p, dqout.p, size_t(L) * 16 * qrow, qrow, nullptr);
        std::vector<double> qwant(size_t(L) * 16 * qrow);
        for (size_t i = 0; i < qwant.size(); ++i) qwant[i] = values[size_t(kIds[i / (16 * qrow)][(i / qrow) % 16]) * qrow + i % qrow];
        const std::string what = format == PleTableFormat::Q8 ? "ple_lookup q8_b32" : "ple_lookup iq4nl_b32";
        close(dqout.get(), qwant, what);
        same_from_host(raw.data(), rows, format, dids.p, size_t(L) * 16 * qrow, qrow, dqout.get(), what);
        // Muchas filas al azar (un prefill largo): la copia va en varios hilos.
        std::uniform_int_distribution<int32_t> pick(0, int32_t(rows) - 1);
        std::vector<int32_t> many(6000);
        for (auto& id : many) id = pick(rng);
        Device<int32_t> dmany(many.size());
        dmany.put(many);
        Device<half> dmany_out(many.size() * qrow);
        launch_ple_lookup(dq.p, format, dmany.p, dmany_out.p, many.size() * qrow, qrow, nullptr);
        same_from_host(raw.data(), rows, format, dmany.p, many.size() * qrow, qrow, dmany_out.get(), what + " (6000 filas)");
    }
    // Un id fuera de la tabla se para en la CPU en vez de leer fuera del mapeo.
    Device<int32_t> bad(1);
    bad.put({int32_t(16800)});
    Device<half> bad_out(row);
    bool refused = false;
    try {
        staging.lookup(host_fp16.data(), nullptr, 16800, PleTableFormat::FP16, bad.p, bad_out.p, row, row, nullptr);
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "ple_lookup desde la CPU: un id fuera de la tabla no se detuvo");
    require(staging.calls() == 5 && staging.rows() == size_t(L) * 16 * 3 + 12000,
            "ple_lookup desde la CPU: cuentas " + std::to_string(staging.calls()) + " " + std::to_string(staging.rows()));
    std::cout << "  ple_lookup desde la CPU: idéntico en FP16, q8_b32 e iq4nl_b32" << std::endl;

    // Leídas del fichero sin mapearlo (FileRows): la tabla empieza en un sitio cualquiera, las filas
    // cruzan páginas, hay repetidas en la tanda y la segunda vuelta sale en parte de su caché.
    {
        const size_t width = 72, count = 300000, start = 12345;
        std::vector<uint8_t> raw(start + width * count);
        for (auto& b : raw) b = uint8_t(byte(rng));
        const std::string path = helios::platform::temp_path("helios_file_rows_test.bin");
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
        {
            helios::FileRows source;
            require(source.open(path, start, width, count), "FileRows: no abre el fichero");
            std::uniform_int_distribution<int32_t> pick(0, int32_t(count) - 1);
            std::vector<int32_t> ids(5000);
            for (auto& id : ids) id = pick(rng);
            for (size_t k = 0; k < 500; ++k) ids[4000 + k] = ids[k];
            ids[4999] = int32_t(count) - 1;       // la última, al final del fichero
            std::vector<uint8_t> out(ids.size() * width);
            for (int round = 0; round < 2; ++round) {
                std::fill(out.begin(), out.end(), uint8_t(0));
                require(source.copy(ids.data(), ids.size(), out.data()), "FileRows: no lee");
                for (size_t k = 0; k < ids.size(); ++k)
                    require(std::memcmp(&out[k * width], &raw[start + size_t(ids[k]) * width], width) == 0,
                            "FileRows: la fila " + std::to_string(ids[k]) + " no es la del fichero");
            }
            require(source.asked() == 10000 && source.read() < 5000, "FileRows: ni las repetidas ni la caché ahorran lecturas");
            const int32_t outside = int32_t(count);
            require(!source.copy(&outside, 1, out.data()), "FileRows: un id fuera de la tabla no se detuvo");
        }
        std::remove(path.c_str());
        std::cout << "  FileRows: las filas del fichero, con repetidas y caché" << std::endl;
    }
}

void ple_gate(std::mt19937& rng) {
    std::vector<double> kn, qn, v;
    Device<half> dk(ROWS * N * D), dq(ROWS * N * D), dv(ROWS * D), dout(ROWS * N * D);
    dk.put(halves(rng, ROWS * N * D, 1.0f, &kn));
    dq.put(halves(rng, ROWS * N * D, 1.0f, &qn));
    dv.put(halves(rng, ROWS * D, 1.0f, &v));
    launch_ple_gate(dk.p, dq.p, dv.p, dout.p, ROWS, N, D, nullptr);
    std::vector<double> want(ROWS * N * D);
    for (size_t r = 0; r < ROWS; ++r) {
        for (int k = 0; k < N; ++k) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += kn[(r * N + k) * D + d] * qn[(r * N + k) * D + d];
            double g = dot / std::sqrt(double(D));
            g = g == 0.0 ? 0.0 : std::copysign(std::sqrt(std::max(std::abs(g), 1e-6)), g);
            for (int d = 0; d < D; ++d) want[(r * N + k) * D + d] = sigmoid(g) * v[r * D + d];
        }
    }
    close(dout.get(), want, "ple_gate");
}

// La convolución dilatada de la PLE: núcleo 4, dilatación 3, 9 muestras de memoria por canal.
void dilated_conv(std::mt19937& rng) {
    const int L = 11, C = 40, K = 4, Dil = 3, M = Dil * (K - 1);
    std::vector<double> x, w;
    Device<half> dx(size_t(L) * C), dw(size_t(C) * K), dout(size_t(L) * C);
    dx.put(halves(rng, size_t(L) * C, 1.0f, &x));
    dw.put(halves(rng, size_t(C) * K, 0.5f, &w));
    std::vector<double> want(size_t(L) * C);
    for (int t = 0; t < L; ++t)
        for (int c = 0; c < C; ++c) {
            double sum = 0.0;
            for (int j = 0; j < K; ++j) {
                const int tau = t - Dil * (K - 1 - j);
                if (tau >= 0) sum += w[size_t(c) * K + j] * x[size_t(tau) * C + c];
            }
            want[size_t(t) * C + c] = silu(sum);
        }
    for (const std::vector<int>& parts : {std::vector<int>{L}, std::vector<int>{1, 1, 5, 4}, std::vector<int>{7, 1, 3}}) {
        Device<float> state(size_t(C) * M);
        int at = 0;
        for (int part : parts) {
            launch_causal_conv_silu(dx.p + size_t(at) * C, dw.p, state.p, dout.p + size_t(at) * C, part, C, K, nullptr, Dil);
            at += part;
        }
        close(dout.get(), want, "causal_conv_silu con dilatación 3, en " + std::to_string(parts.size()) + " partes");
    }
}

} // namespace

int main() {
    std::mt19937 rng(11);
    std::cout << "Hyper-connections y PLE del Qwen4" << std::endl;
    hyper_connections(rng);
    ngrams();
    ple_gate(rng);
    dilated_conv(rng);
    std::cout << "PASS" << std::endl;
    return 0;
}
