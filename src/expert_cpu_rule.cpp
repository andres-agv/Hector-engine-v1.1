#include "expert_cpu_rule.hpp"

#include "cpu_pool.hpp"
#include "moe_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

namespace helios {

namespace {

constexpr double kMiB = 1024.0 * 1024.0, kGiB = 1024.0 * kMiB;
// Usos de experto que no encuentran el suyo en VRAM, según la parte de los expertos que cabe.
constexpr double kMissAtZero = 0.55, kMissDecay = 5.5;
// Lo que cuesta por capa que el decode espere a la CPU, en ms.
constexpr double kLayerMs = 0.11;
// Lo que cuesta cada fallo al subirlo además de sus megas (esperar al enlace, bajar el que sale), en ms.
constexpr double kMissMs = 0.06;
// La CPU tiene que ganar por este margen: con ella el prompt corto tarda más y el texto a
// temperatura 0 puede variar.
constexpr double kMargin = 1.15;

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

ExpertCpuEstimate estimate_expert_cpu(const ExpertCpuCase& c) {
    ExpertCpuEstimate e;
    if (!c.experts || !c.layers || c.slots >= c.experts || c.link_gib_s <= 0.0 || c.cpu_gib_s <= 0.0) return e;
    const double held = double(c.slots) / c.experts;
    const double miss = std::min(1.0 - held, kMissAtZero * std::exp(-kMissDecay * held));
    // Bytes de los top_k expertos de todas las capas: los que lee un token.
    const double token_bytes = double(c.expert_bytes) / c.experts * c.top_k;
    e.mib_per_token = token_bytes * miss / kMiB;
    e.upload_ms = e.mib_per_token * kMiB / (c.link_gib_s * kGiB) * 1000.0 + kMissMs * miss * c.layers * c.top_k;
    e.cpu_ms = kLayerMs * c.layers + e.mib_per_token * kMiB / (c.cpu_gib_s * kGiB) * 1000.0;
    e.pays = e.cpu_ms * kMargin < e.upload_ms;
    return e;
}

double measure_link_gib_s() {
    constexpr size_t bytes = size_t(64) << 20;
    void* host = nullptr;
    void* device = nullptr;
    double best = 0.0;
    if (cudaMallocHost(&host, bytes) == cudaSuccess && cudaMalloc(&device, bytes) == cudaSuccess) {
        std::fill_n(static_cast<unsigned char*>(host), bytes, static_cast<unsigned char>(1));
        for (int i = 0; i < 4; ++i) {   // la primera calienta
            const auto start = std::chrono::steady_clock::now();
            if (cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) break;
            if (i) best = std::max(best, double(bytes) / kGiB / seconds_since(start));
        }
    }
    if (device) cudaFree(device);
    if (host) cudaFreeHost(host);
    (void)cudaGetLastError();
    return best;
}

double measure_expert_cpu_gib_s(int threads) {
    if (!moe_cpu::supported()) return 0.0;
    // Expertos como los de un MoE de ancho 2048 en hq44, más de los que caben en la caché de la CPU:
    // en decode cada uno llega frío de la RAM.
    moe_cpu::Shape shape;
    shape.H = 2048, shape.I = 512, shape.P = 512;
    shape.gate_up = shape.down = moe_cpu::Format::HQ44;
    constexpr int count = 24, together = 2;
    const size_t gate_up = size_t(2 * shape.I) * moe_cpu::row_bytes(shape.gate_up, shape.H);
    const size_t down = size_t(shape.H) * moe_cpu::row_bytes(shape.down, shape.P);
    std::vector<uint8_t> weights((gate_up + down) * count, uint8_t(0x11));
    std::vector<uint16_t> input(size_t(shape.H), uint16_t(0x3800));   // 0,5 en FP16
    std::vector<float> sums(size_t(shape.H));
    CpuPool pool(threads);
    moe_cpu::Runner runner(pool);
    double best = 0.0;
    for (int round = 0; round < 4; ++round) {   // la primera calienta los hilos
        const auto start = std::chrono::steady_clock::now();
        for (int first = 0; first < count; first += together) {
            moe_cpu::Expert experts[together];
            for (int i = 0; i < together; ++i) {
                experts[i].gate_up = weights.data() + size_t(first + i) * (gate_up + down);
                experts[i].down = experts[i].gate_up + gate_up;
                experts[i].weight = 0.5f;
            }
            std::fill(sums.begin(), sums.end(), 0.0f);
            runner.run(shape, input.data(), experts, together, sums.data());
        }
        if (round) best = std::max(best, double(weights.size()) / kGiB / seconds_since(start));
    }
    return best;
}

std::string describe(const ExpertCpuCase& c, const ExpertCpuEstimate& e) {
    char text[256];
    std::snprintf(text, sizeof text,
                  "unos %.0f MiB de expertos por token fuera de VRAM; subirlos, %.1f ms (enlace a %.1f GiB/s); "
                  "en la CPU, %.1f ms (%.1f GiB/s)",
                  e.mib_per_token, e.upload_ms, c.link_gib_s, e.cpu_ms, c.cpu_gib_s);
    return text;
}

}  // namespace helios
