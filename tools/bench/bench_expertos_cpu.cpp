// Banco: cuánto tarda la CPU en calcular los expertos de un MoE que no caben en la VRAM
// (src/experts/moe_cpu.hpp). Lee expertos reales de un HNF y simula el decode: en cada capa, unos cuantos al
// azar con la misma entrada. No usa la GPU. La exactitud la mira tests/test_moe_cpu.cu.
//
//   bench_expertos_cpu <modelo.hnf> [GB de expertos a cargar] [tokens]
#include "cpu_pool.hpp"
#include "hnf_loader.hpp"
#include "moe_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace helios;

namespace {
struct Layer { std::vector<uint8_t> gate_up, down; };
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("uso: bench_expertos_cpu <modelo.hnf> [GB] [tokens]\n"); return 2; }
    const double gb = argc > 2 ? std::atof(argv[2]) : 3.0;
    const int tokens = argc > 3 ? std::atoi(argv[3]) : 40;
    if (!moe_cpu::supported()) { std::printf("esta CPU no tiene AVX2, FMA y F16C\n"); return 1; }
    HnfLoader loader;
    if (!loader.open(argv[1])) { std::printf("no pude abrir el HNF\n"); return 1; }
    std::map<std::string, const TensorEntry*> by_name;
    int moe_layers = 0;
    const std::string tail = ".moe.experts.gate_up.weight";
    for (const auto& t : loader.tensors()) {
        by_name[t.name] = &t;
        if (t.name.find(tail) != std::string::npos) ++moe_layers;
    }
    std::vector<Layer> layers;
    moe_cpu::Shape shape;
    size_t E = 0, total = 0;
    for (const auto& [name, t] : by_name) {
        if (name.find(tail) == std::string::npos) continue;
        const TensorEntry* d = by_name.at(name.substr(0, name.size() - 14) + "down.weight");
        shape.gate_up = moe_cpu::format_named(t->dtype);
        shape.down = moe_cpu::format_named(d->dtype);
        if (shape.gate_up == moe_cpu::Format::None || shape.down == moe_cpu::Format::None) {
            std::printf("formato no contemplado: %s y %s\n", t->dtype.c_str(), d->dtype.c_str());
            return 1;
        }
        E = t->shape[0];
        shape.H = int(loader.config().hidden_size());
        shape.I = int(t->size / E / (size_t(shape.H / 256) * moe_cpu::block_bytes(shape.gate_up)) / 2);
        shape.P = int(d->size / E / size_t(shape.H) / moe_cpu::block_bytes(shape.down)) * 256;
        Layer layer;
        layer.gate_up.resize(size_t(t->size));
        layer.down.resize(size_t(d->size));
        if (!loader.read_tensor_data(*t, layer.gate_up.data(), layer.gate_up.size()) ||
            !loader.read_tensor_data(*d, layer.down.data(), layer.down.size())) {
            std::printf("no pude leer %s\n", name.c_str());
            return 1;
        }
        total += layer.gate_up.size() + layer.down.size();
        layers.push_back(std::move(layer));
        if (double(total) > gb * 1e9) break;
    }
    if (layers.empty()) { std::printf("el modelo no tiene expertos\n"); return 1; }
    const size_t gate_bytes = layers[0].gate_up.size() / E, down_bytes = layers[0].down.size() / E;
    std::printf("%d capas, %zu expertos de %.2f MB (H %d, I %d, P %d); cargados %.1f GB\n", moe_layers, E,
                double(gate_bytes + down_bytes) / 1e6, shape.H, shape.I, shape.P, double(total) / 1e9);
    std::mt19937 rng(7);
    std::vector<uint16_t> input(size_t(shape.H));
    for (auto& v : input) v = uint16_t(0x3000 + rng() % 0x0C00) | uint16_t((rng() & 1) << 15);   // de 0,125 a 1, con signo
    std::vector<float> sums(size_t(shape.H), 0.0f);
    for (int threads : {1, 2, 4, 6, 8}) {
        CpuPool pool(threads);
        moe_cpu::Runner runner(pool);
        std::printf("%d hilos", pool.threads());
        for (int missing : {1, 2, 3, 4, 8}) {
            std::vector<double> per_token;
            for (int token = 0; token < tokens; ++token) {
                double ms = 0;
                for (int step = 0; step < moe_layers; ++step) {
                    const Layer& l = layers[size_t(step) % layers.size()];
                    moe_cpu::Expert experts[8];
                    for (int m = 0; m < missing; ++m) {
                        const size_t e = rng() % E;
                        experts[m] = {l.gate_up.data() + e * gate_bytes, l.down.data() + e * down_bytes, 0.125f};
                    }
                    const auto t = std::chrono::steady_clock::now();
                    runner.run(shape, input.data(), experts, missing, sums.data());
                    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                }
                per_token.push_back(ms);
            }
            std::sort(per_token.begin(), per_token.end());
            const double middle = per_token[per_token.size() / 2];
            std::printf(" | %d/capa %5.1f ms (%4.1f GB/s)", missing, middle,
                        double(missing) * moe_layers * double(gate_bytes + down_bytes) / 1e6 / middle);
        }
        std::printf("\n");
    }
    return 0;
}
