// GlimmerRingTest: las capas de ventana de Muse Glimmer con un anillo miran las mismas claves que con todas las
// posiciones guardadas, en tandas y de uno en uno, también cuando el anillo ha dado varias vueltas.
//
// Hasta que el anillo gira, los logits son iguales bit a bit. Después, el prefill suma las claves por su puesto en el
// anillo y el orden cambia el redondeo. Para distinguirlo de una clave de más o de menos se mide también, con la caché
// entera, lo que cambia una ventana con un token menos: el anillo tiene que quedar muy por debajo.
//
// Uso: test_glimmer_ring <glimmer.hnf>   (el sintético de tools/glimmer/glimmer_sintetico.py)
#include "engine.hpp"
#include "glimmer_model.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace helios;

namespace {

float value(uint16_t h) {
    const int exponent = (h >> 10) & 31;
    if (exponent == 31) return NAN;
    const float mantissa = float(h & 1023) / 1024.0f;
    const float v = exponent ? std::ldexp(1.0f + mantissa, exponent - 15) : std::ldexp(mantissa, -14);
    return h >> 15 ? -v : v;
}

// Diferencia relativa de los logits de cada paso.
std::vector<double> compare(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t vocab) {
    std::vector<double> out;
    for (size_t at = 0; at < a.size(); at += vocab) {
        double difference = 0, total = 0;
        for (size_t i = at; i < at + vocab; ++i) {
            const double x = value(a[i]), y = value(b[i]);
            difference += (x - y) * (x - y);
            total += x * x;
        }
        const double relative = std::sqrt(difference / total);
        out.push_back(std::isfinite(relative) ? relative : HUGE_VAL);   // un NaN no puede pasar por bueno
    }
    return out;
}

double mean(const std::vector<double>& v, size_t first) {
    double sum = 0;
    for (size_t i = first; i < v.size(); ++i) sum += v[i];
    return sum / double(v.size() - first);
}

constexpr uint32_t CHUNK = 256, TOTAL = 2000, STEPS = 40;

// Los logits del último token de cada paso, con un motor nuevo cada vez.
std::vector<uint16_t> run(const char* path, const GlimmerShape& shape, bool ring, cudaStream_t stream) {
    HnfLoader loader;
    if (!loader.open(path)) throw std::runtime_error("no pude abrir el HNF");
    EngineConfig config;
    config.stream = stream;
    Engine engine(config);
    kernels::register_all_kernels(engine);
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());
    GlimmerModel model(shape);
    model.prepare(engine, CHUNK);
    engine.tensors().allocate_and_register("input_tokens", {1, CHUNK}, dtype::INT32());
    for (uint32_t l = 0; l < shape.layers; ++l)
        for (const char* what : {".k", ".v"})
            engine.tensors().allocate_and_register("cache.layer" + std::to_string(l) + what,
                                                   {1, ring && !shape.global(l) ? shape.window + CHUNK : TOTAL, shape.kv_heads, shape.head_dim},
                                                   dtype::FP16());
    const GlimmerModel::Cache cache{"cache", TOTAL};
    std::mt19937 rng(3);
    std::vector<int32_t> ids(TOTAL);
    for (int32_t& id : ids) id = int32_t(rng() % 100000);
    std::vector<uint16_t> all;
    for (uint32_t pos = 0; pos < TOTAL;) {
        const uint32_t rows = pos < TOTAL - STEPS ? std::min(CHUNK, TOTAL - STEPS - pos) : 1;
        TensorInfo& input = engine.tensors().at("input_tokens");
        input.shape = {1, rows};
        cudaMemcpy(input.ptr, ids.data() + pos, rows * sizeof(int32_t), cudaMemcpyHostToDevice);
        engine.update_device_cache_pos(int32_t(pos), int32_t(rows));
        CommandBuffer cb = model.input(engine, "input_tokens", rows);
        cb.append(model.layers(engine, 0, shape.layers, rows, pos, cache));
        cb.append(model.head(engine, rows));
        engine.execute(cb);
        engine.sync();
        const size_t at = all.size();
        all.resize(at + shape.vocab);
        cudaMemcpy(all.data() + at, engine.tensors().at(GlimmerModel::kLogits).ptr, shape.vocab * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        pos += rows;
    }
    return all;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no pude abrir el HNF");
        const GlimmerShape shape = GlimmerShape::read(loader.config());
        if (shape.window + CHUNK >= TOTAL / 2) throw std::runtime_error("la ventana es demasiado larga para esta prueba: usa el sintético");
        GlimmerShape narrow = shape;
        narrow.window -= 1;
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        const std::vector<uint16_t> full = run(argv[1], shape, false, stream), ring = run(argv[1], shape, true, stream),
                                    off = run(argv[1], narrow, false, stream);
        const std::vector<double> error = compare(full, ring, shape.vocab), wrong = compare(full, off, shape.vocab);
        const size_t whole = (shape.window + CHUNK) / CHUNK;   // tandas antes de que el anillo gire
        const bool same = std::all_of(error.begin(), error.begin() + long(whole), [](double e) { return e == 0; });
        const double with_ring = *std::max_element(error.begin() + long(whole), error.end()), with_narrow = mean(wrong, whole);
        std::printf("antes de girar, %s; después, el anillo se aparta %.4f en el peor paso y una ventana con un token menos, %.4f de media\n",
                    same ? "iguales bit a bit" : "DISTINTOS", with_ring, with_narrow);
        return same && std::isfinite(with_narrow) && with_ring < with_narrow / 3 && cudaGetLastError() == cudaSuccess ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
