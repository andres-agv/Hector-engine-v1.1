// Compara el Muse Glimmer 1.5 del motor con los volcados de tools/glimmer/glimmer_ref.py.
//
//     glimmer_dump <modelo.hnf> <carpeta de volcados>
//
// Una pasada por `input_ids` en tandas de GLIM_TANDA filas (1024): el error relativo de la salida de cada capa
// (`capa{N}`) y la fidelidad de los logits puesto a puesto (`logits`). Después, los últimos GLIM_PASOS tokens (16) de
// uno en uno, contra la referencia y contra la pasada en tandas del propio motor.
//
// GLIM_FORZAR=1 da a cada capa la entrada de la referencia: el error es entonces solo el de esa capa.
// GLIM_CORTE=N: las capas desde la N van en la segunda GPU (por defecto, la mitad si hay dos). GLIM_K2=<carpeta>
// compara también la referencia con otra (por ejemplo, la de --kv4): lo que separa a dos referencias entre sí.
// HELIOS_KV=kv8 guarda en 8 bits la K/V de las capas que lo miran todo, como en el motor.
#include "engine.hpp"
#include "gemma4_split.hpp"
#include "glimmer_model.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

int env(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : fallback;
}

// Un .npy en f4 o i8 (los ids), abierto para leerlo por filas.
class Npy {
public:
    explicit Npy(const std::string& path) : file_(path, std::ios::binary) {
        if (!file_) throw std::runtime_error("falta " + path);
        char magic[10];
        file_.read(magic, 10);
        const uint16_t length = uint16_t(uint8_t(magic[8]) | (uint16_t(uint8_t(magic[9])) << 8));
        std::string header(length, ' ');
        file_.read(&header[0], length);
        wide_ = header.find("'<i8'") != std::string::npos;
        if (!wide_ && header.find("'<f4'") == std::string::npos) throw std::runtime_error(path + ": se espera f4 o i8");
        start_ = 10 + length;
        file_.seekg(0, std::ios::end);
        count_ = (size_t(file_.tellg()) - start_) / (wide_ ? 8 : 4);
    }
    size_t count() const { return count_; }
    std::vector<int32_t> ids() {
        std::vector<int64_t> raw(count_);
        read(raw.data(), 0, count_ * 8);
        return std::vector<int32_t>(raw.begin(), raw.end());
    }
    std::vector<float> floats(size_t first, size_t count) {
        std::vector<float> out(count);
        read(out.data(), first * 4, count * 4);
        return out;
    }

private:
    void read(void* to, size_t offset, size_t bytes) {
        file_.clear();
        file_.seekg(std::streamoff(start_ + offset));
        file_.read(static_cast<char*>(to), std::streamsize(bytes));
        if (!file_) throw std::runtime_error("volcado más corto de lo esperado");
    }
    std::ifstream file_;
    bool wide_ = false;
    size_t start_ = 0, count_ = 0;
};

struct Error {
    double num = 0, den = 0;
    void add(const std::vector<float>& got, const std::vector<float>& want) {
        for (size_t i = 0; i < want.size(); ++i) {
            const double d = double(got[i]) - want[i];
            num += d * d;
            den += double(want[i]) * want[i];
        }
    }
    double value() const { return std::sqrt(num / std::max(den, 1e-30)); }
};

struct Fidelity {
    double kl = 0;
    size_t rows = 0, same = 0, close = 0;   // close: distinto, pero la referencia los separa menos de 0,1
    void add(const float* got, const float* want, size_t vocab) {
        const size_t g = size_t(std::max_element(got, got + vocab) - got), w = size_t(std::max_element(want, want + vocab) - want);
        double sg = 0, sw = 0;
        for (size_t i = 0; i < vocab; ++i) { sg += std::exp(double(got[i]) - got[g]); sw += std::exp(double(want[i]) - want[w]); }
        const double lg = std::log(sg), lw = std::log(sw);
        for (size_t i = 0; i < vocab; ++i) {
            const double a = double(want[i]) - want[w] - lw, b = double(got[i]) - got[g] - lg;
            kl += std::exp(a) * (a - b);
        }
        ++rows;
        same += g == w;
        close += g != w && want[w] - want[g] < 0.1f;
    }
    void print(const char* what) const {
        std::printf("%s: KL media %.5f, el más probable igual en %zu de %zu (%.1f %%; %zu de los otros, casi empate)\n", what,
                    kl / double(rows), same, rows, 100.0 * double(same) / double(rows), close);
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "uso: %s <modelo.hnf> <carpeta de volcados>\n", argv[0]);
        return 2;
    }
    try {
        const std::string ref = std::string(argv[2]) + "/";
        const std::vector<int32_t> ids = Npy(ref + "input_ids.npy").ids();
        const uint32_t total = uint32_t(ids.size()), chunk = uint32_t(env("GLIM_TANDA", 1024));
        const bool force = env("GLIM_FORZAR", 0) != 0;
        int devices = 0;
        cudaGetDeviceCount(&devices);

        HnfLoader loaders[2];
        if (!loaders[0].open(argv[1]) || !loaders[1].open(argv[1])) throw std::runtime_error("no pude abrir el HNF");
        const GlimmerShape shape = GlimmerShape::read(loaders[0].config());
        const uint32_t cut = std::min<uint32_t>(shape.layers, uint32_t(env("GLIM_CORTE", int(devices > 1 ? shape.layers / 2 : shape.layers))));
        const bool split = cut < shape.layers;
        GlimmerModel model(shape);
        KVCache caches[2];
        std::unique_ptr<Engine> engines[2];
        cudaStream_t streams[2] = {};
        const GlimmerModel::Cache cache{"_kv", total};
        for (int d = 0; d < (split ? 2 : 1); ++d) {
            EngineConfig config;
            config.device = d && devices > 1 ? 1 : 0;
            cudaSetDevice(config.device);
            cudaStreamCreate(&streams[d]);
            config.stream = streams[d];
            engines[d] = std::make_unique<Engine>(config);
            Engine& e = *engines[d];
            e.activate();
            kernels::register_all_kernels(e);
            const uint32_t first = d ? cut : 0, end = d ? shape.layers : cut;
            loaders[d].set_tensor_filter([=](const TensorEntry& t) { return gemma4_tensor_in_span(t, first, end, d == 0); });
            if (!loaders[d].load_block(BLOCK_TEXT_MODEL, e)) throw std::runtime_error(loaders[d].last_error());
            model.prepare(e, chunk, chunk);
            std::vector<KvLayer> layers = shape.kv_layers(total, chunk);
            for (uint32_t l = 0; l < shape.layers; ++l) layers[l].hosted = l >= first && l < end;
            if (!caches[d].allocate(std::move(layers), total)) throw std::runtime_error("no pude reservar la K/V");
            caches[d].register_tensors(e, "_kv");
        }
        Engine& primary = *engines[0];
        primary.activate();
        primary.tensors().allocate_and_register("input_tokens", {1, chunk}, dtype::INT32());

        const auto fetch = [&](Engine& e, const char* name, size_t first, size_t count) {
            e.activate();
            e.sync();
            const TensorInfo& t = e.tensors().at(name);
            std::vector<float> out(count);
            if (t.dtype == dtype::FP32()) {
                cudaMemcpy(out.data(), static_cast<float*>(t.ptr) + first, count * 4, cudaMemcpyDeviceToHost);
            } else {
                std::vector<__half> h(count);
                cudaMemcpy(h.data(), static_cast<__half*>(t.ptr) + first, count * 2, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < count; ++i) out[i] = __half2float(h[i]);
            }
            return out;
        };
        const auto put = [&](Engine& e, const std::vector<float>& h) {
            e.activate();
            cudaMemcpy(e.tensors().at(GlimmerModel::kHidden).ptr, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        };
        const auto feed = [&](uint32_t pos, uint32_t rows) {
            primary.activate();
            TensorInfo& t = primary.tensors().at("input_tokens");
            t.shape = {1, rows};
            cudaMemcpy(t.ptr, ids.data() + pos, rows * 4, cudaMemcpyHostToDevice);
            for (auto& e : engines) if (e) { e->activate(); e->update_device_cache_pos(int32_t(pos), int32_t(rows)); }
            primary.activate();
        };

        std::vector<std::unique_ptr<Npy>> want;
        for (uint32_t l = 0; l < shape.layers; ++l) want.push_back(std::make_unique<Npy>(ref + "capa" + std::to_string(l) + ".npy"));
        Npy want_embed(ref + "embebido.npy"), want_logits(ref + "logits.npy");
        std::unique_ptr<Npy> other;
        if (const char* k2 = std::getenv("GLIM_K2")) other = std::make_unique<Npy>(std::string(k2) + "/logits.npy");
        const size_t H = shape.hidden, V = shape.vocab;
        std::vector<Error> errors(shape.layers);
        Error embed_error;
        Fidelity fidelity, references;
        const uint32_t steps = std::min<uint32_t>(uint32_t(env("GLIM_PASOS", 16)), total - 1);
        std::vector<float> tail;   // los logits del motor de los puestos que luego se repiten de uno en uno
        for (uint32_t pos = 0; pos < total; pos += chunk) {
            const uint32_t rows = std::min(chunk, total - pos);
            feed(pos, rows);
            primary.execute(model.input(primary, "input_tokens", rows));
            std::vector<float> h = fetch(primary, GlimmerModel::kHidden, 0, rows * H);
            embed_error.add(h, want_embed.floats(pos * H, rows * H));
            if (force) h = want_embed.floats(pos * H, rows * H);
            for (uint32_t l = 0; l < shape.layers; ++l) {
                Engine& e = *engines[l >= cut];
                if (force || l == cut) put(e, h);
                e.activate();
                e.execute(model.layers(e, l, l + 1, rows, pos, cache));
                h = fetch(e, GlimmerModel::kHidden, 0, rows * H);
                const std::vector<float> expected = want[l]->floats(pos * H, rows * H);
                errors[l].add(h, expected);
                if (force) h = expected;
            }
            put(primary, h);
            primary.execute(model.head(primary, rows));
            for (uint32_t t = 0; t < rows; ++t) {
                const std::vector<float> got = fetch(primary, GlimmerModel::kLogits, t * V, V), expected = want_logits.floats((pos + t) * V, V);
                // Los primeros puestos casi no tienen contexto.
                if (pos + t >= 16) {
                    fidelity.add(got.data(), expected.data(), V);
                    if (other) references.add(other->floats((pos + t) * V, V).data(), expected.data(), V);
                }
                if (pos + t >= total - steps) tail.insert(tail.end(), got.begin(), got.end());
            }
        }
        std::printf("embebido %.2e\n", embed_error.value());
        for (uint32_t l = 0; l < shape.layers; ++l)
            std::printf("capa %2u %c %.4f%s", l, shape.layer_types[l], errors[l].value(), l % 4 == 3 ? "\n" : "   ");
        fidelity.print("\nmotor frente a la referencia");
        if (other) references.print("la otra referencia frente a esta");

        if (!force && steps) {
            Fidelity to_ref, to_self;
            for (uint32_t i = 0; i < steps; ++i) {
                const uint32_t pos = total - steps + i;
                feed(pos, 1);
                primary.execute(model.input(primary, "input_tokens", 1));
                primary.execute(model.layers(primary, 0, cut, 1, pos, cache));
                if (split) {
                    const std::vector<float> h = fetch(primary, GlimmerModel::kHidden, 0, H);
                    put(*engines[1], h);
                    engines[1]->execute(model.layers(*engines[1], cut, shape.layers, 1, pos, cache));
                    put(primary, fetch(*engines[1], GlimmerModel::kHidden, 0, H));
                }
                primary.activate();
                primary.execute(model.head(primary, 1));
                const std::vector<float> got = fetch(primary, GlimmerModel::kLogits, 0, V);
                to_ref.add(got.data(), want_logits.floats(size_t(pos) * V, V).data(), V);
                to_self.add(got.data(), tail.data() + size_t(i) * V, V);
            }
            to_ref.print("de uno en uno, frente a la referencia");
            to_self.print("de uno en uno, frente a las tandas del motor");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
