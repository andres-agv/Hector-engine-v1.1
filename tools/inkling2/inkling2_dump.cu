// Compara el Inkling 2 del motor con los volcados de la referencia (tools/inkling2/inkling2_ref.py).
//
//     inkling2_dump <modelo.hnf> <carpeta de volcados>
//
// Con INK_TOKENS=<fichero> compara además el tokenizer del HNF con el de transformers: una línea por
// caso, el texto en base64, un tabulador y sus ids (inkling2_tokens.py los escribe).
//
// Con INK_HUECOS=N los expertos van en RAM y N por capa en la VRAM (la caché de expertos), para el
// modelo real en una tarjeta de 12 GB.
// Prefill del prompt de la referencia (`input_ids`): el error relativo de la salida de cada capa
// efectiva (`capa{j}`) y de los logits del último token; luego decode token a token con los
// `generados` de la referencia, comparando sus logits (`logits_paso{i}`) y el argmax.
#include "engine.hpp"
#include "expert_cache.hpp"
#include "hnf_loader.hpp"
#include "inkling2_model.hpp"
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

// .npy de una dimensión o más, en f4, f8, i4 o i8 (los ids). Devuelve floats.
std::vector<float> npy(const std::string& path, bool* found = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (found) *found = bool(f);
    if (!f) {
        if (found) return {};
        throw std::runtime_error("falta " + path);
    }
    char magic[10];
    f.read(magic, 10);
    const uint16_t len = uint8_t(magic[8]) | (uint16_t(uint8_t(magic[9])) << 8);
    std::string header(len, ' ');
    f.read(&header[0], len);
    if (header.find("'fortran_order': True") != std::string::npos) throw std::runtime_error(path + ": en orden Fortran");
    const size_t at = header.find("'descr': '") + 10;
    const std::string descr = header.substr(at, header.find('\'', at) - at);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<float> out;
    if (descr == "<f4") {
        out.resize(bytes.size() / 4);
        std::memcpy(out.data(), bytes.data(), out.size() * 4);
    } else if (descr == "<i8") {
        for (size_t i = 0; i + 8 <= bytes.size(); i += 8) out.push_back(float(*reinterpret_cast<const int64_t*>(&bytes[i])));
    } else if (descr == "<i4") {
        for (size_t i = 0; i + 4 <= bytes.size(); i += 4) out.push_back(float(*reinterpret_cast<const int32_t*>(&bytes[i])));
    } else {
        throw std::runtime_error(path + ": tipo " + descr + " no admitido");
    }
    return out;
}

std::vector<float> fetch(Engine& engine, const std::string& name, size_t count) {
    engine.sync();
    TensorInfo* t = engine.tensors().get(name);
    if (!t) throw std::runtime_error("no hay " + name);
    std::vector<float> out(count);
    if (t->dtype == dtype::FP32()) {
        cudaMemcpy(out.data(), t->ptr, count * 4, cudaMemcpyDeviceToHost);
    } else {
        std::vector<__half> h(count);
        cudaMemcpy(h.data(), t->ptr, count * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < count; ++i) out[i] = __half2float(h[i]);
    }
    return out;
}

double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const double d = double(a[i]) - b[i];
        num += d * d;
        den += double(b[i]) * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

std::string base64(const std::string& in) {
    static const std::string table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    uint32_t bits = 0;
    int count = 0;
    for (char c : in) {
        const size_t v = table.find(c);
        if (v == std::string::npos) continue;
        bits = (bits << 6) | uint32_t(v);
        count += 6;
        if (count >= 8) {
            count -= 8;
            out.push_back(char((bits >> count) & 0xFF));
        }
    }
    return out;
}

size_t argmax(const std::vector<float>& v) { return size_t(std::max_element(v.begin(), v.end()) - v.begin()); }

void put_tokens(Engine& engine, const std::vector<int32_t>& ids) {
    TensorInfo* t = engine.tensors().get("_ink.tokens@");
    cudaMemcpy(t->ptr, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "uso: %s <modelo.hnf> <carpeta de volcados>\n", argv[0]);
        return 2;
    }
    try {
        const std::string ref = std::string(argv[2]) + "/";
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error(loader.last_error());
        const uint32_t slots = std::getenv("INK_HUECOS") ? uint32_t(std::atoi(std::getenv("INK_HUECOS"))) : 0;
        if (slots) loader.set_expert_cache_slots(slots);
        if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());

        if (const char* cases = std::getenv("INK_TOKENS")) {
            std::ifstream in(cases);
            std::string line;
            size_t total = 0, same = 0;
            const auto tokenizer = loader.tokenizer("text");
            while (std::getline(in, line)) {
                const size_t tab = line.find('\t');
                const std::string text = base64(line.substr(0, tab));
                std::vector<int32_t> want;
                std::istringstream ids_in(line.substr(tab + 1));
                for (int32_t id; ids_in >> id;) want.push_back(id);
                const std::vector<int32_t> got = tokenizer->encode(text);
                ++total;
                if (got == want) { ++same; continue; }
                std::printf("tokenizer distinto en %s\n  motor:", text.substr(0, 60).c_str());
                for (size_t i = 0; i < std::min<size_t>(got.size(), 16); ++i) std::printf(" %d", got[i]);
                std::printf("\n  ref:  ");
                for (size_t i = 0; i < std::min<size_t>(want.size(), 16); ++i) std::printf(" %d", want[i]);
                std::printf("\n");
            }
            std::printf("tokenizer: %zu de %zu casos iguales\n", same, total);
            return same == total ? 0 : 1;
        }
        const std::vector<float> ids_f = npy(ref + "input_ids.npy");
        std::vector<int32_t> ids(ids_f.begin(), ids_f.end());
        const std::vector<float> generated = npy(ref + "generados.npy");
        const uint32_t L = uint32_t(ids.size());
        Inkling2Model model;
        model.prepare(engine, loader.config(), L, L + uint32_t(generated.size()) + 1);
        const auto& s = model.shape();
        std::unique_ptr<ExpertCache> cache;
        if (slots) {
            model.use_expert_cache(slots);
            cache = std::make_unique<ExpertCache>(engine, model.expert_arch(), slots, &loader);
        }
        std::printf("%u capas (%u efectivas), %u tokens\n", s.layers, s.effective_layers(), L);

        put_tokens(engine, ids);
        std::vector<int32_t> effective;
        const auto prefill_start = std::chrono::steady_clock::now();
        const std::vector<CommandBuffer> commands = model.step(engine, "_ink.tokens", L, 0, &effective);
        // INK_PIEZAS=N: la capa efectiva N orden a orden, contra las piezas de la referencia (--piezas N).
        const int pieces = std::getenv("INK_PIEZAS") ? std::atoi(std::getenv("INK_PIEZAS")) : -1;
        const std::string kv = "_ink.kv" + std::to_string(pieces) + ".";
        for (size_t i = 0; i < commands.size(); ++i) {
            if (pieces >= 0 && effective[i] == pieces) {
                int gates = 0;
                for (const Command& c : commands[i].commands()) {
                    CommandBuffer one;
                    one.commands().push_back(c);
                    engine.execute(one);
                    std::string name = c.output;
                    if (name == kv + "k") name = "k";
                    else if (name == kv + "v") name = "v";
                    else if (name == "_ink.k") name = "kraw";
                    else if (name.rfind("_ink.", 0) == 0) name = name.substr(5);
                    // La primera compuerta de la capa escribe la de q en gtmp; la última, la del MLP.
                    if (name == "gtmp") name = gates++ == 0 ? "gq" : gates == 4 ? "gmlp" : "";
                    bool found = false;
                    const std::vector<float> want = npy(ref + "l" + std::to_string(pieces) + "_" + name + ".npy", &found);
                    if (!found) continue;
                    const std::vector<float> got = fetch(engine, c.output, want.size());
                    std::printf("  %-12s %.5f  (motor %.4f %.4f, ref %.4f %.4f)\n", name.c_str(), rel(got, want), got[0], got[1],
                                want[0], want[1]);
                    // Las filas (tokens) que se apartan mucho: un experto elegido distinto, por ejemplo.
                    const size_t width = want.size() / L;
                    std::string bad;
                    for (size_t r = 0; r < L && rel(got, want) > 0.02; ++r) {
                        const std::vector<float> g(got.begin() + r * width, got.begin() + (r + 1) * width);
                        const std::vector<float> w(want.begin() + r * width, want.begin() + (r + 1) * width);
                        if (rel(g, w) > 0.05) bad += " " + std::to_string(r) + ":" + std::to_string(rel(g, w)).substr(0, 5);
                    }
                    if (!bad.empty()) std::printf("      filas:%s\n", bad.c_str());
                }
            } else {
                engine.execute(commands[i]);
            }
            if (i == 0 && pieces >= 0) {
                const std::vector<float> want = npy(ref + "embebido.npy");
                std::printf("embebido: %.5f\n", rel(fetch(engine, Inkling2Model::kHidden, want.size()), want));
            }
            if (effective[i] < 0) continue;
            const uint32_t e = uint32_t(effective[i]);
            bool found = false;
            const std::vector<float> want = npy(ref + "capa" + std::to_string(e) + ".npy", &found);
            if (!found) continue;
            const std::vector<float> got = fetch(engine, Inkling2Model::kHidden, size_t(L) * s.hidden);
            // Y el primer token que se aparta más de un 5 %: tras un empate en el enrutador, lo que va
            // detrás se aparta por la atención y lo de delante no.
            size_t first_bad = L;
            double before = 0;
            for (size_t r = 0; r < L; ++r) {
                const std::vector<float> g(got.begin() + r * s.hidden, got.begin() + (r + 1) * s.hidden);
                const std::vector<float> w(want.begin() + r * s.hidden, want.begin() + (r + 1) * s.hidden);
                const double x = rel(g, w);
                if (x > 0.05 && first_bad == L) first_bad = r;
                if (first_bad == L) before = std::max(before, x);
            }
            std::printf("capa efectiva %2u (capa %2u, pasada %u): %.5f; peor fila antes de la %zu: %.5f\n", e, model.layer_of(e),
                        model.pass_of(e), rel(got, want), first_bad, before);
        }
        std::vector<float> logits = fetch(engine, Inkling2Model::kLogits, s.vocab);
        std::printf("prefill: %.2f s (con las comparaciones)\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count());
        const std::vector<float> want = npy(ref + "logits.npy");
        std::printf("logits: %.5f, argmax %zu (referencia %zu)\n", rel(logits, want), argmax(logits), argmax(want));

        // Decode con los tokens de la referencia.
        double decode_seconds = 0;
        for (size_t i = 0; i + 1 < generated.size(); ++i) {
            const auto start = std::chrono::steady_clock::now();
            put_tokens(engine, {int32_t(generated[i])});
            model.run(engine, model.step(engine, "_ink.tokens", 1, L + uint32_t(i)));
            if (cache) cache->after_token();
            logits = fetch(engine, Inkling2Model::kLogits, s.vocab);
            decode_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            const std::vector<float> step_want = npy(ref + "logits_paso" + std::to_string(i + 1) + ".npy");
            std::printf("paso %zu: logits %.5f, argmax %zu (referencia %zu, generado %d)\n", i + 1, rel(logits, step_want),
                        argmax(logits), argmax(step_want), int(generated[i + 1]));
        }
        if (generated.size() > 1) {
            std::printf("decode: %.1f tok/s (%zu pasos)\n", double(generated.size() - 1) / decode_seconds, generated.size() - 1);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
