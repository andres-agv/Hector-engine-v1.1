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
//
// Con INK_IMAGEN=<foto> (y los volcados de inkling2_vision_ref.py): los vectores de la torre de visión
// frente a `imagen_vectores` y, con ellos en los puestos del marcador, la fidelidad con el texto forzado
// (como INK_TODOS).
#include "engine.hpp"
#include "expert_cache.hpp"
#include "hnf_loader.hpp"
#include "inkling2_model.hpp"
#include "inkling2_vision.hpp"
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

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file,
                                     int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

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

// Las filas [first, first + rows) de los logits del motor, en FP32.
std::vector<float> logit_rows(Engine& engine, size_t first, size_t rows, size_t vocab) {
    engine.sync();
    std::vector<__half> h(rows * vocab);
    const auto* base = static_cast<const __half*>(engine.tensors().get(Inkling2Model::kLogits)->ptr);
    cudaMemcpy(h.data(), base + first * vocab, h.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = __half2float(h[i]);
    return out;
}

// Cuánto se parecen dos filas de logits: error relativo, el más probable, los cinco primeros y la
// divergencia KL(ref ‖ motor) de sus softmax.
struct Agreement {
    double rel = 0, kl = 0;
    bool top1 = false;
    int top5 = 0;
};

Agreement agree(const float* got, const float* want, size_t vocab) {
    Agreement a;
    a.rel = rel(std::vector<float>(got, got + vocab), std::vector<float>(want, want + vocab));
    const auto top = [&](const float* v) {
        std::vector<size_t> idx(vocab);
        for (size_t i = 0; i < vocab; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](size_t x, size_t y) { return v[x] > v[y]; });
        idx.resize(5);
        return idx;
    };
    const std::vector<size_t> tg = top(got), tw = top(want);
    a.top1 = tg[0] == tw[0];
    for (size_t g : tg) a.top5 += std::find(tw.begin(), tw.end(), g) != tw.end();
    const auto log_softmax = [&](const float* v) {
        const double m = *std::max_element(v, v + vocab);
        double sum = 0;
        for (size_t i = 0; i < vocab; ++i) sum += std::exp(double(v[i]) - m);
        std::vector<double> out(vocab);
        for (size_t i = 0; i < vocab; ++i) out[i] = double(v[i]) - m - std::log(sum);
        return out;
    };
    const std::vector<double> lg = log_softmax(got), lw = log_softmax(want);
    for (size_t i = 0; i < vocab; ++i) a.kl += std::exp(lw[i]) * (lw[i] - lg[i]);
    return a;
}

// INK_TODOS=1: fidelidad con el texto forzado. Una pasada del motor por `seq` (el prompt y los
// generados menos el último) contra `logits_todos` de inkling2_ref_grande.py --todos, puesto a puesto.
// Si hay generados, el decode del motor contra su propia pasada forzada: separa el decode del resto.
int forced(Engine& engine, Inkling2Model& model, ExpertCache* cache, const std::string& ref, const std::vector<int32_t>& seq,
           uint32_t prompt, size_t steps, const std::vector<Inkling2Model::ImageRows>& images = {}) {
    const size_t vocab = model.shape().vocab, T = seq.size();
    put_tokens(engine, seq);
    model.run(engine, model.step(engine, "_ink.tokens", uint32_t(T), 0, nullptr, images));
    const std::vector<float> all = logit_rows(engine, 0, T, vocab);
    // INK_GUARDAR=fichero.npy: los logits de todos los puestos, para tools/quant_bench/compare_forced.py.
    if (const char* path = std::getenv("INK_GUARDAR")) {
        std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(T) + ", " +
                             std::to_string(vocab) + "), }";
        while ((10 + header.size() + 1) % 64) header += ' ';
        header += '\n';
        std::ofstream f(path, std::ios::binary);
        f.write("\x93NUMPY\x01\x00", 8);
        const uint16_t length = uint16_t(header.size());
        f.write(reinterpret_cast<const char*>(&length), 2);
        f.write(header.data(), std::streamsize(header.size()));
        f.write(reinterpret_cast<const char*>(all.data()), std::streamsize(all.size() * sizeof(float)));
        if (!f) throw std::runtime_error(std::string("no pude escribir ") + path);
    }
    bool found = false;
    const std::vector<float> want = npy(ref + "logits_todos.npy", &found);
    if (found) {
        if (want.size() != all.size()) throw std::runtime_error("logits_todos no tiene " + std::to_string(T) + " puestos");
        // Los primeros puestos casi no tienen contexto: el resumen va de los 16 en adelante.
        const size_t from = std::min<size_t>(16, T - 1);
        double rel_sum = 0, kl_sum = 0, kl_max = 0;
        size_t top1 = 0, top5 = 0, worst = 0;
        for (size_t t = from; t < T; ++t) {
            const Agreement a = agree(all.data() + t * vocab, want.data() + t * vocab, vocab);
            rel_sum += a.rel; kl_sum += a.kl; top1 += a.top1; top5 += size_t(a.top5);
            if (a.kl > kl_max) { kl_max = a.kl; worst = t; }
        }
        const double n = double(T - from);
        std::printf("texto forzado, puestos %zu-%zu: error relativo medio %.4f, KL media %.4f (máxima %.3f en el %zu), "
                    "el más probable igual en %.1f %%, de los cinco primeros %.2f en común\n", from, T - 1, rel_sum / n,
                    kl_sum / n, kl_max, worst, 100.0 * double(top1) / n, double(top5) / n);
        if (steps)
            for (size_t j = 0; j < steps; ++j) {
                const size_t t = prompt - 1 + j;
                const Agreement a = agree(all.data() + t * vocab, want.data() + t * vocab, vocab);
                std::printf("  puesto %zu (paso %zu): error %.4f, KL %.4f, top-1 %s, top-5 %d/5\n", t, j, a.rel, a.kl,
                            a.top1 ? "igual" : "DISTINTO", a.top5);
            }
    }
    if (steps == 0) return 0;
    // El decode: prompt en prefill y los generados de uno en uno, contra la pasada forzada del motor
    // y contra el paso con caché de la referencia.
    model.reset(engine);
    put_tokens(engine, std::vector<int32_t>(seq.begin(), seq.begin() + prompt));
    model.run(engine, model.step(engine, "_ink.tokens", prompt, 0));
    for (size_t j = 0; j < steps; ++j) {
        if (j > 0) {
            put_tokens(engine, {seq[prompt - 1 + j]});
            model.run(engine, model.step(engine, "_ink.tokens", 1, uint32_t(prompt - 1 + j)));
            if (cache) cache->after_token();
        }
        const std::vector<float> got = logit_rows(engine, j == 0 ? prompt - 1 : 0, 1, vocab);
        const size_t t = prompt - 1 + j;
        const Agreement self = agree(got.data(), all.data() + t * vocab, vocab);
        const std::vector<float> step_ref = npy(ref + "logits_paso" + std::to_string(j) + ".npy");
        const Agreement vs_ref = agree(got.data(), step_ref.data(), vocab);
        std::printf("decode paso %zu: frente a la pasada forzada del motor %.5f (KL %.5f); frente al paso de la "
                    "referencia %.4f (KL %.4f)", j, self.rel, self.kl, vs_ref.rel, vs_ref.kl);
        if (found) {
            const Agreement ref_self = agree(step_ref.data(), want.data() + t * vocab, vocab);
            std::printf("; la referencia, paso con caché frente a su pasada forzada %.4f (KL %.4f)", ref_self.rel, ref_self.kl);
        }
        std::printf("\n");
    }
    return 0;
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
        // INK_DECODE=N: N tokens más a temperatura 0 tras los de la referencia, para medir la
        // velocidad con la caché de expertos ya caliente.
        const uint32_t extra = std::getenv("INK_DECODE") ? uint32_t(std::atoi(std::getenv("INK_DECODE"))) : 0;
        // INK_TODOS=1: los logits de todos los puestos del texto forzado (ver forced()).
        const bool all_rows = std::getenv("INK_TODOS") != nullptr || std::getenv("INK_IMAGEN") != nullptr;
        std::vector<int32_t> seq = ids;
        if (all_rows && generated.size() > 1) seq.insert(seq.end(), generated.begin(), generated.end() - 1);
        const uint32_t max_rows = uint32_t(seq.size());
        model.prepare(engine, loader.config(), max_rows, std::max<uint32_t>(max_rows, L + uint32_t(generated.size()) + extra) + 1,
                      all_rows ? max_rows : 1);
        const auto& s = model.shape();
        std::unique_ptr<ExpertCache> cache;
        if (slots) {
            model.use_expert_cache(slots);
            cache = std::make_unique<ExpertCache>(engine, model.expert_arch(), slots, &loader, s.passes);   // un registro por pasada
            // Subidas en segundo plano salvo con INK_SUBIDAS=sync, para comparar.
            const char* uploads = std::getenv("INK_SUBIDAS");
            const bool async = !(uploads && std::string(uploads) == "sync") && cache->set_async_uploads(true);
            std::printf("caché de expertos: %u huecos, subidas %s\n", slots, async ? "en segundo plano" : "síncronas");
        }
        std::printf("%u capas (%u efectivas), %u tokens\n", s.layers, s.effective_layers(), L);
        if (const char* path = std::getenv("INK_IMAGEN")) {
            // La torre con la foto, frente a la referencia, y sus vectores en los puestos del marcador.
            Inkling2VisionConfig vc;
            if (!vc.read(loader.config())) throw std::runtime_error("el HNF no trae la torre de visión de Inkling 2");
            std::ifstream in(path, std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            int w = 0, h = 0, channels = 0;
            unsigned char* rgb = stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()),
                                                       &w, &h, &channels, 3);
            if (!rgb) throw std::runtime_error(std::string("no leo ") + path);
            const uint32_t max_tokens = vc.max_patches / (vc.merge * vc.merge);
            engine.tensors().allocate_and_register("_ink.image", {max_tokens, vc.out_hidden}, dtype::FP16());
            TensorInfo* image = engine.tensors().get("_ink.image");
            Inkling2VisionRunner runner(loader, vc);
            runner.keep_output = true;
            Inkling2ImageGrid grid;
            std::string error;
            const auto start = std::chrono::steady_clock::now();
            const bool ok = runner.run(Gemma4RgbView{rgb, uint32_t(w), uint32_t(h), 0}, static_cast<half*>(image->ptr), grid,
                                       nullptr, &error);
            stbi_image_free(rgb);
            if (!ok) throw std::runtime_error("torre de visión: " + error);
            const std::vector<float> want = npy(ref + "imagen_vectores.npy"), want_grid = npy(ref + "imagen_rejilla.npy");
            std::printf("imagen %dx%d: %ux%u tokens (referencia %.0fx%.0f) en %.2f s; vectores %.5f\n", w, h, grid.rows,
                        grid.columns, want_grid[0], want_grid[1],
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        rel(runner.last_output(), want));
            image->shape[0] = grid.tokens();
            const auto first = std::find(ids.begin(), ids.end(), vc.image_token);
            if (first == ids.end() || size_t(std::count(ids.begin(), ids.end(), vc.image_token)) != grid.tokens()) {
                throw std::runtime_error("los marcadores de imagen de input_ids no cuadran con la rejilla");
            }
            return forced(engine, model, cache.get(), ref, ids, L, 0,
                          {{uint32_t(first - ids.begin()), grid.tokens(), "_ink.image"}});
        }
        if (all_rows) return forced(engine, model, cache.get(), ref, seq, L, generated.size());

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
        if (extra) {
            const uint64_t misses_before = cache ? cache->misses() : 0;
            uint32_t position = L + uint32_t(generated.size()) - 1;
            int32_t token = int32_t(argmax(logits));
            std::vector<int32_t> tokens;
            const auto start = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < extra; ++i) {
                put_tokens(engine, {token});
                model.run(engine, model.step(engine, "_ink.tokens", 1, position++));
                if (cache) cache->after_token();
                logits = fetch(engine, Inkling2Model::kLogits, s.vocab);
                token = int32_t(argmax(logits));
                tokens.push_back(token);
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::printf("decode largo: %.1f tok/s (%u tokens", double(extra) / seconds, extra);
            if (cache) std::printf(", %.1f fallos de la caché por token", double(cache->misses() - misses_before) / extra);
            std::printf(")\ntokens:");
            for (int32_t t : tokens) std::printf(" %d", t);
            size_t free_bytes = 0, total_bytes = 0;
            cudaMemGetInfo(&free_bytes, &total_bytes);
            std::printf("\nVRAM libre: %zu MiB de %zu\n", free_bytes >> 20, total_bytes >> 20);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
