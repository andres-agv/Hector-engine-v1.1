// Inkling 2 con la caché de expertos (Inkling2CacheTest): un prompt y unos tokens a temperatura 0,
// con las subidas síncronas, en segundo plano (ExpertCache::set_async_uploads) y antes de cada capa
// (set_upload_before), y sin caché si el modelo cabe entero. La caché solo cambia de dónde se leen los mismos bytes, así que los logits de
// cada paso tienen que salir idénticos bit a bit. Además, los fallos por token tienen que ser los
// mismos en los dos modos: si el mapa de una capa no se pusiera al día antes de calcularla, el
// experto recién subido volvería a fallar. Subiendo antes de cada capa fallan menos o los mismos: lo
// que falta en la primera pasada del bucle ya está en VRAM en las siguientes.
//
// Las capas del bucle se recorren varias veces por token y cada pasada apunta en su propio
// registro de la caché (`record`, `record1`…); con uno compartido, los fallos de las primeras
// pasadas no se subían nunca.
//
//     test_inkling2_cache <inkling2.hnf>     (vale el sintético de tools/inkling2/inkling2_sintetico.py)
#include "engine.hpp"
#include "expert_cache.hpp"
#include "hnf_loader.hpp"
#include "inkling2_model.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

constexpr uint32_t kSteps = 24;
const char* const kPrompt = "The quick brown fox jumps over the lazy dog while the old clock on the wall keeps ticking.";

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

enum class Mode { NoCache, Sync, Async, Before };

struct Run {
    std::vector<std::vector<uint16_t>> logits;   // los bits FP16 de cada paso
    std::vector<int32_t> tokens;
    uint64_t misses = 0;
};

Run generate(const std::string& path, Mode mode) {
    Engine engine(EngineConfig{});
    kernels::register_all_kernels(engine);
    HnfLoader loader;
    require(loader.open(path), loader.last_error());
    const uint32_t experts = uint32_t(loader.config().get<int64_t>("moe_experts", 0));
    const uint32_t top_k = uint32_t(loader.config().get<int64_t>("moe_top_k", 0));
    require(experts > top_k, "hace falta un Inkling con más expertos que top-k");
    // La mitad de los huecos (y al menos top-k): fallan bastantes por token.
    const uint32_t slots = std::max(top_k, experts / 2);
    if (mode != Mode::NoCache) loader.set_expert_cache_slots(slots);
    require(loader.load_block(BLOCK_TEXT_MODEL, engine), loader.last_error());

    const std::vector<int32_t> prompt = loader.tokenizer("text")->encode(kPrompt);
    const uint32_t L = uint32_t(prompt.size());
    Inkling2Model model;
    model.prepare(engine, loader.config(), L, L + kSteps + 1);
    std::unique_ptr<ExpertCache> cache;
    if (mode != Mode::NoCache) {
        model.use_expert_cache(slots);
        cache = std::make_unique<ExpertCache>(engine, model.expert_arch(), slots, &loader, model.shape().passes);
        if (mode == Mode::Async) require(cache->set_async_uploads(true), "la copia completa tenía que admitir subidas en segundo plano");
        if (mode == Mode::Before) require(cache->set_upload_before(true), "la copia completa tenía que admitir subidas antes de calcular");
    }
    const auto put = [&](const std::vector<int32_t>& ids) {
        require(cudaMemcpy(engine.tensors().get("_ink.tokens@")->ptr, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice) ==
                    cudaSuccess, "subir los tokens");
    };
    const uint32_t vocab = model.shape().vocab;
    Run run;
    const auto read_logits = [&]() {
        engine.sync();
        std::vector<uint16_t> bits(vocab);
        require(cudaMemcpy(bits.data(), engine.tensors().get(Inkling2Model::kLogits)->ptr, vocab * 2, cudaMemcpyDeviceToHost) ==
                    cudaSuccess, "bajar los logits");
        run.logits.push_back(bits);
        int32_t best = 0;
        for (uint32_t i = 1; i < vocab; ++i)
            if (__half2float(__ushort_as_half(bits[i])) > __half2float(__ushort_as_half(bits[size_t(best)]))) best = int32_t(i);
        run.tokens.push_back(best);
    };
    put(prompt);
    model.run(engine, model.step(engine, "_ink.tokens", L, 0));
    read_logits();
    for (uint32_t i = 0; i < kSteps; ++i) {
        put({run.tokens.back()});
        model.run(engine, model.step(engine, "_ink.tokens", 1, L + i));
        if (cache) cache->after_token();
        read_logits();
    }
    if (cache) run.misses = cache->misses();
    return run;
}

void same(const Run& a, const Run& b, const char* what) {
    require(a.tokens == b.tokens, std::string(what) + ": otros tokens");
    for (size_t i = 0; i < a.logits.size(); ++i) {
        require(a.logits[i] == b.logits[i], std::string(what) + ": logits distintos en el paso " + std::to_string(i));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "uso: %s <inkling2.hnf>\n", argv[0]);
        return 2;
    }
    // La prueba carga el modelo entero en la tarjeta. El sintético cabe en cualquiera; el real
    // (17 GB) no entra en una de 8, y entonces no hay nada que comparar aquí.
    {
        size_t free_bytes = 0, total_bytes = 0;
        const auto size = std::filesystem::file_size(argv[1]);
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && size > free_bytes) {
            std::printf("SALTADA: el modelo (%.1f GB) no cabe entero en la VRAM libre (%.1f GB)\n", size / 1e9,
                        free_bytes / 1e9);
            return 0;
        }
    }
    try {
        const Run sync = generate(argv[1], Mode::Sync);
        require(sync.misses > 0, "la caché no falló ni una vez: la prueba no mira nada");
        std::printf("síncronas: %llu fallos en %u tokens\n", static_cast<unsigned long long>(sync.misses), kSteps);
        const Run async = generate(argv[1], Mode::Async);
        same(sync, async, "en segundo plano");
        require(async.misses == sync.misses, "en segundo plano fallan " + std::to_string(async.misses) + " en vez de " +
                                                 std::to_string(sync.misses) + ": algún mapa no se puso al día a tiempo");
        std::printf("en segundo plano: los mismos logits y los mismos fallos\n");
        const Run before = generate(argv[1], Mode::Before);
        same(sync, before, "antes de cada capa");
        require(before.misses > 0 && before.misses <= sync.misses, "antes de cada capa fallan " +
                std::to_string(before.misses) + " y síncronas " + std::to_string(sync.misses));
        std::printf("antes de cada capa: los mismos logits, %llu fallos\n", static_cast<unsigned long long>(before.misses));
        // Sin caché, solo si el modelo cabe holgado en la tarjeta.
        size_t free_bytes = 0, total_bytes = 0;
        require(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess, "mirar la VRAM");
        if (std::filesystem::file_size(argv[1]) * 2 < free_bytes) {
            same(generate(argv[1], Mode::NoCache), sync, "sin caché");
            std::printf("sin caché: los mismos logits\n");
        } else {
            std::printf("sin caché: no cabe en la tarjeta, no se compara\n");
        }
        std::printf("Inkling2CacheTest: bien\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Inkling2CacheTest: %s\n", e.what());
        return 1;
    }
}
