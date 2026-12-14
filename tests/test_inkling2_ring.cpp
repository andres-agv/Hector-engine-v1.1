// El anillo de las capas locales de Inkling 2 (Inkling2RingTest): un prompt en tandas cortas y unos
// tokens a temperatura 0, con el K/V de las capas locales en anillo (ventana + filas del paso) y con
// todas las posiciones. El anillo solo cambia dónde se guarda cada clave, y la atención las recorre
// en el mismo orden, así que los logits de cada paso tienen que salir idénticos bit a bit.
//
// Con tandas de kRows filas y la ventana del sintético (16), el anillo tiene 16 + kRows puestos y da
// muchas vueltas: el prompt pasa de 100 tokens. Las tandas cambian de tamaño para que alguna escritura
// cruce el final del anillo a mitad de tanda.
//
//     test_inkling2_ring <inkling2.hnf>     (vale el sintético de tools/inkling2/inkling2_sintetico.py)
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "inkling2_model.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

constexpr uint32_t kRows = 8, kContext = 512, kSteps = 16;
const char* const kPrompt =
    "The quick brown fox jumps over the lazy dog while the old clock on the wall keeps ticking. "
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, no ha mucho tiempo que vivía un hidalgo. "
    "int main() { for (int i = 0; i < 10; ++i) printf(\"%d\\n\", i * i); return 0; } "
    "Rain fell on the harbour all night, and by morning the fishing boats had not left their moorings.";

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

std::vector<std::vector<uint16_t>> generate(const std::string& path, bool ring, uint32_t* slots) {
    Engine engine(EngineConfig{});
    kernels::register_all_kernels(engine);
    HnfLoader loader;
    require(loader.open(path), loader.last_error());
    require(loader.load_block(BLOCK_TEXT_MODEL, engine), loader.last_error());
    // El texto tres veces, unos 200 tokens: con la ventana del sintético (16) da muchas vueltas
    // al anillo. Con una ventana mayor se repite hasta pasar de cuatro vueltas.
    const std::string text = std::string(kPrompt) + " " + kPrompt + " " + kPrompt;
    std::vector<int32_t> prompt = loader.tokenizer("text")->encode(text);
    const uint32_t window = uint32_t(loader.config().get<int64_t>("sliding_window", 0));
    require(window > 0, "el HNF no trae sliding_window");
    const std::vector<int32_t> once = prompt;
    while (prompt.size() <= 4 * size_t(window + kRows)) prompt.insert(prompt.end(), once.begin(), once.end());
    const uint32_t context = std::max<uint32_t>(kContext, uint32_t(prompt.size()) + kSteps + 8);
    Inkling2Model model;
    model.use_ring(ring);
    model.prepare(engine, loader.config(), kRows, context);
    *slots = model.ring(context);
    require(prompt.size() > 4 * (model.shape().window + kRows), "el prompt es demasiado corto para dar vueltas al anillo");
    const auto put = [&](const int32_t* ids, uint32_t n) {
        require(cudaMemcpy(engine.tensors().get("_ink.tokens@")->ptr, ids, n * 4, cudaMemcpyHostToDevice) == cudaSuccess,
                "subir los tokens");
    };
    const uint32_t vocab = model.shape().vocab;
    std::vector<std::vector<uint16_t>> out;
    int32_t next = 0;
    const auto read_logits = [&]() {
        engine.sync();
        std::vector<uint16_t> bits(vocab);
        require(cudaMemcpy(bits.data(), engine.tensors().get(Inkling2Model::kLogits)->ptr, vocab * 2,
                           cudaMemcpyDeviceToHost) == cudaSuccess, "bajar los logits");
        next = 0;
        for (uint32_t i = 1; i < vocab; ++i) {
            const auto value = [&](uint32_t k) { return __half2float(__ushort_as_half(bits[k])); };
            if (value(i) > value(uint32_t(next))) next = int32_t(i);
        }
        out.push_back(std::move(bits));
    };
    // Tandas de 8, 5, 7, 3, 8, 5…
    const uint32_t sizes[] = {8, 5, 7, 3};
    uint32_t pos = 0;
    for (uint32_t k = 0; pos < prompt.size(); ++k) {
        const uint32_t n = std::min<uint32_t>(sizes[k % 4], uint32_t(prompt.size()) - pos);
        put(prompt.data() + pos, n);
        model.run(engine, model.step(engine, "_ink.tokens", n, pos));
        read_logits();
        pos += n;
    }
    for (uint32_t i = 0; i < kSteps; ++i) {
        put(&next, 1);
        model.run(engine, model.step(engine, "_ink.tokens", 1, pos++));
        read_logits();
    }
    return out;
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
        uint32_t ring = 0, plain = 0;
        const auto with = generate(argv[1], true, &ring);
        const auto without = generate(argv[1], false, &plain);
        require(ring > 0 && plain == 0, "el anillo tenía que estar puesto en una pasada y quitado en la otra");
        require(with.size() == without.size(), "otro número de pasos");
        for (size_t i = 0; i < with.size(); ++i) {
            require(with[i] == without[i], "logits distintos en el paso " + std::to_string(i));
        }
        std::printf("Inkling2RingTest: anillo de %u puestos, %zu pasos con los mismos logits bit a bit\n", ring,
                    with.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Inkling2RingTest: %s\n", e.what());
        return 1;
    }
}
