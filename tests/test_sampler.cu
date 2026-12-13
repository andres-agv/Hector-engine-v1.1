// El muestreador con top_k y top_p (SamplerTest): logits al azar, sin modelo.
//
// - top_k por encima del tope (kMaxTopK) se recorta: lo elegido sale siempre de los
//   64 más probables. Antes ese valor llevaba a un kernel de un solo hilo y el que
//   elige el token escribía fuera de su tabla de 64.
// - top_k = 0 es kDefaultTopK, no «sin límite».
// - top_k = 1, o un top_p muy pequeño, eligen el más probable, como temperatura 0.
// - Con top_k = 8 salen varios distintos y ninguno fuera de los ocho primeros.
// - Un token vetado (las marcas que solo escribe el prompt) no sale nunca, aunque sea
//   el más probable, con temperatura 0 o sin ella; y la lista sale bien del HNF
//   (`prompt_only_tokens`), sin vetar texto normal ni las marcas que el modelo escribe.
#include "prompt_only_tokens.hpp"
#include "sampler.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

}  // namespace

int main() {
    try {
        require(helios::effective_top_k(0) == helios::kDefaultTopK, "top_k 0 is not the default");
        require(helios::effective_top_k(-3) == helios::kDefaultTopK, "negative top_k is not the default");
        require(helios::effective_top_k(20) == 20, "top_k 20 changed");
        require(helios::effective_top_k(65) == helios::kMaxTopK, "top_k 65 not clamped");
        require(helios::effective_top_k(100000) == helios::kMaxTopK, "huge top_k not clamped");

        // Un vocabulario como el de MiniCPM5, con logits cercanos para que el
        // muestreo reparta entre muchos.
        const int vocab = 130560;
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
        std::vector<float> values(vocab);
        for (float& v : values) v = uniform(rng);
        std::vector<half> logits(vocab);
        for (int i = 0; i < vocab; i++) logits[i] = __float2half(values[i]);
        // El orden real es el de los FP16, que es lo que ve el kernel.
        std::vector<float> seen(vocab);
        for (int i = 0; i < vocab; i++) seen[i] = __half2float(logits[i]);
        std::vector<int> order(vocab);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return seen[a] > seen[b]; });
        // Con empates en el borde, vale cualquiera con ese valor o más.
        auto within = [&](int token, int k) { return seen[token] >= seen[order[k - 1]]; };

        half* gpu = nullptr;
        require(cudaMalloc(&gpu, vocab * sizeof(half)) == cudaSuccess, "cudaMalloc failed");
        require(cudaMemcpy(gpu, logits.data(), vocab * sizeof(half), cudaMemcpyHostToDevice) == cudaSuccess,
                "upload failed");

        helios::Sampler sampler;
        sampler.set_seed(11);
        helios::SamplingConfig config;
        config.temperature = 1.0f;
        config.top_p = 1.0f;

        auto draw = [&](int count, int limit, const char* what) {
            std::set<int32_t> different;
            for (int i = 0; i < count; i++) {
                const int32_t token = sampler.sample(gpu, vocab, config);
                require(token >= 0 && token < vocab, std::string(what) + ": token out of the vocabulary");
                require(within(token, limit), std::string(what) + ": token outside the top " + std::to_string(limit));
                different.insert(token);
            }
            return different.size();
        };

        for (int k : {65, 128, 1000}) {
            config.top_k = k;
            const size_t different = draw(300, helios::kMaxTopK, "top_k over the cap");
            require(different > 16, "top_k over the cap: sampling did not spread");
        }
        config.top_k = 0;
        draw(300, helios::kDefaultTopK, "top_k 0");
        config.top_k = 8;
        require(draw(300, 8, "top_k 8") > 3, "top_k 8: sampling did not spread");

        config.top_k = 1;
        for (int i = 0; i < 20; i++)
            require(seen[sampler.sample(gpu, vocab, config)] == seen[order[0]], "top_k 1 is not the most likely");
        config.top_k = 64;
        config.top_p = 1e-6f;
        for (int i = 0; i < 20; i++)
            require(seen[sampler.sample(gpu, vocab, config)] == seen[order[0]], "tiny top_p is not the most likely");
        config.top_p = 0.9f;
        config.temperature = 0.0f;
        require(seen[sampler.sample(gpu, vocab, config)] == seen[order[0]], "temperature 0 is not the most likely");

        // Veto: los tres más probables no pueden salir, con penalizaciones o sin ellas.
        sampler.set_banned_tokens({order[0], order[1], order[2], vocab + 5});
        for (float temperature : {0.0f, 1.0f}) {
            config.temperature = temperature;
            config.top_k = 1;
            config.top_p = 1.0f;
            for (float rep : {1.0f, 1.3f}) {
                config.repetition_penalty = rep;
                sampler.add_context(order[10]);
                const int32_t token = sampler.sample(gpu, vocab, config);
                require(seen[token] == seen[order[3]], "a banned token was chosen");
            }
            config.repetition_penalty = 1.0f;
            config.top_k = 64;
            for (int i = 0; i < 200; i++) {
                const int32_t token = sampler.sample(gpu, vocab, config);
                require(token != order[0] && token != order[1] && token != order[2],
                        "a banned token was sampled");
            }
        }
        sampler.set_banned_tokens({});
        config.temperature = 0.0f;
        config.top_k = 1;
        sampler.clear_context();
        require(seen[sampler.sample(gpu, vocab, config)] == seen[order[0]], "clearing the ban did not work");

        // La lista: ids de los bloques, marcadores que son tokens añadidos, nada de texto
        // normal y nunca lo que el modelo escribe.
        helios::ModelConfig text, vision;
        text.params["vision_start_token_id"] = int64_t{900};
        text.params["image_token_id"] = int64_t{902};
        text.params["eos_token_id"] = int64_t{1};          // no es de adjuntos: no cuenta
        vision.params["boi_token_id"] = int64_t{255999};
        vision.params["eoi_token_id"] = int64_t{258882};
        vision.params["image_token_id"] = int64_t{902};    // repetido: sale una vez
        const auto encode = [](const std::string& t) -> std::vector<int32_t> {
            if (t == "<|image|>") return {902};
            if (t == "<|audio|>") return {903};
            if (t == "[img]") return {10, 11, 12};          // texto normal
            return {};
        };
        const auto added = [](int32_t id) { return id >= 900; };
        const std::vector<int32_t> got = helios::prompt_only_tokens(
            {&text, &vision, nullptr}, {"<|image|>", "<|audio|>", "[img]", ""}, encode, added, {258882});
        const std::vector<int32_t> want = {900, 902, 903, 255999};
        require(got == want, "prompt_only_tokens gave the wrong list");

        cudaFree(gpu);
        std::puts("SamplerTest OK");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SamplerTest FAILED: %s\n", e.what());
        return 1;
    }
}
