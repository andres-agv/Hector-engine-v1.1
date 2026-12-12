// El muestreador con top_k y top_p (SamplerTest): logits al azar, sin modelo.
//
// - top_k por encima del tope (kMaxTopK) se recorta: lo elegido sale siempre de los
//   64 más probables. Antes ese valor llevaba a un kernel de un solo hilo y el que
//   elige el token escribía fuera de su tabla de 64.
// - top_k = 0 es kDefaultTopK, no «sin límite».
// - top_k = 1, o un top_p muy pequeño, eligen el más probable, como temperatura 0.
// - Con top_k = 8 salen varios distintos y ninguno fuera de los ocho primeros.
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

        cudaFree(gpu);
        std::puts("SamplerTest OK");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SamplerTest FAILED: %s\n", e.what());
        return 1;
    }
}
