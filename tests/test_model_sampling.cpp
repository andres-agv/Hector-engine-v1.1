// El muestreo por defecto de un modelo: qué manda entre el HNF, lo fijado al arrancar y el motor.
// Sin modelo.
#include "model_sampling.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(const helios::SamplingValues& v, float temperature, int top_k, float top_p, float repetition,
             const std::string& what) {
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-6f; };
    if (!near(v.temperature, temperature) || v.top_k != top_k || !near(v.top_p, top_p) ||
        !near(v.repetition_penalty, repetition))
        throw std::runtime_error(what);
}
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

}  // namespace

int main() {
    using namespace helios;
    try {
        const SamplingValues engine;   // 0,7 · 50 · 0,9 · 1
        ModelConfig config;
        {
            const auto s = model_sampling(config, engine, {});
            require(!s.from_model, "un HNF sin muestreo no lo trae");
            require(s.of(true), 0.7f, 50, 0.9f, 1.0f, "sin nada en el HNF, lo del motor");
            require(s.of(false), 0.7f, 50, 0.9f, 1.0f, "sin nada en el HNF, lo del motor también sin razonar");
        }
        config.set("sampling_temperature", 1.0);
        config.set("sampling_top_p", 0.95);
        {
            const auto s = model_sampling(config, engine, {});
            require(s.from_model, "el HNF lo trae");
            require(s.of(true), 1.0f, 50, 0.95f, 1.0f, "lo del HNF, y lo que no da, del motor");
            require(s.of(false), 1.0f, 50, 0.95f, 1.0f, "sin valores propios, sin razonar es lo general");
        }
        config.set("sampling_no_thinking_temperature", 0.7);
        config.set("sampling_no_thinking_top_k", int64_t(20));
        {
            const auto s = model_sampling(config, engine, {});
            require(s.of(true), 1.0f, 50, 0.95f, 1.0f, "lo de sin razonar no toca lo general");
            require(s.of(false), 0.7f, 20, 0.95f, 1.0f, "sin razonar, lo suyo sobre lo general");
        }
        {
            FixedSampling fixed;
            fixed.temperature = 0.0f;   // `--temp 0` es un valor, no «sin fijar»
            fixed.top_k = 5;
            const auto s = model_sampling(config, engine, fixed);
            require(s.of(true), 0.0f, 5, 0.95f, 1.0f, "lo fijado al arrancar manda sobre el HNF");
            require(s.of(false), 0.0f, 5, 0.95f, 1.0f, "y también sin razonar");
        }
        require(unsupported_sampling(config).empty(), "no pide nada que falte");
        config.set("sampling_min_p", 0.0);
        config.set("sampling_no_thinking_presence_penalty", 1.5);
        require(unsupported_sampling(config) == "sampling_no_thinking_presence_penalty", "dice lo que no sabe hacer");
    } catch (const std::exception& e) {
        std::cerr << "FALLO: " << e.what() << '\n';
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
