// El codificador de texto de Wan 2.2: un UMT5-XXL (solo el codificador, 24 capas).
//
// Cada capa: RMSNorm, atención bidireccional sin dividir por √dim y con su propio sesgo relativo por
// distancia (32 cubos por cabeza), RMSNorm y MLP con GELU (tanh) por puerta; al final, otra RMSNorm.
// El residuo va en FP32: en las últimas capas llega a 4e5.
//
// Solo se calculan los tokens reales: en la referencia el relleno va enmascarado y después se pone a
// cero, así que no cambia nada. El bloque de texto del HNF tiene que estar cargado.
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "host_weight_streamer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace helios {

class Wan22TextEncoder {
public:
    // Búferes para `tokens` ids exactos (con el </s> final).
    void prepare(Engine& engine, const ModelConfig& config, uint32_t tokens);
    // Suelta los búferes de trabajo; la salida se queda hasta que se quite `output()`.
    void release(Engine& engine);

    // Deja [tokens, hidden] FP16 en `output()`. `after_layer` (opcional) se llama tras cada capa, con
    // el residuo FP32 en `_wt.h`, para comparar con una referencia.
    void encode(Engine& engine, const std::vector<int32_t>& ids, const std::function<void(uint32_t)>& after_layer = {});

    static constexpr const char* kOutput = "_wan.prompt_embeds";
    const char* output() const { return kOutput; }
    uint32_t hidden() const { return hidden_; }

    // Con los pesos de las capas en RAM: cada capa sube a la VRAM cuando le toca. nullptr: en la VRAM.
    void set_streamer(HostWeightStreamer* streamer) { streamer_ = streamer; }
    static std::vector<std::string> layer_prefixes(const ModelConfig& config);

    // El cubo de cada distancia (clave − consulta), como T5 con sesgo bidireccional.
    static uint32_t bucket(int distance, uint32_t buckets, uint32_t max_distance);

private:
    CommandBuffer layer(uint32_t index) const;

    uint32_t layers_ = 0, hidden_ = 0, heads_ = 0, head_dim_ = 0, mlp_ = 0, tokens_ = 0;
    float eps_ = 1e-6f;
    HostWeightStreamer* streamer_ = nullptr;
};

}  // namespace helios
