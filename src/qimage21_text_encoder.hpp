// Codificador de texto de Qwen-Image-2.1 (hex-image): el texto de un Qwen3-VL 8B, del que se toma
// la salida de la última capa *antes* de la norma final, como el pipeline de diffusers.
//
// El prompt va en la plantilla en crudo del HNF (`image_prompt_t2i`: un system fijo, el turno del
// usuario y el comienzo del asistente), sin relleno. De la salida se quitan los tokens del system
// (`image_prompt_system`): lo que queda es el contexto del DiT. Mientras no haya imágenes, el RoPE
// 3D de Qwen3-VL es el 1D normal (las tres posiciones son la misma), así que es un Qwen3 denso
// por el camino general del motor.
//
// El bloque de texto del HNF tiene que estar cargado (load_block(BLOCK_TEXT_MODEL)).
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class QImage21TextEncoder {
public:
    // Reserva la caché, la entrada y la salida para prompts de hasta `capacity` tokens (con la
    // plantilla). Lanza si el HNF no es de Qwen-Image-2.1.
    void prepare(Engine& engine, const ModelConfig& config, uint32_t capacity);
    void release(Engine& engine);

    // Codifica `ids` (con la plantilla) y deja en `output()` las filas desde `drop` (los tokens del
    // system fuera): [ids.size() − drop, hidden] FP16 en la GPU. Devuelve cuántas filas quedan.
    // `captured`, si se da, recibe la salida (todas las filas, FP32) de las capas de `capture`, para
    // comparar con una referencia.
    uint32_t encode(Engine& engine, const ModelConfig& config, const std::vector<int32_t>& ids, uint32_t drop,
                    const std::vector<uint32_t>& capture = {}, std::vector<std::vector<float>>* captured = nullptr);

    static constexpr const char* kOutput = "_q21.prompt_embeds";
    const char* output() const { return kOutput; }
    uint32_t capacity() const { return capacity_; }
    uint32_t hidden() const { return hidden_; }

private:
    GraphBuilder graph_;
    ArchDescriptor arch_;
    uint32_t capacity_ = 0;
    uint32_t hidden_ = 0;
};

}  // namespace helios
