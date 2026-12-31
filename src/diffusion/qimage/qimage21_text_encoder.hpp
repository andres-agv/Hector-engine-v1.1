// Codificador de texto de Qwen-Image-2.1 (hex-image): el texto de un Qwen3-VL 8B, del que se toma
// la salida de la última capa *antes* de la norma final, como el pipeline de diffusers.
//
// El prompt va en la plantilla en crudo del HNF (`image_prompt_t2i`: un system fijo, el turno del
// usuario y el comienzo del asistente), sin relleno. De la salida se quitan los tokens del system
// (`image_prompt_system`): lo que queda es el contexto del DiT. Mientras no haya imágenes, el RoPE
// 3D de Qwen3-VL es el 1D normal (las tres posiciones son la misma), así que es un Qwen3 denso
// por el camino general del motor. Con fotos de referencia (editar), sus puestos llevan la salida
// de la torre de visión, posiciones 3D y el deepstack.
//
// Qwen-Image-2512 usa la misma clase con el texto de Qwen2.5-VL 7B (qwen2, sesgo en q/k/v) y otra
// diferencia: su contexto es la salida *después* de la norma final (text.final_norm). Solo texto.
//
// El bloque de texto del HNF tiene que estar cargado (load_block(BLOCK_TEXT_MODEL)).
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"
#include "host_weight_streamer.hpp"
#include "hnf_loader.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

// Una imagen dentro del prompt: sus `rows` × `columns` puestos empiezan en `start` (los
// `<|image_pad|>` ya repetidos) y llevan la salida de la torre de visión (FP16 en la GPU,
// [rows · columns, hidden]) más las del deepstack, que se suman tras las primeras capas.
struct QImage21PromptImage {
    uint32_t start = 0, rows = 0, columns = 0;
    const half* embeds = nullptr;
    std::vector<const half*> deepstack;
};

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
    // Con imágenes (`images`, en orden), sus puestos toman la salida de la torre y posiciones 3D
    // como Qwen3-VL (get_rope_index): la imagen fija el tiempo en la posición a la que ha llegado
    // el texto y suma fila y columna en los otros dos ejes; el texto sigue desde ahí más el mayor
    // de filas y columnas. El deepstack se suma a esos puestos tras las capas 0, 1, 2….
    uint32_t encode(Engine& engine, const ModelConfig& config, const std::vector<int32_t>& ids, uint32_t drop,
                    const std::vector<uint32_t>& capture = {}, std::vector<std::vector<float>>* captured = nullptr,
                    const std::vector<QImage21PromptImage>& images = {});

    static constexpr const char* kOutput = "_q21.prompt_embeds";
    const char* output() const { return kOutput; }
    uint32_t capacity() const { return capacity_; }
    uint32_t hidden() const { return hidden_; }

    // Con los pesos de las capas en RAM: cada capa sube a la VRAM cuando le toca (fase l =
    // "text.layer<l>.", tras prepare()). nullptr: todo en la VRAM.
    void set_streamer(HostWeightStreamer* streamer) { streamer_ = streamer; }
    std::vector<std::string> layer_prefixes() const;

private:
    GraphBuilder graph_;
    ArchDescriptor arch_;
    uint32_t capacity_ = 0;
    uint32_t hidden_ = 0;
    bool final_norm_ = false;   // 2512: la salida pasa por text.final_norm
    HostWeightStreamer* streamer_ = nullptr;
};

}  // namespace helios
