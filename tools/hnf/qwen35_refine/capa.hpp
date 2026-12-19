// Una capa de texto de la familia Qwen3.5 (o del Qwen4 MoE) en la GPU 0, y la calibración
// que pasa por ella.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "../refine/ficheros.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"
#include "htf_tokenizer.hpp"

namespace helios::qwen35_refine {

namespace fs = std::filesystem;
using refine::Calibration;      // aquí cada documento de `ids` es un trozo de MAX_DOC tokens

constexpr uint32_t MAX_DOC = 512;
inline constexpr const char* STATE_PREFIX = "_ref";

// Detecta la arquitectura sin subir el modelo entero.
ArchDescriptor probe_architecture(const std::string& path, std::string& layer_types);

// Cada .txt de `dir`, en documentos de MAX_DOC tokens, hasta `token_limit` tokens. Por turnos
// entre ficheros, para que el tope no deje fuera a los últimos.
Calibration read_calibration(const HTFTokenizer& tokenizer, const fs::path& dir, size_t token_limit);

// El embedding de todos los tokens de calibración: la entrada de la capa 0, [tokens, H].
std::vector<half> embed_calibration(const std::string& path, const ArchDescriptor& arch, const Calibration& calibration);

// La GPU 0 con un stream propio, para un Engine.
EngineConfig engine_config();

// Una capa de texto en la GPU, o solo el embedding si `input`.
struct LayerDevice {
    Engine engine;
    HnfLoader loader;
    GraphBuilder builder;
    std::vector<TensorInfo*> state;      // lo que se pone a cero al empezar cada documento

    uint32_t max_doc;                    // el documento más largo que puede pasar

    LayerDevice(const std::string& path, uint32_t layer, bool input, const ArchDescriptor& arch,
                uint32_t max_doc = MAX_DOC);
    // Los scratch de rango 3 siguen la longitud del documento que se está pasando.
    void set_rows(uint32_t rows);
};

// Lo que se guarda de una pasada: la entrada de la MLP y, en un MoE, a qué expertos manda el
// enrutador cada token ([tokens, top-k]). Con `attention`, además la entrada de la atención (la
// norma de entrada de la capa: lo que multiplican q/k/v o qkv/z) y lo que entra a su proyección
// de salida (o_proj o lin.out), de `attn_width` columnas. Sin hyper-connections.
struct Captured {
    bool attention = false;
    std::vector<half> mlp_input;
    std::vector<int32_t> routes;
    std::vector<half> attn_input, attn_output;
    uint32_t attn_width = 0;
};

// Pasa los documentos por la capa: `hidden` es lo que le entra y `out` lo que sale. Con
// hyper-connections son las corrientes `hc`; la capa 0 las crea a partir del embedding.
void run_layer(LayerDevice& device, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer,
               const Calibration& calibration, const std::vector<half>& hidden, std::vector<half>& out,
               Captured* capture);

// Lo mismo, pero token a token con la caché, como en la generación (sin captura): el camino de
// decode, que no acumula los errores del prefill en documentos largos.
void run_layer_stepwise(LayerDevice& device, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer,
                        const Calibration& calibration, const std::vector<half>& hidden, std::vector<half>& out);

}  // namespace helios::qwen35_refine
