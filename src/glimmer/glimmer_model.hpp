// El modelo de texto de Muse Glimmer 1.5 (modeling_muse_glimmer.py de transformers) sobre los pesos del HNF.
//
// Denso y sin nada raro en el flujo, pero con su propia forma: cada subcapa lleva una norma a la entrada y otra a la
// salida, la atención pasa por una compuerta, y q y k llevan una RMSNorm por cabeza sin pesos. De cada cuatro capas,
// tres miran una ventana de 2048 tokens con RoPE y una lo mira todo sin posiciones.
//
// Las matrices van en los 4 bits con que se entrenó y sus entradas en INT8, también como en el entrenamiento
// (matmul_fq4.cu): la entrada se cuantiza una vez para las matrices que la comparten. El residuo va en FP32.
//
// No guarda nada de una conversación ni de una GPU: los búferes están en el motor con el que se prepara, así que el
// mismo objeto da los pasos de las dos tarjetas con el modelo repartido.
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "kv_cache.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace helios {

struct GlimmerShape {
    uint32_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, inner = 0, vocab = 0, window = 0;
    std::string layer_types;   // 's' ventana con RoPE, 'g' todo el contexto sin posiciones
    float eps = 0, post_eps = 0, norm_offset = 0, q_scale = 1, rope_theta = 0, logit_scale = 1, logit_cap = 0;

    bool global(uint32_t layer) const { return layer_types[layer] == 'g'; }
    // La K/V de cada capa. Las de ventana guardan un anillo en FP16: la ventana, la tanda más larga y un margen para
    // rebobinar sin releer la conversación (cuando el cliente quita el razonamiento de los turnos ya contestados, el
    // siguiente empieza unos miles de tokens antes). Las que lo miran todo van en `global_format`.
    static constexpr uint32_t kRewind = 4096;
    std::vector<KvLayer> kv_layers(uint32_t max_context, uint32_t max_rows, KvFormat global_format = requested_kv_format()) const {
        std::vector<KvLayer> out = KVCache::uniform(layers, kv_heads, head_dim, max_context, kv_format_for(kv_heads, head_dim, global_format));
        for (uint32_t l = 0; l < layers; ++l) {
            if (global(l)) continue;
            out[l].window = window;
            out[l].slots = KvLayer::ring_slots(window, max_context, max_rows + kRewind);
            out[l].format = KvFormat::Fp16;
        }
        return out;
    }
    // Lanza si al HNF le falta algo.
    static GlimmerShape read(const ModelConfig& config);
};

class GlimmerModel {
public:
    explicit GlimmerModel(const GlimmerShape& shape) : shape_(shape) {}

    // Las capas cuya salida se guarda en cada paso, para el borrador (glimmer_draft.hpp). Antes de `prepare`.
    void capture(std::vector<uint32_t> layers) { captured_ = std::move(layers); }
    // Los búferes de un paso de hasta `max_rows` tokens. La cabeza da los logits de los últimos `logit_rows`.
    void prepare(Engine& engine, uint32_t max_rows, uint32_t logit_rows = 1);

    // Lo que hace falta de la caché de la conversación: `<prefijo>.layerN.k` y `.v`, [1, puestos, cabezas, dim].
    struct Cache {
        std::string prefix;
        uint32_t max_context = 0;
    };
    // Las tres partes de un paso de `rows` tokens desde `position`, para el motor donde vayan. Con una fila, las
    // posiciones se leen de la GPU y los comandos valen para todos los tokens siguientes.
    CommandBuffer input(Engine& engine, const std::string& tokens, uint32_t rows) const;
    // `input` en dos: los embebidos en kEmbedded, y su norma al residuo. Entre medias se ponen los vectores de una imagen.
    CommandBuffer embed(Engine& engine, const std::string& tokens, uint32_t rows) const;
    CommandBuffer normalize(Engine& engine, uint32_t rows) const;
    CommandBuffer layers(Engine& engine, uint32_t first, uint32_t end, uint32_t rows, uint32_t position, const Cache& cache) const;
    CommandBuffer head(Engine& engine, uint32_t rows) const;

    const GlimmerShape& shape() const { return shape_; }
    static constexpr const char* kHidden = "_glim.h";        // el residuo [filas, H] FP32
    static constexpr const char* kEmbedded = "_glim.n";      // [filas, H] FP16; dentro del paso, memoria de trabajo
    static constexpr const char* kLogits = "_glim.logits";   // [min(filas, logit_rows), vocabulario] FP16

    static constexpr const char* kCaptured = "_glim.captured";   // [filas, capas capturadas · H] FP16

private:
    // El paso del borrador va por la atención de pocas filas (glimmer_attention.cu), que reparte las claves.
    bool few_rows(uint32_t rows) const;
    void set_rows(Engine& engine, uint32_t rows) const;
    void layer(CommandBuffer& cb, Engine& engine, uint32_t layer, uint32_t rows, uint32_t position, const Cache& cache) const;

    GlimmerShape shape_;
    uint32_t max_rows_ = 0, logit_rows_ = 1;
    std::vector<uint32_t> captured_;
};

}  // namespace helios
