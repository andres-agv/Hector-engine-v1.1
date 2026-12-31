// El borrador de Muse Glimmer 1.5 (DFlash-2, componente `draft` del HNF): propone de una vez los tokens que vienen, y el
// modelo grande los comprueba juntos en un solo paso, que cuesta poco más que el de un token.
//
// Es un modelo pequeño (5 capas) que usa el embebido y la cabeza del grande. Su entrada es un bloque con el último token
// bueno y 15 máscaras, que se ven entre sí en los dos sentidos; su contexto, lo que sale de cinco capas del grande en los
// puestos anteriores, proyectado y guardado como K/V en un anillo de cada conversación. Después, un selector recorre los
// 16 mejores de cada puesto y elige uno contando con el anterior.
//
// Lo que propone nunca cambia el texto: un fallo aquí solo se nota en la velocidad. Por eso el anillo no guarda margen
// para rebobinar: al volver atrás, los puestos pisados se quedan con lo de después hasta que se escriben otra vez.
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "glimmer_model.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace helios {

struct DraftShape {
    uint32_t layers = 0, heads = 0, kv_heads = 0, head_dim = 0, inner = 0, window = 0, block = 0, conv_group = 0, conv_taps = 0;
    uint32_t rank = 0, top_k = 0;
    int32_t mask = -1;
    float eps = 0, rope_theta = 0;
    std::vector<uint32_t> targets;   // las capas del modelo grande cuya salida lee, en orden

    // Nada si el HNF no trae borrador; lanza si lo trae y no vale.
    static std::optional<DraftShape> read(const HnfLoader& loader, const GlimmerShape& text);
};

class GlimmerDraft {
public:
    GlimmerDraft(const DraftShape& shape, const GlimmerShape& text) : shape_(shape), text_(text) {}
    ~GlimmerDraft();
    GlimmerDraft(const GlimmerDraft&) = delete;
    GlimmerDraft& operator=(const GlimmerDraft&) = delete;

    const DraftShape& shape() const { return shape_; }
    // Lo que ocupa además de los pesos: la memoria de trabajo con tandas de `max_rows`, y el anillo de cada conversación.
    uint64_t working_bytes(uint32_t max_rows) const;
    uint64_t session_bytes() const;

    // En la GPU principal, donde están el embebido y la cabeza. Con el modelo repartido, `secondary` lleva las capas desde
    // `boundary`: lo que sale de ellas cruza por RAM anclada.
    void prepare(Engine& engine, Engine* secondary, uint32_t boundary);
    void open_session(const std::string& prefix);
    void close_session(const std::string& prefix);

    // Un paso del modelo grande ha dejado en GlimmerModel::kCaptured lo de sus filas, desde `position`; de ellas valen las
    // `rows` primeras. No se proyectan hasta que hacen falta (flush): las comprobadas y descartadas nunca llegan.
    void captured(const std::string& prefix, uint32_t position, uint32_t rows);
    // Hasta dónde vale lo pendiente de esta conversación, que ha avanzado o rebobinado hasta `position`.
    void trim(const std::string& prefix, uint32_t position);
    // Al anillo lo pendiente, sea de quien sea: hay que llamarlo antes de cada paso del modelo grande, que lo pisa.
    void flush();
    // Los `block` − 1 tokens que siguen a `token`, que va en `position`, en kProposed y en `out`.
    void propose(const std::string& prefix, uint32_t position, int32_t token, int32_t* out);

    // Las partes, para compararlas con la referencia. `context` lee las filas [first, first + rows) de lo capturado.
    static constexpr uint32_t kSlice = 128;   // filas que se proyectan de una vez
    CommandBuffer context(uint32_t first, uint32_t rows);
    CommandBuffer context_layer(uint32_t layer, uint32_t rows, uint32_t position, const std::string& prefix);
    CommandBuffer input();
    CommandBuffer block_layer(uint32_t layer, uint32_t position, const std::string& prefix);
    CommandBuffer head();

    static constexpr const char* kContext = "_draft.ctx";       // [filas, H] FP16
    static constexpr const char* kHidden = "_draft.h";          // el residuo del bloque [16, H] FP32
    static constexpr const char* kFinal = "_draft.n";           // tras la norma final [16, H] FP16
    static constexpr const char* kCandidates = "_draft.cand";   // [15, 16] INT32
    static constexpr const char* kPoints = "_draft.points";     // sus logits, FP32
    static constexpr const char* kProposed = "_draft.proposed"; // [15] INT32

private:
    bool few_rows() const;
    void view(const std::string& name, uint32_t rows);
    void bring_captured(uint32_t first, uint32_t rows);

    DraftShape shape_;
    GlimmerShape text_;
    Engine* engine_ = nullptr;
    Engine* secondary_ = nullptr;
    uint32_t boundary_ = 0;
    void* host_ = nullptr;   // el cruce, de kSlice filas
    struct {
        std::string prefix;
        uint32_t position = 0, rows = 0, total = 0;
    } pending_;
};

}  // namespace helios
