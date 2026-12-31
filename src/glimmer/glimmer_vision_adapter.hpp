// La visión de Muse Glimmer en las sesiones. La torre (glimmer_vision.hpp) da un vector por cada token de imagen, que va al
// paso del texto en el sitio del embebido; el texto de antes y de después lo procesa la sesión.
//
// En el prompt la imagen es un solo `<|patch|>`, como lo escribe la plantilla. Aquí se convierte en lo que pone el
// procesador de transformers: `<|image_start|>`, un puesto por token y `<|image_end|>`.
//
// Uso interno de la sesión: inference_model_glimmer.cpp lo crea al cargar el modelo.
#pragma once

#include "glimmer_vision.hpp"
#include "inference_session.hpp"
#include "multimodal_adapter.hpp"

namespace helios {

class GlimmerVisionAdapter final : public MultimodalAdapter {
public:
    GlimmerVisionAdapter(ModelState& model, const GlimmerVisionConfig& config);

    const char* id() const override { return "helios.glimmer.vision.v1"; }
    MultimodalAdapterLimits limits() const override {
        return {attachment_kind_bit(AttachmentKind::ImageRgb8), 1, 1u << 20, size_t{300} * 1024 * 1024};
    }
    int32_t marker_token(AttachmentKind kind) const override {
        return kind == AttachmentKind::ImageRgb8 ? runner_.config().image_token : -1;
    }
    bool prefix_is_text() const override { return true; }

    bool prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache, MultimodalPrefillResult& result,
                 std::string* error) override;

private:
    std::vector<half> look(const GlimmerVisionInput& image);
    void step(const std::vector<int32_t>& tokens, const half* vectors, uint32_t first_vector, uint32_t vector_rows, uint32_t position,
              const KVCacheParams& cache);

    ModelState& M_;
    GlimmerVisionRunner runner_;
};

}  // namespace helios
