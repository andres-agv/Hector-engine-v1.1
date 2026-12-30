#pragma once

// ============================================================================
// Visión de la familia Qwen3.5
// ============================================================================
// La torre (qwen35_vision.hpp) da un vector por cada bloque de 2×2 parches. Entran en el
// texto como tokens causales corrientes, así que van por las mismas capas que el texto: lo
// único distinto es que su entrada es el vector en vez de un embedding, y su posición, que
// es en tres ejes. El texto de antes y de después del marcador lo procesa la sesión.
//
// Uso interno de la sesión: inference_model_graph.cpp lo crea al cargar el modelo.

#include "inference_session.hpp"
#include "multimodal_adapter.hpp"
#include "qwen35_vision.hpp"

#include <cuda_fp16.h>

namespace helios {

class Qwen35VisionAdapter final : public MultimodalAdapter {
public:
    Qwen35VisionAdapter(ModelState& model, const Qwen35VisionConfig& config, uint32_t chunk);
    ~Qwen35VisionAdapter() override;

    const char* id() const override { return "helios.qwen35.vision.v1"; }
    MultimodalAdapterLimits limits() const override {
        return {attachment_kind_bit(AttachmentKind::ImageRgb8), 1, 1u << 20, size_t{300} * 1024 * 1024};
    }
    int32_t marker_token(AttachmentKind kind) const override {
        return kind == AttachmentKind::ImageRgb8 ? runner_.config().image_token : -1;
    }
    bool prefix_is_text() const override { return true; }

    bool prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache,
                 MultimodalPrefillResult& result, std::string* error) override;

private:
    ModelState& M_;
    Qwen35VisionRunner runner_;
    uint32_t chunk_;
    half* vectors_ = nullptr;
};

}  // namespace helios
