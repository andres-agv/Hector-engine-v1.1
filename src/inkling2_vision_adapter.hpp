#pragma once

// ============================================================================
// Visión de Inkling 2 en las sesiones
// ============================================================================
// La torre (inkling2_vision.hpp) da un vector por cada bloque de 40×40 píxeles. Entran en el texto
// como tokens causales corrientes: el paso de Inkling2Model pone cada vector sobre el embebido ya
// normalizado de su puesto (ImageRows) y lo demás es igual que el texto. El texto de antes y de después
// del marcador lo procesa la sesión.
//
// En el prompt la imagen va en su propio mensaje, como en la plantilla del modelo:
//   <|message_user|><|content_image|><|unused_200054|><|end_message|>
// con un solo marcador, que aquí se expande a los tokens de la rejilla.
//
// Uso interno de la sesión: inference_model_inkling2.cpp lo crea al cargar el modelo.

#include "inference_session.hpp"
#include "inkling2_vision.hpp"
#include "multimodal_adapter.hpp"

namespace helios {

class Inkling2VisionAdapter final : public MultimodalAdapter {
public:
    Inkling2VisionAdapter(Model::Impl& model, const Inkling2VisionConfig& config);
    ~Inkling2VisionAdapter() override;

    const char* id() const override { return "helios.inkling2.vision.v1"; }
    MultimodalAdapterLimits limits() const override {
        return {attachment_kind_bit(AttachmentKind::ImageRgb8), 1, 1u << 20, size_t{300} * 1024 * 1024};
    }
    int32_t marker_token(AttachmentKind kind) const override {
        return kind == AttachmentKind::ImageRgb8 ? runner_.config().image_token : -1;
    }
    bool prefix_is_text() const override { return true; }

    bool prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache,
                 MultimodalPrefillResult& result, std::string* error) override;

    // Donde quedan los vectores de la imagen para el paso: [tokens, ancho del texto] en FP16.
    static constexpr const char* kVectors = "_ink.image";

private:
    Model::Impl& M_;
    Inkling2VisionRunner runner_;
};

}  // namespace helios
