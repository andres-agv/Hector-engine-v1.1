// La visión de Inkling 2 sobre el paso del texto (ver inkling2_vision_adapter.hpp).

#include "inkling2_vision_adapter.hpp"
#include "inference_session_internal.hpp"

#include <stdexcept>

namespace helios {

Inkling2VisionAdapter::Inkling2VisionAdapter(Model::Impl& model, const Inkling2VisionConfig& config)
    : M_(model), runner_(model.loader, config) {
    const uint32_t max_tokens = config.max_patches / (config.merge * config.merge);
    if (config.out_hidden != model.model_config.hidden_size()) {
        throw std::runtime_error("Inkling 2: la torre visual no da vectores del ancho del texto");
    }
    if (max_tokens > model.inkling->max_rows()) {
        throw std::runtime_error("Inkling 2: una imagen no cabe en los búferes del paso");
    }
    model.engine->tensors().allocate_and_register(kVectors, {max_tokens, config.out_hidden}, dtype::FP16());
}

Inkling2VisionAdapter::~Inkling2VisionAdapter() {
    M_.engine->activate();
    if (M_.engine->tensors().exists(kVectors)) M_.engine->tensors().remove(kVectors);
}

bool Inkling2VisionAdapter::prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache,
                                    MultimodalPrefillResult& result, std::string* error) {
    result = {};
    const auto fail = [&](const std::string& why) { if (error) *error = why; return false; };
    if (turn.attachments.size() != 1 || turn.attachments.front().kind != AttachmentKind::ImageRgb8) {
        return fail("la visión de Inkling 2 admite una imagen RGB8 por llamada");
    }
    try {
        const TurnAttachment& image = turn.attachments.front();
        Engine& engine = *M_.engine;
        engine.activate();
        TensorInfo& vectors = engine.tensors().at(kVectors);
        Inkling2ImageGrid grid;
        std::string why;
        if (!runner_.run({static_cast<const uint8_t*>(image.data), image.width, image.height, image.row_stride_bytes},
                         static_cast<half*>(vectors.ptr), grid, engine.config().stream, &why)) {
            return fail(why);
        }
        const uint32_t total = grid.tokens();
        if (cache.max_cache_len == 0 || cache.cache_position + total + 8 >= cache.max_cache_len) {
            return fail("la imagen no cabe en el contexto restante");
        }
        // Un paso con los tokens de la imagen: el marcador en cada puesto (su embebido se sustituye) y
        // los vectores encima, en la caché de la sesión.
        Inkling2Model& model = *M_.inkling;
        const std::vector<int32_t> markers(total, runner_.config().image_token);
        const TensorInfo& tokens = engine.tensors().at(std::string(Inkling2Model::kTokens) + "@");
        if (cudaMemcpy(tokens.ptr, markers.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("no pude dejar los marcadores de la imagen");
        }
        model.use_state(Inkling2Model::state_prefix(cache.kv_prefix), cache.max_cache_len);
        model.run(engine, model.step(engine, Inkling2Model::kTokens, total, cache.cache_position, nullptr,
                                     {{0, total, kVectors}}));
        engine.sync();
        result.sequence_tokens = total;
        result.injected_tokens = total;
        result.attachment_count = 1;
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

}  // namespace helios
