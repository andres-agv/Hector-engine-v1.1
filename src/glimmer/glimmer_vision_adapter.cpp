// La visión de Muse Glimmer sobre el paso del texto (ver glimmer_vision_adapter.hpp).

#include "glimmer_vision_adapter.hpp"
#include "glimmer_draft.hpp"
#include "inference_session_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace helios {

GlimmerVisionAdapter::GlimmerVisionAdapter(ModelState& model, const GlimmerVisionConfig& config) : M_(model), runner_(model.loader, config) {
    if (config.out_hidden != model.glimmer->shape().hidden) throw std::runtime_error("Glimmer: la visión no da vectores del ancho del texto");
}

// En la tarjeta con más sitio: con el modelo repartido suele haber una más holgada.
std::vector<half> GlimmerVisionAdapter::look(const GlimmerVisionInput& image) {
    Engine* where = M_.engine.get();
    if (M_.split_active()) {
        size_t here = 0, there = 0, total = 0;
        M_.engine->activate();
        cudaMemGetInfo(&here, &total);
        M_.secondary_engine->activate();
        cudaMemGetInfo(&there, &total);
        if (there > here) where = M_.secondary_engine.get();
    }
    struct Back { Engine& engine; ~Back() { engine.activate(); } } back{*M_.engine};
    where->activate();
    where->sync();
    return runner_.run(image, where->config().stream);
}

// Un paso con `tokens`; de ellos, `vector_rows` desde `first_vector` llevan los vectores de la imagen.
void GlimmerVisionAdapter::step(const std::vector<int32_t>& tokens, const half* vectors, uint32_t first_vector, uint32_t vector_rows,
                                uint32_t position, const KVCacheParams& cache) {
    Engine& engine = *M_.engine;
    const GlimmerModel& model = *M_.glimmer;
    const uint32_t rows = uint32_t(tokens.size()), layers = model.shape().layers;
    const GlimmerModel::Cache kv{cache.kv_prefix, cache.max_cache_len};
    if (M_.draft) M_.draft->flush();
    engine.activate();
    TensorInfo& input = engine.tensors().at("input_tokens");
    input.shape = {1, rows};
    if (cudaMemcpy(input.ptr, tokens.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("no pude dejar los marcadores de la imagen");
    engine.execute(model.embed(engine, "input_tokens", rows));
    engine.sync();
    const size_t width = model.shape().hidden;
    if (cudaMemcpy(static_cast<half*>(engine.tensors().at(GlimmerModel::kEmbedded).ptr) + first_vector * width, vectors,
                   vector_rows * width * sizeof(half), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("no pude dejar los vectores de la imagen");

    CommandBuffer first = model.normalize(engine, rows);
    if (M_.split_active()) {
        M_.split->update_device_cache_pos(int32_t(position), int32_t(rows));
        first.append(model.layers(engine, 0, M_.split_boundary, rows, position, kv));
        M_.secondary_engine->activate();
        const CommandBuffer rest = model.layers(*M_.secondary_engine, M_.split_boundary, layers, rows, position, kv);
        engine.activate();
        M_.split->run({first, rest, model.head(engine, rows)});
    } else {
        engine.update_device_cache_pos(position, rows);
        first.append(model.layers(engine, 0, layers, rows, position, kv));
        engine.execute(first);
    }
    engine.activate();
    engine.sync();
    if (M_.draft) M_.draft->captured(cache.kv_prefix, position, rows);
}

bool GlimmerVisionAdapter::prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache, MultimodalPrefillResult& result,
                                   std::string* error) {
    result = {};
    const auto fail = [&](const std::string& why) { if (error) *error = why; return false; };
    if (turn.attachments.size() != 1 || turn.attachments.front().kind != AttachmentKind::ImageRgb8)
        return fail("la visión de Glimmer admite una imagen RGB8 por llamada");
    try {
        const TurnAttachment& image = turn.attachments.front();
        const GlimmerVisionConfig& config = runner_.config();
        const GlimmerVisionInput input = glimmer_vision_prepare(
            {static_cast<const uint8_t*>(image.data), image.width, image.height, image.row_stride_bytes}, config);
        const uint32_t patches = input.rows * input.columns / (config.merge * config.merge), total = patches + 2;
        if (cache.cache_position + total + 8 >= cache.max_cache_len) return fail("la imagen no cabe en el contexto restante");
        const std::vector<half> vectors = look(input);
        std::vector<int32_t> tokens(total, config.image_token);
        tokens.front() = config.start_token;
        tokens.back() = config.end_token;
        for (uint32_t at = 0; at < total; at += kPrefillChunk) {
            const uint32_t end = std::min<uint32_t>(at + kPrefillChunk, total);
            // Los vectores ocupan los puestos 1 a `patches`.
            const uint32_t from = std::max(at, 1u), to = std::min(end, patches + 1);
            step({tokens.begin() + at, tokens.begin() + end}, vectors.data() + size_t(from - 1) * config.out_hidden, from - at,
                 to > from ? to - from : 0, cache.cache_position + at, cache);
        }
        result.sequence_tokens = total;
        result.injected_tokens = patches;
        result.attachment_count = 1;
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

}  // namespace helios
