// La visión de la familia Qwen3.5 sobre las capas del texto (ver qwen35_vision_adapter.hpp).

#include "qwen35_vision_adapter.hpp"
#include "inference_session_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace helios {

Qwen35VisionAdapter::Qwen35VisionAdapter(Model::Impl& model, const Qwen35VisionConfig& config, uint32_t chunk)
    : M_(model), runner_(model.loader, config), chunk_(chunk) {
    if (cudaMalloc(&vectors_, size_t(config.max_tokens()) * config.out_hidden * sizeof(half)) != cudaSuccess) {
        vectors_ = nullptr;
        throw std::runtime_error("sin memoria para los vectores de la imagen");
    }
}

Qwen35VisionAdapter::~Qwen35VisionAdapter() {
    M_.engine->activate();
    if (vectors_) cudaFree(vectors_);
}

bool Qwen35VisionAdapter::prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache,
                                  MultimodalPrefillResult& result, std::string* error) {
    result = {};
    const auto fail = [&](const std::string& why) { if (error) *error = why; return false; };
    if (turn.attachments.size() != 1 || turn.attachments.front().kind != AttachmentKind::ImageRgb8) {
        return fail("la visión de Qwen3.5 admite una imagen RGB8 por turno");
    }
    try {
        const TurnAttachment& image = turn.attachments.front();
        Engine& engine = *M_.engine;
        engine.activate();
        Qwen35ImageGrid grid;
        std::string why;
        if (!runner_.run({static_cast<const uint8_t*>(image.data), image.width, image.height, image.row_stride_bytes},
                         vectors_, grid, engine.config().stream, &why)) {
            return fail(why);
        }
        const uint32_t total = grid.tokens(), width = runner_.config().out_hidden;
        if (width != M_.model_config.hidden_size()) return fail("la torre visual no da vectores del ancho del texto");
        if (cache.max_cache_len == 0 || cache.cache_position + total + 8 >= cache.max_cache_len) {
            return fail("la imagen no cabe en el contexto restante");
        }
        // Todos los vectores comparten el «tiempo»; fila y columna cuentan desde donde
        // empieza la imagen.
        const int32_t start = int32_t(cache.cache_position) + turn.position_delta;
        for (uint32_t done = 0; done < total; done += chunk_) {
            const uint32_t n = std::min(chunk_, total - done), slot = cache.cache_position + done;
            std::vector<int32_t> rows(size_t(n) * 3);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t token = done + i;
                rows[3 * i] = start;
                rows[3 * i + 1] = start + int32_t(token / grid.columns);
                rows[3 * i + 2] = start + int32_t(token % grid.columns);
            }
            const KVCacheParams here{cache.kv_prefix, slot, cache.max_cache_len};
            const auto put = [&](Engine& target) {
                cudaMemcpy(target.tensors().at("_s.rope3").ptr, rows.data(), rows.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice);
            };
            const size_t bytes = size_t(n) * width * sizeof(half);
            const half* source = vectors_ + size_t(done) * width;
            if (M_.arch.has_ple()) {
                // Qwen4: la PLE de n-gramas lee los ids del paso. Por cada vector de la
                // imagen va el token de imagen, como en la referencia.
                TensorInfo& ids = engine.tensors().at("input_tokens");
                ids.shape = {1, n};
                const std::vector<int32_t> image(n, M_.arch.ple_params[3]);
                if (cudaMemcpy(ids.ptr, image.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    return fail("no pude dejar los ids de la imagen");
                }
            }
            if (M_.split) {
                M_.secondary_engine->activate();
                put(*M_.secondary_engine);
                CommandBuffer rest = M_.secondary_gb.build_span_layers(
                    *M_.secondary_engine, M_.model_config, M_.arch, M_.split_boundary, M_.arch.num_layers, 1, n, here);
                engine.activate();
                put(engine);
                M_.split->update_device_cache_pos(int32_t(slot), int32_t(n));
                CommandBuffer first = M_.gb.build_span_layers(engine, M_.model_config, M_.arch, 0, M_.split_boundary, 1, n, here);
                const CommandBuffer head = M_.gb.build_head_only(M_.model_config, M_.arch, n);
                if (cudaMemcpy(engine.tensors().at("_s.hidden").ptr, source, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    return fail("no pude dejar la imagen en la entrada del texto");
                }
                M_.split->run({first, rest, head});
            } else {
                put(engine);
                engine.update_device_cache_pos(slot, n);
                CommandBuffer layers = M_.gb.build_span_layers(engine, M_.model_config, M_.arch, 0, M_.arch.num_layers, 1, n, here);
                layers.append(M_.gb.build_head_only(M_.model_config, M_.arch, n));
                if (cudaMemcpy(engine.tensors().at("_s.hidden").ptr, source, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    return fail("no pude dejar la imagen en la entrada del texto");
                }
                engine.execute(layers);
            }
            engine.sync();
        }
        result.sequence_tokens = total;
        result.injected_tokens = total;
        result.attachment_count = 1;
        result.position_delta_change = int32_t(std::max(grid.rows, grid.columns)) - int32_t(total);
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

}  // namespace helios
