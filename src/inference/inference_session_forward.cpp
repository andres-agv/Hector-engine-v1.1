// Un token o una tanda de una sesión: los ids a la entrada, las posiciones, el paso del grafo
// (que da el estado de la familia, session_state.hpp, con grafo CUDA en el decode si se puede),
// la caché de expertos, las copias del estado y el muestreo.

#include "inference_session_internal.hpp"
#include "linear_state.hpp"

#include <algorithm>
#include <chrono>

#include <cuda_fp16.h>

namespace helios {

int32_t InferenceSession::Impl::forward_one(int32_t token, cudaStream_t stream) {
    require_room(1);
    auto* input_info = engine->tensors().get("input_tokens");
    input_info->shape = {1, 1};
    cudaMemcpy(input_info->ptr, &token, sizeof(int32_t), cudaMemcpyHostToDevice);
    const uint32_t pos = position();
    write_text_positions(pos, 1);
    state->step(pos, token);
    advance(1);
    if (M.expert_cache) {
        // Lo que este token leyó de la RAM sube a la caché antes del siguiente.
        sync_all();
        M.expert_cache->after_token();
        if (M.secondary_expert_cache) {
            M.secondary_engine->activate();
            M.secondary_expert_cache->after_token();
            engine->activate();
        }
    }
    if (position() % LinearState::kEvery == 0) snapshot(false);
    if (kv_tracked) kv_tokens.push_back(token);
    auto* logits = state->logits();
    return sampler.sample((const half*)logits->ptr, model_config.vocab_size(),
                          sample_config, stream);
}

std::optional<int32_t> InferenceSession::Impl::forward_batch(
        const std::vector<int32_t>& ids, cudaStream_t stream,
        const std::atomic<bool>& cancel, uint32_t& processed,
        const PrefillProgressCallback& on_progress, const std::vector<size_t>& anchors) {
    int32_t next = 0;
    size_t done = 0;
    size_t next_anchor = 0;   // la primera de `anchors` que falta por dejar
    while (next_anchor < anchors.size() && anchors[next_anchor] == 0) {
        snapshot(true);
        ++next_anchor;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto report = [&]() {
        processed = static_cast<uint32_t>(done);
        if (on_progress) on_progress(processed, static_cast<uint32_t>(ids.size()),
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
    };
    require_room(ids.size());
    while (done < ids.size()) {
        if (cancel.load(std::memory_order_relaxed)) return std::nullopt;
        size_t n = std::min(static_cast<size_t>(kPrefillChunk), ids.size() - done);
        // La tanda se corta en el ancla para que el estado quede justo ahí.
        const bool anchor_left = next_anchor < anchors.size();
        if (anchor_left) n = std::min(n, anchors[next_anchor] - done);
        const bool to_anchor = anchor_left && done + n == anchors[next_anchor];
        if (to_anchor) {
            ++next_anchor;
            while (next_anchor < anchors.size() && anchors[next_anchor] <= done + n) ++next_anchor;
        }
        if (n == 1) {
            next = forward_one(ids[done], stream); done += 1;
            if (to_anchor) snapshot(true);
            report(); continue;
        }

        auto* input_info = engine->tensors().get("input_tokens");
        input_info->shape = {1, static_cast<uint32_t>(n)};
        cudaMemcpy(input_info->ptr, ids.data() + done, n * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
        const uint32_t pos = position();
        write_text_positions(pos, static_cast<uint32_t>(n));
        state->prefill(pos, static_cast<uint32_t>(n));
        advance(static_cast<uint32_t>(n));
        snapshot(to_anchor);
        if (kv_tracked) kv_tokens.insert(kv_tokens.end(), ids.begin() + done,
                                         ids.begin() + done + n);
        if (to_anchor) {
            // La tanda del ancla nunca es la última: su muestreo no serviría de nada.
            done += n;
            report();
            continue;
        }
        auto* logits = state->logits();
        next = sampler.sample((const half*)logits->ptr, model_config.vocab_size(),
                              sample_config, stream);
        done += n;
        report();
    }
    return cancel.load(std::memory_order_relaxed) ? std::nullopt
                                                : std::optional<int32_t>(next);
}

}  // namespace helios
