// Un paso del grafo de una sesión: el decode de un token (con grafo CUDA si se puede) y
// el prefill por tandas, con el modelo entero en una GPU o repartido entre dos.

#include "inference_session_internal.hpp"

#include <algorithm>
#include <chrono>

#include <cuda_fp16.h>

namespace helios {

// Las mismas piezas de build_gemma4_forward_cached, cada una en su GPU.
void InferenceSession::Impl::build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest,
                                         CommandBuffer& head) {
    const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
    if (!is_gemma4) {
        M.secondary_engine->activate();
        rest = M.secondary_gb.build_span_layers(*M.secondary_engine, model_config, arch,
                                                M.split_boundary, arch.num_layers, 1, seq, params);
        engine->activate();
        first = gb.build_span_input(*engine, arch, "input_tokens", 1, seq);
        first.append(gb.build_span_layers(*engine, model_config, arch, 0, M.split_boundary, 1, seq, params));
        head = gb.build_head_only(model_config, arch, seq);
        return;
    }
    const Gemma4Config& gemma = loader.gemma4_config();
    M.secondary_engine->activate();
    rest = M.secondary_gb.build_gemma4_layers_cached(
        *M.secondary_engine, model_config, gemma, arch, M.split_boundary, arch.num_layers,
        1, seq, params);
    engine->activate();
    first = gb.build_gemma4_input(*engine, model_config, gemma, arch, "input_tokens", 1, seq);
    first.append(gb.build_gemma4_layers_cached(*engine, model_config, gemma, arch, 0,
                                               M.split_boundary, 1, seq, params));
    head = gb.build_gemma4_head(model_config, gemma, arch, seq);
}

int32_t InferenceSession::Impl::forward_one(int32_t token, cudaStream_t stream) {
    auto* input_info = engine->tensors().get("input_tokens");
    input_info->shape = {1, 1};
    cudaMemcpy(input_info->ptr, &token, sizeof(int32_t), cudaMemcpyHostToDevice);
    uint32_t pos = position();
    if (is_gemma4) gemma_kv_cache.note_write_end(pos + 1);
    write_text_positions(pos, 1);
    if (M.split) M.split->update_device_cache_pos(pos, 1);
    else engine->update_device_cache_pos(pos, 1);

    if (M.split) {
        const Gemma4SplitForward::Parts parts{decode_cb, decode_rest, decode_head};
        if (!decode_cb_built) {
            build_split(1, pos, decode_cb, decode_rest, decode_head);
            decode_cb_built = true;
            M.split->run(parts);
            engine->sync();
        } else if (M.use_cuda_graphs && !graph_unavailable) {
            const bool replay = M.split->graphs_ready();
            M.split->replay(parts);
            if (M.split->graphs_ready()) {
                if (replay) ++graph_replays; else ++graph_captures;
            } else {
                ++graph_fallbacks;
                graph_unavailable = true; // do not retry the same failure per token
            }
        } else {
            M.split->run(parts);
        }
    } else if (!decode_cb_built) {
        if (is_gemma4) {
            const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
            decode_cb = gb.build_gemma4_forward_cached(
                *engine, model_config, loader.gemma4_config(), arch,
                "input_tokens", 1, 1, params);
        } else {
            decode_cb = gb.build_forward_cached(
                *engine, model_config, arch, "input_tokens", 1, 1,
                kv_prefix, pos, kv_config.max_seq_len);
        }
        decode_cb_built = true;
        engine->execute(decode_cb);
        engine->sync();
    } else if (M.use_cuda_graphs && !graph_unavailable) {
        const bool replay = engine->graph_ready();
        engine->execute_graph_replay(decode_cb);
        if (engine->graph_ready()) {
            if (replay) ++graph_replays; else ++graph_captures;
        } else {
            ++graph_fallbacks;
            graph_unavailable = true; // do not retry the same failure per token
        }
    } else {
        engine->execute(decode_cb);
    }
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
    auto* logits = gb.get_logits(*engine);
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
        uint32_t pos = position();
        if (is_gemma4) gemma_kv_cache.note_write_end(pos + static_cast<uint32_t>(n));
        write_text_positions(pos, static_cast<uint32_t>(n));
        // Prefill mutates scratch views, including zero-copy QKV/gate splits.
        // The next decode must rebuild its views before capture or eager use.
        invalidate_graphs();
        decode_cb_built = false;
        CommandBuffer pcb;
        if (M.split) {
            CommandBuffer rest, head;
            M.split->update_device_cache_pos(int32_t(pos), int32_t(n));
            build_split(static_cast<uint32_t>(n), pos, pcb, rest, head);
            M.split->run({pcb, rest, head});
        } else if (is_gemma4) {
            const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
            pcb = gb.build_gemma4_forward_cached(
                *engine, model_config, loader.gemma4_config(), arch,
                "input_tokens", 1, static_cast<uint32_t>(n), params);
        } else {
            pcb = gb.build_forward_cached(
                *engine, model_config, arch, "input_tokens", 1,
                static_cast<uint32_t>(n), kv_prefix, pos, kv_config.max_seq_len);
        }
        if (!M.split) engine->execute(pcb);
        engine->sync();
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
        auto* logits = gb.get_logits(*engine);
        next = sampler.sample((const half*)logits->ptr, model_config.vocab_size(),
                              sample_config, stream);
        done += n;
        report();
    }
    return cancel.load(std::memory_order_relaxed) ? std::nullopt
                                                : std::optional<int32_t>(next);
}

}  // namespace helios
