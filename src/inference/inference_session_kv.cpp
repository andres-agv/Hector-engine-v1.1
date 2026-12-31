// Rebobinar, vaciar y dejar copias del estado de una sesión, y las posiciones del texto. Lo que
// depende del modelo (KV, anillos, capas lineales) lo hace su SessionState; aquí va lo común:
// los tokens que hay en el KV y las posiciones de Qwen3.5 con visión. Ver InferenceSession::Impl.

#include "inference_session_internal.hpp"

namespace helios {

SessionModel InferenceSession::Impl::session_model() const {
    SessionModel m{*engine, loader, gb, model_config, arch};
    m.use_cuda_graphs = M.use_cuda_graphs;
    if (M.split) {
        m.secondary_engine = M.secondary_engine.get();
        m.secondary_gb = &M.secondary_gb;
        m.split = M.split.get();
        m.split_boundary = M.split_boundary;
    }
    m.max_prefill = max_prefill_tanda(loader, is_gemma4);
    m.inkling = M.inkling.get();
    m.glimmer = M.glimmer.get();
    m.draft = M.draft.get();
    return m;
}

InferenceSession::Impl::~Impl() {
    std::lock_guard<std::timed_mutex> lock(M.en_uso);
    engine->sync();
    if (!state) return;
    invalidate_graphs();
    // Las vistas de los tensores no pueden sobrevivir a lo que reservó esta sesión.
    if (!kv_prefix.empty()) state->release();
}

void InferenceSession::Impl::rewind(uint32_t p) {
    // Un estado recurrente no se deshace: vuelve a su copia más cercana por debajo y la sesión
    // queda AHÍ, no en p. Quien llama mira position() después.
    const std::optional<uint32_t> at = state->rewind(p);
    if (!at) {
        clear();   // la copia o la ventana del anillo que hacía falta ya no está
        return;
    }
    p = *at;
    while (!rope_steps.empty() && rope_steps.back().first > p) {
        rope_delta = rope_steps.back().second;
        rope_steps.pop_back();
    }
    if (kv_tokens.size() > p) kv_tokens.resize(p);
    published_position.store(position(), std::memory_order_relaxed);
}

void InferenceSession::Impl::clear() {
    state->reset();
    instructions_end = 0;
    kv_tokens.clear();
    kv_tracked = true;
    rope_delta = 0;
    rope_steps.clear();
    published_position.store(0, std::memory_order_relaxed);
}

void InferenceSession::Impl::write_text_positions(uint32_t first, uint32_t n) {
    if (!arch.rope_axes3) return;
    std::vector<int32_t> rows(size_t(n) * 3);
    for (uint32_t i = 0; i < n; ++i) {
        rows[3 * i] = rows[3 * i + 1] = rows[3 * i + 2] = int32_t(first + i) + rope_delta;
    }
    write_positions(rows);
}

void InferenceSession::Impl::write_positions(const std::vector<int32_t>& rows) {
    const auto put = [&](Engine& target) {
        cudaMemcpy(target.tensors().at("_s.rope3").ptr, rows.data(), rows.size() * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
    };
    if (M.split) {
        M.secondary_engine->activate();
        put(*M.secondary_engine);
        engine->activate();
    }
    put(*engine);
}

void InferenceSession::Impl::snapshot(bool anchor) {
    state->snapshot(anchor);
    if (anchor && instructions_end > 0 && position() == instructions_end) state->keep_snapshot(instructions_end);
}

void InferenceSession::Impl::sync_all() { state->sync(); }

}  // namespace helios
