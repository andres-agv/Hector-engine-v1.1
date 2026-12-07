// El KV de una sesión y el estado de sus capas lineales: rebobinar, vaciar, dejar
// copias y las posiciones del texto. Ver InferenceSession::Impl.

#include "inference_session_internal.hpp"

namespace helios {

InferenceSession::Impl::~Impl() {
    std::lock_guard<std::timed_mutex> lock(M.en_uso);
    engine->sync();
    invalidate_graphs();
    // External tensor views must not outlive this session's allocations.
    if (!kv_prefix.empty()) {
        linear.release(*engine);
        if (M.split && !is_gemma4) {
            // Lo reservado en la segunda GPU se libera con ella activa.
            M.secondary_engine->activate();
            secondary_linear.release(*M.secondary_engine);
            secondary_plain_cache.free();
            engine->activate();
        }
        // Todas las capas del modelo: con capas lineales la caché solo cubre las de
        // atención y sus nombres no son correlativos.
        for (uint32_t l = 0; l < arch.num_layers; ++l) {
            Engine& owner = M.split && l >= M.split_boundary ? *M.secondary_engine : *engine;
            const auto base = kv_prefix + ".layer" + std::to_string(l);
            owner.tensors().remove(base + ".k");
            owner.tensors().remove(base + ".v");
        }
    }
}

void InferenceSession::Impl::invalidate_graphs() {
    if (M.split) {
        M.secondary_engine->activate();
        M.secondary_engine->invalidate_graph();
        engine->activate();
    }
    engine->invalidate_graph();
}

void InferenceSession::Impl::rewind(uint32_t p) {
    if (is_gemma4 && !gemma_kv_cache.rewind_to(p)) {
        clear(); // The required ring window has already been overwritten.
        return;
    }
    // Un estado recurrente no se deshace: se vuelve a la copia más cercana por debajo
    // y la sesión queda AHÍ, no en p. Quien llama mira position() después.
    if (linear.active() && p < position()) {
        sync_all();
        const std::optional<uint32_t> restored = linear.restore_at_or_before(p);
        if (secondary_linear.active()) {
            // Las dos se guardan a la vez, así que caen en la misma copia.
            M.secondary_engine->activate();
            const std::optional<uint32_t> other = secondary_linear.restore_at_or_before(p);
            engine->activate();
            if (other != restored) { clear(); return; }
        }
        if (!restored) { clear(); return; }
        p = *restored;
    }
    if (!is_gemma4) kv_cache.rewind_to(p);
    while (!rope_steps.empty() && rope_steps.back().first > p) {
        rope_delta = rope_steps.back().second;
        rope_steps.pop_back();
    }
    if (kv_tokens.size() > p) kv_tokens.resize(p);
    published_position.store(position(), std::memory_order_relaxed);
}

void InferenceSession::Impl::clear() {
    if (is_gemma4) gemma_kv_cache.reset(); else kv_cache.reset();
    if (linear.active()) {
        sync_all();
        linear.reset();
        if (secondary_linear.active()) {
            M.secondary_engine->activate();
            secondary_linear.reset();
            engine->activate();
        }
    }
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
    if (!linear.active()) return;
    sync_all();
    linear.save(position(), anchor);
    if (secondary_linear.active()) {
        M.secondary_engine->activate();
        secondary_linear.save(position(), anchor);
        engine->activate();
    }
}

void InferenceSession::Impl::sync_all() {
    if (M.split) {
        M.secondary_engine->activate();
        M.secondary_engine->sync();
        engine->activate();
    }
    engine->sync();
}

}  // namespace helios
