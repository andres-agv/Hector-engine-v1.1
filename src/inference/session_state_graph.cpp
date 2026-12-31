// Lo común a los estados que corren sobre GraphBuilder (session_state.hpp): el decode de un
// token con grafo CUDA si se puede, el prefill de una tanda, y las dos cosas con el modelo en
// una GPU o repartido entre dos.

#include "session_state.hpp"

namespace helios {

void GraphSessionState::decode(uint32_t pos) {
    before_step(pos, 1);
    if (m_.split) m_.split->update_device_cache_pos(int32_t(pos), 1);
    else m_.engine.update_device_cache_pos(pos, 1);

    if (m_.split) {
        const Gemma4SplitForward::Parts parts{decode_cb_, decode_rest_, decode_head_};
        if (!decode_built_) {
            build_split(1, pos, decode_cb_, decode_rest_, decode_head_);
            decode_built_ = true;
            m_.split->run(parts);
            m_.engine.sync();
        } else if (m_.use_cuda_graphs && !graph_unavailable_) {
            const bool replay = m_.split->graphs_ready();
            m_.split->replay(parts);
            if (m_.split->graphs_ready()) {
                if (replay) ++stats_.replays; else ++stats_.captures;
            } else {
                ++stats_.fallbacks;
                graph_unavailable_ = true;   // no se reintenta el mismo fallo en cada token
            }
        } else {
            m_.split->run(parts);
        }
        return;
    }
    if (!decode_built_) {
        decode_cb_ = build(1, pos);
        decode_built_ = true;
        m_.engine.execute(decode_cb_);
        m_.engine.sync();
    } else if (m_.use_cuda_graphs && !graph_unavailable_) {
        const bool replay = m_.engine.graph_ready();
        m_.engine.execute_graph_replay(decode_cb_);
        if (m_.engine.graph_ready()) {
            if (replay) ++stats_.replays; else ++stats_.captures;
        } else {
            ++stats_.fallbacks;
            graph_unavailable_ = true;   // no se reintenta el mismo fallo en cada token
        }
    } else {
        m_.engine.execute(decode_cb_);
    }
}

void GraphSessionState::prefill(uint32_t pos, uint32_t n) {
    before_step(pos, n);
    // El prefill cambia vistas del scratch, también las de QKV y compuertas sin copia: el
    // decode siguiente tiene que reconstruir las suyas antes de capturar o de ejecutar.
    invalidate_graphs();
    if (m_.split) {
        CommandBuffer first, rest, head;
        m_.split->update_device_cache_pos(int32_t(pos), int32_t(n));
        build_split(n, pos, first, rest, head);
        m_.split->run({first, rest, head});
    } else {
        m_.engine.execute(build(n, pos));
    }
    m_.engine.sync();
}

void GraphSessionState::invalidate_graphs() {
    if (m_.split) on_secondary([](Engine& e) { e.invalidate_graph(); });
    m_.engine.invalidate_graph();
    decode_built_ = false;
}

void GraphSessionState::retry_graphs() {
    graph_unavailable_ = false;
    stats_ = {};
}

void GraphSessionState::sync() {
    if (m_.split) on_secondary([](Engine& e) { e.sync(); });
    m_.engine.sync();
}

}  // namespace helios
