// El estado de una sesión de Muse Glimmer (ver session_state.hpp): la K/V de cada capa en el motor donde está la
// capa. El paso lo da GlimmerModel, que es del modelo y comparten las sesiones; el decode con grafo CUDA y el reparto
// entre dos GPU son los de GraphSessionState.
//
// Las capas de ventana guardan un anillo (GlimmerShape::kv_layers). Se puede volver a un puesto mientras el anillo
// conserve la ventana que mira ese puesto; más atrás hay que releer la conversación.

#include "session_state.hpp"

#include "glimmer_model.hpp"
#include "inference_session_internal.hpp"

#include <utility>
#include <vector>

namespace helios {
namespace {

class GlimmerSessionState final : public GraphSessionState {
public:
    explicit GlimmerSessionState(const SessionModel& model) : GraphSessionState(model), model_(*model.glimmer) {}

    bool allocate(const Init& init, std::string* error) override {
        prefix_ = init.prefix;
        max_seq_len_ = init.max_seq_len;
        const uint32_t layers = model_.shape().layers, cut = m_.split ? m_.split_boundary : layers;
        bool ok = reserve(cache_, m_.engine, 0, cut);
        if (ok && m_.split) on_secondary([&](Engine& second) { ok = reserve(secondary_cache_, second, cut, layers); });
        if (!ok) *error = "no pude reservar la K/V de Glimmer";
        return ok;
    }

    void release() override {
        for (uint32_t l = 0; l < model_.shape().layers; ++l) {
            KVCache::remove_tensors(m_.split && l >= m_.split_boundary ? *m_.secondary_engine : m_.engine, prefix_, l);
        }
    }

    // La posición la lleva la caché de la GPU principal; las capas de ventana son iguales en las dos.
    uint32_t position() const override { return cache_.position(); }
    void advance(uint32_t n) override { cache_.advance(n); }
    bool can_rewind(uint32_t p) const override { return p == 0 || cache_.can_rewind_to(p); }
    std::optional<uint32_t> rewind(uint32_t p) override {
        if (p == 0) cache_.reset();
        else if (!cache_.rewind_to(p)) return std::nullopt;
        return p;
    }
    void reset() override { cache_.reset(); }

    TensorInfo* logits() override { return m_.engine.tensors().get(GlimmerModel::kLogits); }

protected:
    void before_step(uint32_t pos, uint32_t n) override { cache_.note_write_end(pos + n); }

    CommandBuffer build(uint32_t seq, uint32_t pos) override {
        CommandBuffer cb = model_.input(m_.engine, "input_tokens", seq);
        cb.append(model_.layers(m_.engine, 0, model_.shape().layers, seq, pos, cache()));
        cb.append(model_.head(m_.engine, seq));
        return cb;
    }

    void build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest, CommandBuffer& head) override {
        on_secondary([&](Engine& second) { rest = model_.layers(second, m_.split_boundary, model_.shape().layers, seq, pos, cache()); });
        first = model_.input(m_.engine, "input_tokens", seq);
        first.append(model_.layers(m_.engine, 0, m_.split_boundary, seq, pos, cache()));
        head = model_.head(m_.engine, seq);
    }

private:
    bool reserve(KVCache& cache, Engine& engine, uint32_t first, uint32_t end) {
        std::vector<KvLayer> layers = model_.shape().kv_layers(max_seq_len_, kPrefillChunk);
        for (uint32_t l = 0; l < layers.size(); ++l) layers[l].hosted = l >= first && l < end;
        if (!cache.allocate(std::move(layers), max_seq_len_)) return false;
        cache.register_tensors(engine, prefix_);
        return true;
    }
    GlimmerModel::Cache cache() const { return {prefix_, max_seq_len_}; }

    const GlimmerModel& model_;
    KVCache cache_, secondary_cache_;
};

}  // namespace

std::unique_ptr<SessionState> make_glimmer_session_state(const SessionModel& model) {
    return std::make_unique<GlimmerSessionState>(model);
}

}  // namespace helios
