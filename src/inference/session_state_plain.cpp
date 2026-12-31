// El estado de una sesión con KV normal y, si el modelo las tiene, capas lineales (familia
// Qwen3.5 y los modelos sin anillos). Ver session_state.hpp.

#include "session_state.hpp"

#include "kv_cache.hpp"
#include "linear_state.hpp"
#include "qsa_state.hpp"

#include <cuda_fp16.h>

namespace helios {
namespace {

class PlainSessionState final : public GraphSessionState {
public:
    using GraphSessionState::GraphSessionState;

    bool allocate(const Init& init, std::string* error) override {
        prefix_ = init.prefix;
        max_seq_len_ = init.max_seq_len;
        // Con capas lineales la caché es solo de las capas de atención. Con el modelo
        // repartido, la de cada capa vive en la GPU de esa capa.
        const uint32_t boundary = m_.split ? m_.split_boundary : m_.arch.num_layers;
        // La posición de la sesión la lleva la caché de la principal.
        if (!reserve(kv_cache_, m_.engine, 0, boundary)) {
            *error = "no pude reservar el KV";
            return false;
        }
        linear_.allocate(m_.engine, prefix_, m_.arch, 0, boundary);
        qsa_.allocate(m_.engine, prefix_, m_.arch, max_seq_len_, scratch_rows(m_.engine), 0, boundary);
        if (m_.split) {
            bool reserved = true;
            on_secondary([&](Engine& second) {
                bool attention = false;
                for (uint32_t l = boundary; l < m_.arch.num_layers; ++l) attention |= !m_.arch.is_linear(l);
                reserved = !attention || reserve(secondary_cache_, second, boundary, m_.arch.num_layers);
                if (reserved) {
                    secondary_linear_.allocate(second, prefix_, m_.arch, boundary, m_.arch.num_layers);
                    secondary_qsa_.allocate(second, prefix_, m_.arch, max_seq_len_, scratch_rows(second), boundary,
                                            m_.arch.num_layers);
                }
            });
            if (!reserved) {
                *error = "no pude reservar el KV de la segunda GPU";
                return false;
            }
        }
        return true;
    }

    void release() override {
        linear_.release(m_.engine);
        qsa_.release(m_.engine);
        if (m_.split) {
            // Lo reservado en la segunda GPU se libera con ella activa.
            on_secondary([&](Engine& second) {
                secondary_linear_.release(second);
                secondary_qsa_.release(second);
                secondary_cache_.free();
            });
        }
        // Todas las capas del modelo: con capas lineales la caché solo cubre las de atención y
        // sus nombres no son correlativos.
        for (uint32_t l = 0; l < m_.arch.num_layers; ++l) {
            Engine& owner = m_.split && l >= m_.split_boundary ? *m_.secondary_engine : m_.engine;
            KVCache::remove_tensors(owner, prefix_, l);
        }
    }

    uint32_t position() const override { return kv_cache_.position(); }
    void advance(uint32_t n) override { kv_cache_.advance(n); }
    bool can_rewind(uint32_t p) const override { return p <= position(); }

    std::optional<uint32_t> rewind(uint32_t p) override {
        // Un estado recurrente no se deshace: se vuelve a la copia más cercana por debajo.
        if (linear_.active() && p < position()) {
            sync();
            const std::optional<uint32_t> restored = linear_.restore_at_or_before(p);
            if (secondary_linear_.active()) {
                // Las dos se guardan a la vez, así que caen en la misma copia.
                std::optional<uint32_t> other;
                on_secondary([&](Engine&) { other = secondary_linear_.restore_at_or_before(p); });
                if (other != restored) return std::nullopt;
            }
            if (!restored) return std::nullopt;
            p = *restored;
        }
        kv_cache_.rewind_to(p);
        return p;
    }

    void reset() override {
        kv_cache_.reset();
        if (!linear_.active()) return;
        sync();
        linear_.reset();
        if (secondary_linear_.active()) on_secondary([&](Engine&) { secondary_linear_.reset(); });
    }

    bool keeps_snapshots() const override { return linear_.active(); }

    void snapshot(bool anchor) override {
        if (!linear_.active()) return;
        sync();
        linear_.save(position(), anchor);
        if (secondary_linear_.active()) on_secondary([&](Engine&) { secondary_linear_.save(position(), anchor); });
    }

    void keep_snapshot(uint32_t position) override {
        linear_.keep(position);
        secondary_linear_.keep(position);
    }

protected:
    CommandBuffer build(uint32_t seq, uint32_t pos) override {
        return m_.gb.build_forward_cached(m_.engine, m_.model_config, m_.arch, "input_tokens", 1, seq, prefix_, pos,
                                          max_seq_len_);
    }

    void build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest,
                     CommandBuffer& head) override {
        const KVCacheParams params{prefix_, pos, max_seq_len_};
        on_secondary([&](Engine& second) {
            rest = m_.secondary_gb->build_span_layers(second, m_.model_config, m_.arch, m_.split_boundary,
                                                       m_.arch.num_layers, 1, seq, params);
        });
        first = m_.gb.build_span_input(m_.engine, m_.arch, "input_tokens", 1, seq);
        first.append(m_.gb.build_span_layers(m_.engine, m_.model_config, m_.arch, 0, m_.split_boundary, 1, seq,
                                             params));
        head = m_.gb.build_head_only(m_.model_config, m_.arch, seq);
    }

private:
    // Las filas del paso más largo: las que caben en el scratch del grafo de ese motor.
    static uint32_t scratch_rows(Engine& engine) {
        const TensorInfo* normed = engine.tensors().get("_s.normed");
        if (!normed || normed->shape.size() < 2) throw std::runtime_error("sin scratch del grafo para el QSA");
        // Su forma sigue al paso en curso; su tamaño es el de la reserva.
        return uint32_t(normed->size_bytes / dtype_size(normed->dtype, normed->shape.back()));
    }

    // Las capas de atención de [first, end); las lineales no llevan caché.
    bool reserve(KVCache& cache, Engine& owner, uint32_t first, uint32_t end) {
        const uint32_t kv_heads = m_.model_config.num_key_value_heads(), head_dim = m_.model_config.head_dim();
        std::vector<KvLayer> layers = KVCache::uniform(m_.arch.num_layers, kv_heads, head_dim, max_seq_len_,
                                                       kv_format_for(kv_heads, head_dim, requested_kv_format()));
        for (uint32_t l = 0; l < m_.arch.num_layers; ++l) layers[l].hosted = l >= first && l < end && !m_.arch.is_linear(l);
        if (!cache.allocate(std::move(layers), max_seq_len_)) return false;
        cache.register_tensors(owner, prefix_);
        return true;
    }

    KVCache kv_cache_, secondary_cache_;
    // El estado de las capas lineales, que no llevan caché; con reparto, el de la segunda GPU vive allí.
    LinearState linear_, secondary_linear_;
    // El indexador QSA del Qwen4, por GPU como la caché.
    QsaState qsa_, secondary_qsa_;
};

}  // namespace

std::unique_ptr<SessionState> make_plain_session_state(const SessionModel& model) {
    return std::make_unique<PlainSessionState>(model);
}

}  // namespace helios
