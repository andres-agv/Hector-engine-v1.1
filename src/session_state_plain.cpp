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
        std::vector<uint32_t> cached, secondary_cached;
        for (uint32_t l = 0; l < m_.arch.num_layers; ++l) {
            if (!m_.arch.is_linear(l)) (l < boundary ? cached : secondary_cached).push_back(l);
        }
        // La capa MTP lleva su KV en la principal (repartido, el MTP no va: ver mtp_step).
        if (m_.arch.has_mtp()) cached.push_back(m_.arch.mtp_layer);
        // La posición de la sesión la lleva la caché de la principal.
        if (!reserve(kv_cache_, m_.engine, cached)) {
            *error = "no pude reservar el KV";
            return false;
        }
        linear_.allocate(m_.engine, prefix_, m_.arch, 0, boundary);
        qsa_.allocate(m_.engine, prefix_, m_.arch, max_seq_len_, scratch_rows(m_.engine), 0, boundary);
        if (m_.split) {
            bool reserved = true;
            on_secondary([&](Engine& second) {
                reserved = secondary_cached.empty() || reserve(secondary_cache_, second, secondary_cached);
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
        for (uint32_t l = 0; l < m_.arch.num_layers + (m_.arch.has_mtp() ? 1 : 0); ++l) {
            Engine& owner = m_.split && l >= m_.split_boundary && l < m_.arch.num_layers ? *m_.secondary_engine
                                                                                         : m_.engine;
            const std::string base = prefix_ + ".layer" + std::to_string(l);
            owner.tensors().remove(base + ".k");
            owner.tensors().remove(base + ".v");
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

    bool mtp_step(uint32_t pos, int32_t next) override {
        if (!m_.arch.has_mtp() || m_.split) return false;
        TensorInfo* tokens = m_.engine.tensors().get("_s.mtp_tokens");
        if (!tokens || cudaMemcpy(tokens->ptr, &next, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        // El paso del MTP va sin grafo CUDA: es otro mando que el del decode del modelo.
        m_.engine.execute(m_.gb.build_mtp(m_.engine, m_.model_config, m_.arch, prefix_, pos, max_seq_len_));
        return true;
    }

    void snapshot(bool anchor) override {
        if (!linear_.active()) return;
        sync();
        linear_.save(position(), anchor);
        if (secondary_linear_.active()) on_secondary([&](Engine&) { secondary_linear_.save(position(), anchor); });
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

    // Nombres y forma EXACTOS del oráculo: el grafo los busca por "<prefijo>.layerN.k" y con
    // esta disposición concreta.
    bool reserve(KVCache& cache, Engine& owner, const std::vector<uint32_t>& layers) {
        KVCacheConfig c;
        c.num_layers = static_cast<uint32_t>(layers.size());
        c.num_kv_heads = m_.model_config.num_key_value_heads();
        c.head_dim = m_.model_config.head_dim();
        c.max_batch_size = 1;
        c.max_seq_len = max_seq_len_;
        if (!cache.allocate(c)) return false;
        for (uint32_t slot = 0; slot < c.num_layers; slot++) {
            TensorInfo k_info;
            k_info.ptr = cache.k_cache(slot);
            k_info.shape = {c.max_batch_size, c.max_seq_len, c.num_kv_heads, c.head_dim};
            k_info.dtype = dtype::FP16();
            k_info.size_bytes = (size_t)c.max_batch_size * c.max_seq_len * c.num_kv_heads * c.head_dim * sizeof(half);
            k_info.owns_memory = false;
            TensorInfo v_info = k_info;
            v_info.ptr = cache.v_cache(slot);
            const std::string base = prefix_ + ".layer" + std::to_string(layers[slot]);
            owner.tensors().register_tensor(base + ".k", k_info);
            owner.tensors().register_tensor(base + ".v", v_info);
        }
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
