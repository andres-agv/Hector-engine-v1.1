// El estado de una sesión de Gemma 4: KV con anillos en las capas deslizantes, que la sesión
// auxiliar puede tomar prestados de la principal. Ver session_state.hpp.

#include "session_state.hpp"

#include "gemma4_kv_cache.hpp"

#include <limits>
#include <vector>

#include <cuda_runtime.h>

namespace helios {
namespace {

class Gemma4SessionState final : public GraphSessionState {
public:
    using GraphSessionState::GraphSessionState;

    bool allocate(const Init& init, std::string* error) override {
        prefix_ = init.prefix;
        max_seq_len_ = init.max_seq_len;
        auto* owner = dynamic_cast<Gemma4SessionState*>(init.ring_owner);
        const Gemma4Config& gemma = m_.loader.gemma4_config();
        const uint32_t heads = m_.model_config.num_key_value_heads();
        // El anillo de las capas deslizantes guarda ventana + la tanda más grande que esta sesión
        // va a empujar de una vez: la misma que dimensionó la memoria de trabajo del modelo.
        if (!cache_.allocate(gemma, heads, 1, max_seq_len_, m_.max_prefill, owner ? &owner->cache_ : nullptr, 0,
                             m_.split ? m_.split_boundary : std::numeric_limits<uint32_t>::max())) {
            *error = "no pude reservar el KV heterogeneo de Gemma 4";
            return false;
        }
        cache_.register_tensors(m_.engine, prefix_);
        if (m_.split) {
            bool allocated = false;
            on_secondary([&](Engine& second) {
                allocated = secondary_cache_.allocate(gemma, heads, 1, max_seq_len_, m_.max_prefill,
                                                      owner ? &owner->secondary_cache_ : nullptr, m_.split_boundary,
                                                      m_.arch.num_layers);
                if (allocated) secondary_cache_.register_tensors(second, prefix_);
            });
            if (!allocated) {
                *error = "no pude reservar el KV de la segunda GPU";
                return false;
            }
        }
        return true;
    }

    void release() override {
        for (uint32_t l = 0; l < m_.arch.num_layers; ++l) {
            Engine& owner = m_.split && l >= m_.split_boundary ? *m_.secondary_engine : m_.engine;
            const std::string base = prefix_ + ".layer" + std::to_string(l);
            owner.tensors().remove(base + ".k");
            owner.tensors().remove(base + ".v");
        }
    }

    uint32_t position() const override { return cache_.position(); }
    void advance(uint32_t n) override { cache_.advance(n); }
    bool can_rewind(uint32_t p) const override { return p <= position() && cache_.can_rewind_to(p); }

    std::optional<uint32_t> rewind(uint32_t p) override {
        // Si el anillo ya ha pisado la ventana que hace falta, no se puede volver.
        if (!cache_.rewind_to(p)) return std::nullopt;
        return p;
    }

    void reset() override { cache_.reset(); }

    bool borrows_rings() const override { return cache_.borrows_rings(); }

    bool save_rings() override {
        if (m_.split) {
            bool saved = false;
            on_secondary([&](Engine&) {
                saved = cudaDeviceSynchronize() == cudaSuccess && secondary_cache_.save_rings(secondary_saved_);
            });
            if (!saved) return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess && cache_.save_rings(saved_);
    }

    bool restore_rings() override {
        if (m_.split) {
            bool restored = false;
            on_secondary([&](Engine&) {
                restored = cudaDeviceSynchronize() == cudaSuccess && secondary_cache_.restore_rings(secondary_saved_);
            });
            if (!restored) return false;
        }
        return cudaDeviceSynchronize() == cudaSuccess && cache_.restore_rings(saved_);
    }

protected:
    void before_step(uint32_t pos, uint32_t n) override { cache_.note_write_end(pos + n); }

    CommandBuffer build(uint32_t seq, uint32_t pos) override {
        const KVCacheParams params{prefix_, pos, max_seq_len_};
        return m_.gb.gemma4().build_forward_cached(m_.engine, m_.model_config, m_.loader.gemma4_config(), m_.arch,
                                                 "input_tokens", 1, seq, params);
    }

    void build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest,
                     CommandBuffer& head) override {
        const KVCacheParams params{prefix_, pos, max_seq_len_};
        const Gemma4Config& gemma = m_.loader.gemma4_config();
        on_secondary([&](Engine& second) {
            rest = m_.secondary_gb->gemma4().build_layers_cached(second, m_.model_config, gemma, m_.arch,
                                                                m_.split_boundary, m_.arch.num_layers, 1, seq, params);
        });
        first = m_.gb.gemma4().build_input(m_.engine, m_.model_config, gemma, m_.arch, "input_tokens", 1, seq);
        first.append(m_.gb.gemma4().build_layers_cached(m_.engine, m_.model_config, gemma, m_.arch, 0,
                                                      m_.split_boundary, 1, seq, params));
        head = m_.gb.gemma4().build_head(m_.model_config, gemma, m_.arch, seq);
    }

private:
    Gemma4KVCache cache_, secondary_cache_;
    std::vector<char> saved_, secondary_saved_;
};

}  // namespace

std::unique_ptr<SessionState> make_gemma4_session_state(const SessionModel& model) {
    return std::make_unique<Gemma4SessionState>(model);
}

}  // namespace helios
