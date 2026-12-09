// El estado de una sesión de Inkling 2 (ver session_state.hpp): su caché K/V y los estados de
// las convoluciones de cada capa efectiva, con el prefijo de la sesión. El paso lo da
// Inkling2Model, que es del modelo y comparten todas las sesiones (los turnos van en serie).
//
// Las convoluciones son un estado recurrente: no se deshacen. Viven en un bloque contiguo
// (LinearState::allocate_raw) para poder copiarlo a RAM y rebobinar a la copia más cercana por
// debajo, igual que las capas lineales de Qwen3.5. La caché K/V se rebobina moviendo la posición.

#include "session_state.hpp"

#include "inkling2_model.hpp"
#include "linear_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace helios {
namespace {

class Inkling2SessionState final : public SessionState {
public:
    explicit Inkling2SessionState(const SessionModel& model) : m_(model), model_(*model.inkling) {}

    bool allocate(const Init& init, std::string* error) override {
        prefix_ = Inkling2Model::state_prefix(init.prefix);
        max_seq_len_ = init.max_seq_len;
        try {
            float* block = conv_.allocate_raw(model_.state_bytes());
            model_.allocate_state(m_.engine, prefix_, max_seq_len_, block);
        } catch (const std::exception& e) {
            *error = std::string("no pude reservar la caché de Inkling 2: ") + e.what();
            return false;
        }
        return true;
    }

    void release() override {
        model_.release_state(m_.engine, prefix_);
        conv_.release(m_.engine);
    }

    uint32_t position() const override { return position_; }
    void advance(uint32_t n) override { position_ += n; }
    bool can_rewind(uint32_t p) const override { return p <= position_; }

    std::optional<uint32_t> rewind(uint32_t p) override {
        if (p >= position_) return position_;
        sync();
        const std::optional<uint32_t> restored = conv_.restore_at_or_before(p);
        if (!restored) return std::nullopt;
        position_ = *restored;
        return restored;
    }

    void reset() override {
        sync();
        conv_.reset();
        position_ = 0;
    }

    bool keeps_snapshots() const override { return true; }
    void snapshot(bool anchor) override {
        sync();
        conv_.save(position_, anchor);
    }

    void decode(uint32_t pos) override { step(pos, 1); }

    // Las tandas más largas que los búferes del paso se dan en trozos.
    void prefill(uint32_t pos, uint32_t n) override {
        const uint32_t chunk = std::max(1u, model_.max_rows());
        for (uint32_t done = 0; done < n;) {
            const uint32_t rows = std::min(chunk, n - done);
            step(pos + done, rows, done);
            done += rows;
        }
    }

    TensorInfo* logits() override { return m_.engine.tensors().get(Inkling2Model::kLogits); }
    void invalidate_graphs() override {}
    void retry_graphs() override {}
    void sync() override { m_.engine.sync(); }

private:
    // `rows` tokens desde `pos`; están en input_tokens a partir de `offset`.
    void step(uint32_t pos, uint32_t rows, uint32_t offset = 0) {
        if (pos + rows > max_seq_len_) throw std::runtime_error("Inkling 2: la conversación no cabe en la caché");
        const TensorInfo& input = m_.engine.tensors().at("input_tokens");
        // El búfer entero («@»): la vista con las filas del paso la registra step().
        const TensorInfo& tokens = m_.engine.tensors().at(std::string(Inkling2Model::kTokens) + "@");
        if (cudaMemcpy(tokens.ptr, static_cast<const int32_t*>(input.ptr) + offset, rows * sizeof(int32_t),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            throw std::runtime_error("Inkling 2: no pude copiar los tokens del paso");
        }
        model_.use_state(prefix_, max_seq_len_);
        model_.run(m_.engine, model_.step(m_.engine, Inkling2Model::kTokens, rows, pos));
    }

    SessionModel m_;
    Inkling2Model& model_;
    LinearState conv_;
    std::string prefix_;
    uint32_t max_seq_len_ = 0, position_ = 0;
};

}  // namespace

std::unique_ptr<SessionState> make_inkling2_session_state(const SessionModel& model) {
    return std::make_unique<Inkling2SessionState>(model);
}

}  // namespace helios
