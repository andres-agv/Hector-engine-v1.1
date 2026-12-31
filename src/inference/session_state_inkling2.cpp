// El estado de una sesión de Inkling 2 (ver session_state.hpp): su caché K/V y los estados de
// las convoluciones de cada capa efectiva, con el prefijo de la sesión. El paso lo da
// Inkling2Model, que es del modelo y comparten todas las sesiones (los turnos van en serie).
//
// Las convoluciones son un estado recurrente: no se deshacen. Viven en un bloque contiguo
// (LinearState::allocate_raw) para poder copiarlo a RAM y rebobinar a la copia más cercana por
// debajo, igual que las capas lineales de Qwen3.5. La caché K/V se rebobina moviendo la posición.
//
// Las capas locales guardan un anillo (inkling2_model.hpp): una copia solo sirve si su ventana sigue
// en él o si se guardó con ella. Las anclas, que es adonde vuelve el turno siguiente (la marca de
// razonamiento del anterior puede quedar miles de tokens atrás), la guardan en RAM; las de paso, no.
// `intact_` es la posición más baja cuyo K/V local sigue en el anillo.

#include "session_state.hpp"

#include "inkling2_model.hpp"
#include "linear_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <deque>
#include <iostream>
#include <memory>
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
        windows_.clear();
    }

    uint32_t position() const override { return position_; }
    // Lo escrito, también por el adaptador de visión, pasa por aquí: pisa en el anillo lo de hace un
    // anillo entero.
    void advance(uint32_t n) override {
        position_ += n;
        if (const uint32_t ring = model_.ring(max_seq_len_); ring && position_ > ring) intact_ = std::max(intact_, position_ - ring);
    }
    bool can_rewind(uint32_t p) const override { return p <= position_; }

    std::optional<uint32_t> rewind(uint32_t p) override {
        if (p >= position_) return position_;
        sync();
        // La copia más reciente por debajo de p cuya ventana local se puede recuperar.
        while (!windows_.empty() && windows_.back().position > p) windows_.pop_back();
        for (;;) {
            const std::optional<uint32_t> restored = conv_.restore_at_or_before(p);
            if (!restored) return std::nullopt;
            const uint32_t q = *restored;
            const uint32_t needed = q > model_.shape().window ? q - model_.shape().window : 0;
            if (needed >= intact_) {
                position_ = q;
                return restored;
            }
            if (!windows_.empty() && windows_.back().position == q) {
                model_.restore_ring(m_.engine, prefix_, max_seq_len_, q, windows_.back().bytes.get());
                std::cerr << "[sesión] Inkling 2: ventana local de " << q << " recuperada de su copia" << std::endl;
                intact_ = needed;
                position_ = q;
                return restored;
            }
            if (q == 0) return std::nullopt;
            p = q - 1;   // esta copia ya no sirve: la anterior
        }
    }

    void reset() override {
        sync();
        conv_.reset();
        windows_.clear();
        position_ = 0;
        intact_ = 0;
    }

    bool keeps_snapshots() const override { return true; }
    void snapshot(bool anchor) override {
        sync();
        conv_.save(position_, anchor);
        if (!anchor || !model_.ring(max_seq_len_)) return;
        // La misma posición: la misma ventana (rebobinar por debajo ya habría quitado la copia).
        if (!windows_.empty() && windows_.back().position == position_) return;
        while (!windows_.empty() && windows_.back().position > position_) windows_.pop_back();
        std::unique_ptr<char[]> bytes;
        if (windows_.size() >= kMaxWindows) {
            bytes = std::move(windows_.front().bytes);
            windows_.pop_front();
        } else {
            bytes.reset(new char[model_.ring_window_bytes()]);
        }
        model_.save_ring(m_.engine, prefix_, max_seq_len_, position_, bytes.get());
        windows_.push_back({position_, std::move(bytes)});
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
        // En el stream del motor: queda en cola delante de las capas del paso, sin parar el
        // hilo a esperarla. Quien llena input_tokens lo hace con una copia que ya ha terminado.
        if (cudaMemcpyAsync(tokens.ptr, static_cast<const int32_t*>(input.ptr) + offset, rows * sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, m_.engine.config().stream) != cudaSuccess) {
            throw std::runtime_error("Inkling 2: no pude copiar los tokens del paso");
        }
        model_.use_state(prefix_, max_seq_len_);
        model_.run(m_.engine, model_.step(m_.engine, Inkling2Model::kTokens, rows, pos));
    }

    // La ventana local de las últimas anclas: 160 MiB cada una en el Inkling 2 Mini (40 capas locales
    // efectivas × 1024 posiciones × K y V). Bastan las del turno anterior.
    static constexpr size_t kMaxWindows = 4;
    struct Window { uint32_t position; std::unique_ptr<char[]> bytes; };

    SessionModel m_;
    Inkling2Model& model_;
    LinearState conv_;
    std::deque<Window> windows_;
    std::string prefix_;
    uint32_t max_seq_len_ = 0, position_ = 0, intact_ = 0;
};

}  // namespace

std::unique_ptr<SessionState> make_inkling2_session_state(const SessionModel& model) {
    return std::make_unique<Inkling2SessionState>(model);
}

}  // namespace helios
