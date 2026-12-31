// El estado de una sesión de Muse Glimmer (ver session_state.hpp): la K/V de cada capa en el motor donde está la
// capa. El paso lo da GlimmerModel, que es del modelo y comparten las sesiones; el decode con grafo CUDA y el reparto
// entre dos GPU son los de GraphSessionState.
//
// Las capas de ventana guardan un anillo (GlimmerShape::kv_layers). Se puede volver a un puesto mientras el anillo
// conserve la ventana que mira ese puesto; más atrás hay que releer la conversación.
//
// Con el borrador (glimmer_draft.hpp), un token sale de un paso de 16: él y los 15 que se proponen detrás (de 8 si viene
// acertando poco), que dejan los logits de todos los puestos. El muestreo es el de siempre, puesto a puesto; mientras lo que elige coincida con lo
// propuesto, los tokens siguientes no calculan nada, y en cuanto se aparta se vuelve ahí con otra propuesta. Lo escrito
// de más en la K/V lo pisa el paso siguiente.

#include "session_state.hpp"

#include "glimmer_draft.hpp"
#include "glimmer_model.hpp"
#include "inference_session_internal.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace helios {
namespace {

class GlimmerSessionState final : public GraphSessionState {
public:
    explicit GlimmerSessionState(const SessionModel& model) : GraphSessionState(model), model_(*model.glimmer), draft_(model.draft) {}

    bool allocate(const Init& init, std::string* error) override {
        prefix_ = init.prefix;
        max_seq_len_ = init.max_seq_len;
        const uint32_t layers = model_.shape().layers, cut = m_.split ? m_.split_boundary : layers;
        bool ok = reserve(cache_, m_.engine, 0, cut);
        if (ok && m_.split) on_secondary([&](Engine& second) { ok = reserve(secondary_cache_, second, cut, layers); });
        if (!ok) *error = "no pude reservar la K/V de Glimmer";
        if (ok && draft_) {
            draft_->open_session(prefix_);
            proposed_.resize(draft_->shape().block - 1);
        }
        return ok;
    }

    void release() override {
        if (draft_) draft_->close_session(prefix_);
        for (uint32_t l = 0; l < model_.shape().layers; ++l) {
            KVCache::remove_tensors(m_.split && l >= m_.split_boundary ? *m_.secondary_engine : m_.engine, prefix_, l);
        }
    }

    // La posición la lleva la caché de la GPU principal; las capas de ventana son iguales en las dos.
    uint32_t position() const override { return cache_.position(); }
    void advance(uint32_t n) override {
        cache_.advance(n);
        if (draft_) draft_->trim(prefix_, position());
    }
    bool can_rewind(uint32_t p) const override { return p == 0 || cache_.can_rewind_to(p); }
    std::optional<uint32_t> rewind(uint32_t p) override {
        if (p == 0) reset();
        else if (!cache_.rewind_to(p)) return std::nullopt;
        forget_ahead();
        return p;
    }
    void reset() override {
        cache_.reset();
        forget_ahead();
    }

    void step(uint32_t pos, int32_t token) override {
        const uint32_t row = pos - ahead_from_;
        if (row > 0 && row < ahead_rows_ && proposed_[row - 1] == token) {
            row_ = row;
            ++stats_.ahead;
            return;
        }
        if (!draft_) return decode(pos);
        if (ahead_rows_ > 0) yield_ += 0.2f * (float(row_ + 1) - yield_);
        const uint32_t block = draft_->shape().block, rows = yield_ < kFewYield ? std::min(kFewRows, block) : block;
        draft_->flush();
        if (pos + block > max_seq_len_) {   // al final del contexto ya no cabe un bloque
            ahead_rows_ = row_ = 0;
            decode(pos);
            draft_->captured(prefix_, pos, 1);
            return;
        }
        draft_->propose(prefix_, pos, token, proposed_.data());
        TensorInfo& input = m_.engine.tensors().at("input_tokens");
        input.shape = {1, rows};
        if (cudaMemcpy(static_cast<int32_t*>(input.ptr) + 1, proposed_.data(), proposed_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("Glimmer: no pude escribir las propuestas");
        prefill(pos, rows);
        ahead_from_ = pos;
        ahead_rows_ = rows;
        row_ = 0;
        ++stats_.rounds;
    }
    void prefill(uint32_t pos, uint32_t n) override {
        if (draft_) draft_->flush();
        GraphSessionState::prefill(pos, n);
        if (!draft_) return;
        draft_->captured(prefix_, pos, n);
        row_ = std::min(n, draft_->shape().block) - 1;   // la cabeza da los de las últimas filas
    }
    // Los búferes son de todas las sesiones: entre turnos los puede haber pisado otra.
    void invalidate_graphs() override {
        GraphSessionState::invalidate_graphs();
        ahead_rows_ = 0;
        yield_ = kFewYield;
    }

    TensorInfo* logits() override {
        const TensorInfo& all = m_.engine.tensors().at(GlimmerModel::kLogits);
        row_logits_ = all;
        row_logits_.ptr = static_cast<uint16_t*>(all.ptr) + size_t(row_) * all.shape[1];
        row_logits_.shape = {1, all.shape[1]};
        return &row_logits_;
    }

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
    void forget_ahead() {
        ahead_rows_ = 0;
        if (draft_) draft_->trim(prefix_, position());
    }
    GlimmerModel::Cache cache() const { return {prefix_, max_seq_len_}; }

    // Comprobar 8 cuesta un 10 % menos que 16, y con pocos aciertos salen los mismos tokens (en 4070 Ti + 2080 Ti, prosa: 1,65 por
    // paso con los dos; código: 4,9 y 6,4). Se decide con la media reciente de tokens por paso, que empieza de cero en cada turno.
    static constexpr uint32_t kFewRows = 8;
    static constexpr float kFewYield = 3.5f;

    const GlimmerModel& model_;
    KVCache cache_, secondary_cache_;

    GlimmerDraft* draft_;
    std::vector<int32_t> proposed_;                // los que siguen al token de ahead_from_
    uint32_t ahead_from_ = 0, ahead_rows_ = 0;     // el último paso de varios tokens, mientras valga
    uint32_t row_ = 0;                             // la fila de los logits que toca muestrear
    float yield_ = kFewYield;                      // media de tokens por paso
    TensorInfo row_logits_;
};

}  // namespace

std::unique_ptr<SessionState> make_glimmer_session_state(const SessionModel& model) {
    return std::make_unique<GlimmerSessionState>(model);
}

}  // namespace helios
