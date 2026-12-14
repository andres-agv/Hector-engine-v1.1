// InferenceSession: la API pública de una sesión (inference_session.hpp). El reparto del
// resto, por responsabilidad, está en inference_session_internal.hpp.

#include "inference_session_internal.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_fp16.h>

namespace helios {

const char* InferenceSession::finish_reason_name(FinishReason r) {
    switch (r) {
        case FinishReason::Eos:       return "eos";
        case FinishReason::MaxTokens: return "max_tokens";
        case FinishReason::Stop:      return "stop";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::ContextFull: return "context_full";
    }
    return "stop";
}

InferenceSession::InferenceSession() = default;
InferenceSession::~InferenceSession() = default;

const InferenceSession::ModelInfo& InferenceSession::info() const {
    return impl_->info;
}
uint32_t InferenceSession::cache_position() const {
    return impl_->published_position.load(std::memory_order_relaxed);
}
uint64_t InferenceSession::expert_ram_reads() const {
    const auto& M = impl_->M;
    return (M.expert_cache ? M.expert_cache->misses() : 0) +
           (M.secondary_expert_cache ? M.secondary_expert_cache->misses() : 0);
}

void InferenceSession::reset() {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    impl_->invalidate_graphs();
    impl_->clear();
    impl_->sampler.clear_context();
}

std::vector<int32_t> InferenceSession::argmax_each(const std::vector<int32_t>& ids, uint32_t from,
                                                   const std::function<void(uint32_t, const std::vector<float>&)>& on_logits,
                                                   std::vector<int32_t>* mtp) {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    auto& s = *impl_;
    s.invalidate_graphs();
    s.state->retry_graphs();
    s.clear();
    s.sampler.clear_context();
    s.sample_config = SamplingConfig::greedy();
    std::vector<int32_t> out;
    out.reserve(ids.size());
    std::vector<half> bits;
    std::vector<float> row;
    if (mtp) mtp->clear();
    const auto propose = [&](size_t i) {
        // Tras el token i, el MTP con el i+1; su propuesta es la del i+2.
        if (!mtp || i + 1 >= ids.size()) return;
        if (!s.state->mtp_step(s.position() - 1, ids[i + 1])) { mtp = nullptr; return; }
        mtp->push_back(s.sampler.sample((const half*)s.state->logits()->ptr, s.model_config.vocab_size(),
                                        s.sample_config, s.M.engine_config.stream));
    };
    for (size_t i = 0; i < ids.size(); ++i) {
        out.push_back(s.forward_one(ids[i], s.M.engine_config.stream));
        if (!on_logits || i < from) { propose(i); continue; }
        s.sync_all();
        const TensorInfo* logits = s.state->logits();
        const size_t vocab = logits->shape.back();
        row.resize(vocab);
        bool copied;
        if (logits->dtype == dtype::FP32()) {
            copied = cudaMemcpy(row.data(), logits->ptr, vocab * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        } else {
            bits.resize(vocab);
            copied = cudaMemcpy(bits.data(), logits->ptr, vocab * sizeof(half), cudaMemcpyDeviceToHost) == cudaSuccess;
            for (size_t v = 0; copied && v < vocab; ++v) row[v] = __half2float(bits[v]);
        }
        if (!copied) throw std::runtime_error("argmax_each: no pude bajar los logits");
        on_logits(uint32_t(i), row);
        propose(i);
    }
    s.sync_all();
    return out;
}

bool InferenceSession::borrows_rings() const {
    return impl_->state->borrows_rings();
}

bool InferenceSession::save_rings() {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    return impl_->state->save_rings();
}

bool InferenceSession::restore_rings() {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    return impl_->state->restore_rings();
}

bool InferenceSession::attach(std::shared_ptr<Model> model, std::string* error,
                              uint32_t max_seq_len, InferenceSession* ring_owner) {
    if (!model) { *error = "modelo nulo"; return false; }
    try {
        impl_ = std::make_unique<Impl>(std::move(model));
        auto& s = *impl_;
        auto& M = s.M;
        std::lock_guard<std::timed_mutex> lock(M.en_uso);

        // Prefijo propio. La primera sesion conserva "_kv" para que la ruta ya
        // certificada registre exactamente los mismos nombres que antes.
        //
        // HELIOS_KV_PREFIJO_FIJO es un GRIFO DE SABOTAJE, no una opcion: obliga
        // a todas las sesiones a compartir prefijo, que es exactamente el fallo
        // que este diseno evita. Existe para que la bateria de aislamiento
        // pueda verse fallar — una prueba que solo se ha visto pasar no
        // demuestra nada. Mismo espiritu que HELIOS_SEED: entra por el entorno
        // y no cambia nada si nadie la pone.
        const char* fijo = getenv("HELIOS_KV_PREFIJO_FIJO");
        s.kv_prefix = (fijo && *fijo)
            ? "_kv"
            : (M.sesiones == 0 ? "_kv" : "_kv_s" + std::to_string(M.sesiones));
        M.sesiones++;

        s.kv_config.max_seq_len = max_seq_len ? std::min(max_seq_len, M.max_seq_len)
                                              : M.max_seq_len;
        // El estado de la familia del modelo: KV con anillos (Gemma 4) o KV normal y capas
        // lineales (los demás). Es lo único que la sesión elige según el modelo.
        const SessionModel view = s.session_model();
        s.state = M.inkling ? make_inkling2_session_state(view)
                : s.is_gemma4 ? make_gemma4_session_state(view) : make_plain_session_state(view);
        SessionState::Init init;
        init.prefix = s.kv_prefix;
        init.max_seq_len = s.kv_config.max_seq_len;
        init.ring_owner = ring_owner ? ring_owner->impl_->state.get() : nullptr;
        if (!s.state->allocate(init, error)) return false;

        // Muestreador PROPIO: las penalizaciones son historia de ESTA
        // conversacion. Compartirlo haria que lo dicho en una sesion frenara
        // las palabras de la otra.
        s.sampler.set_penalty_window(M.penalty_window);
        s.sampler.set_banned_tokens(M.prompt_only_tokens);
        if (M.seed) s.sampler.set_seed(static_cast<uint64_t>(M.seed));
        s.sample_config = s.build_sampling(M.base_temperature);
        s.info.max_seq_len = s.kv_config.max_seq_len;
        return true;
    } catch (const std::exception& e) {
        *error = e.what();
        return false;
    }
}

bool InferenceSession::load(const Config& config, std::string* error) {
    auto m = Model::load(config, error);
    return m && attach(std::move(m), error);
}

const std::string& InferenceSession::kv_namespace() const {
    return impl_->kv_prefix;
}

}  // namespace helios
