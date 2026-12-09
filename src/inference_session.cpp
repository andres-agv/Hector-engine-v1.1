// InferenceSession: la API pública de una sesión (inference_session.hpp). El reparto del
// resto, por responsabilidad, está en inference_session_internal.hpp.

#include "inference_session_internal.hpp"

#include <cstdlib>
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
    impl_->decode_cb_built = false;
    impl_->clear();
    impl_->sampler.clear_context();
}

std::vector<int32_t> InferenceSession::argmax_each(const std::vector<int32_t>& ids) {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    auto& s = *impl_;
    s.invalidate_graphs();
    s.decode_cb_built = false;
    s.graph_unavailable = false;
    s.clear();
    s.sampler.clear_context();
    s.sample_config = SamplingConfig::greedy();
    std::vector<int32_t> out;
    out.reserve(ids.size());
    for (int32_t t : ids) out.push_back(s.forward_one(t, s.M.engine_config.stream));
    s.sync_all();
    return out;
}

bool InferenceSession::borrows_rings() const {
    return impl_->is_gemma4 && impl_->gemma_kv_cache.borrows_rings();
}

bool InferenceSession::save_rings() {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    auto& s = *impl_;
    if (s.M.split) {
        s.M.secondary_engine->activate();
        const bool saved = cudaDeviceSynchronize() == cudaSuccess &&
                           s.secondary_kv_cache.save_rings(s.secondary_saved_rings);
        s.engine->activate();
        if (!saved) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess &&
           s.gemma_kv_cache.save_rings(s.saved_rings);
}

bool InferenceSession::restore_rings() {
    std::lock_guard<std::timed_mutex> lock(impl_->M.en_uso);
    auto& s = *impl_;
    if (s.M.split) {
        s.M.secondary_engine->activate();
        const bool restored = cudaDeviceSynchronize() == cudaSuccess &&
                              s.secondary_kv_cache.restore_rings(s.secondary_saved_rings);
        s.engine->activate();
        if (!restored) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess &&
           s.gemma_kv_cache.restore_rings(s.saved_rings);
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

        // Con capas lineales (Qwen3.5) la caché es solo de las capas de atención. Con el
        // modelo repartido, la de cada capa vive en la GPU de esa capa.
        const uint32_t boundary = M.split ? M.split_boundary : s.arch.num_layers;
        std::vector<uint32_t> cached_layers, secondary_cached_layers;
        for (uint32_t l = 0; l < s.arch.num_layers; ++l) {
            if (!s.arch.is_linear(l)) (l < boundary ? cached_layers : secondary_cached_layers).push_back(l);
        }
        s.kv_config.num_layers = static_cast<uint32_t>(cached_layers.size());
        s.kv_config.num_kv_heads = M.model_config.num_key_value_heads();
        s.kv_config.head_dim = M.model_config.head_dim();
        s.kv_config.max_batch_size = 1;
        s.kv_config.max_seq_len = max_seq_len ? std::min(max_seq_len, M.max_seq_len)
                                              : M.max_seq_len;

        if (s.is_gemma4) {
            // La tanda más grande que esta sesión va a empujar de una vez: es lo que
            // decide el anillo de las capas deslizantes. La misma que dimensionó la
            // memoria de trabajo del modelo; más sitio no se puede llegar a usar.
            const uint32_t tanda = max_prefill_tanda(s.loader, true);
            if (!s.gemma_kv_cache.allocate(s.loader.gemma4_config(),
                                           M.model_config.num_key_value_heads(),
                                           1, s.kv_config.max_seq_len, tanda,
                                           ring_owner ? &ring_owner->impl_->gemma_kv_cache
                                                      : nullptr,
                                           0, M.split ? M.split_boundary
                                                      : std::numeric_limits<uint32_t>::max())) {
                *error = "no pude reservar el KV heterogeneo de Gemma 4";
                return false;
            }
            s.gemma_kv_cache.register_tensors(*s.engine, s.kv_prefix);
            if (M.split) {
                M.secondary_engine->activate();
                const bool allocated = s.secondary_kv_cache.allocate(
                    s.loader.gemma4_config(), M.model_config.num_key_value_heads(),
                    1, s.kv_config.max_seq_len, tanda,
                    ring_owner ? &ring_owner->impl_->secondary_kv_cache : nullptr,
                    M.split_boundary, s.arch.num_layers);
                if (allocated) s.secondary_kv_cache.register_tensors(*M.secondary_engine, s.kv_prefix);
                s.engine->activate();
                if (!allocated) {
                    *error = "no pude reservar el KV de la segunda GPU";
                    return false;
                }
            }
        } else {
            // Nombres y forma EXACTOS del oraculo: el grafo los busca por
            // "<prefijo>.layerN.k" y con esta disposicion concreta.
            const auto reserve = [&](KVCache& cache, Engine& owner, const std::vector<uint32_t>& layers) {
                KVCacheConfig c = s.kv_config;
                c.num_layers = static_cast<uint32_t>(layers.size());
                if (!cache.allocate(c)) return false;
                for (uint32_t slot = 0; slot < c.num_layers; slot++) {
                    TensorInfo k_info;
                    k_info.ptr = cache.k_cache(slot);
                    k_info.shape = {c.max_batch_size, c.max_seq_len, c.num_kv_heads, c.head_dim};
                    k_info.dtype = dtype::FP16();
                    k_info.size_bytes = (size_t)c.max_batch_size * c.max_seq_len *
                                        c.num_kv_heads * c.head_dim * sizeof(half);
                    k_info.owns_memory = false;
                    TensorInfo v_info = k_info;
                    v_info.ptr = cache.v_cache(slot);
                    const std::string base = s.kv_prefix + ".layer" + std::to_string(layers[slot]);
                    owner.tensors().register_tensor(base + ".k", k_info);
                    owner.tensors().register_tensor(base + ".v", v_info);
                }
                return true;
            };
            // La posición de la sesión la lleva la caché de la principal.
            if (!reserve(s.kv_cache, *s.engine, cached_layers)) {
                *error = "no pude reservar el KV";
                return false;
            }
            s.linear.allocate(*s.engine, s.kv_prefix, s.arch, 0, boundary);
            if (M.split) {
                M.secondary_engine->activate();
                const bool reserved = secondary_cached_layers.empty() ||
                    reserve(s.secondary_plain_cache, *M.secondary_engine, secondary_cached_layers);
                if (reserved) s.secondary_linear.allocate(*M.secondary_engine, s.kv_prefix, s.arch, boundary, s.arch.num_layers);
                s.engine->activate();
                if (!reserved) {
                    *error = "no pude reservar el KV de la segunda GPU";
                    return false;
                }
            }
        }

        // Muestreador PROPIO: las penalizaciones son historia de ESTA
        // conversacion. Compartirlo haria que lo dicho en una sesion frenara
        // las palabras de la otra.
        s.sampler.set_penalty_window(M.penalty_window);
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
