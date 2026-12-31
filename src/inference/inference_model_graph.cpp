// La carga de los modelos que van por el GraphBuilder (model_family.hpp): Gemma 4 y los demás
// (Qwen3, Qwen3.5/3.6, Qwen4, MiniCPM5). Comparten el plan de memoria, que puede repartir las capas
// entre dos GPU o dejar expertos en RAM, y lo que se monta tras cargar los pesos.

#include "model_family.hpp"
#include "auto_window.hpp"
#include "expert_memory.hpp"
#include "kv_format.hpp"
#include "gemma4_validator.hpp"
#include "qsa_state.hpp"
#include "qwen35_vision_adapter.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include <cuda_fp16.h>

namespace helios {
namespace {

// La tanda con la que se planifica: siempre la del texto, también en los Gemma cuya torre empuja la
// imagen de una vez (max_prefill_tanda daría kMultimodalPrefill en el E2B y el E4B).
constexpr uint32_t kPlanTanda = kPrefillChunk;

class GraphFamily : public ModelFamily {
public:
    // Ventana automática. Si con la mínima el modelo cabe entero en una tarjeta, la
    // ventana se elige más abajo, con los pesos ya cargados y la VRAM libre medida. Si
    // hay que repartirlo o tirar de caché de expertos, KV y pesos compiten por la misma
    // VRAM y el plan necesita la ventana ya: la elige choose_split_window (auto_window.hpp).
    bool plan(ModelState& s, const Model::Config& config, LoadWindow& window, std::string* error) const override {
        if (window.automatic) {
            const uint32_t limit = s.loader.config().get<uint32_t>("max_position_embeddings", 0);
            const Gemma4Placement roomy = gemma4_placement(s.loader, kVentanaMinima, kPlanTanda);
            if (roomy.fit == Gemma4Fit::Single && roomy.expert_cache_slots == 0 && !roomy.vision_dropped) {
                window.tokens = kVentanaMinima;
            } else {
                window.automatic = false;
                uint32_t cap = config.auto_max_seq_cap;
                if (limit) cap = cap ? std::min(cap, limit) : limit;
                window.tokens = choose_split_window(cap, [&](uint32_t tokens) {
                    const Gemma4Placement p = gemma4_placement(s.loader, tokens, kPlanTanda);
                    // La visión que ya no cabía con la mínima no se cuenta contra la ventana.
                    const bool blind = p.vision_dropped && !roomy.vision_dropped;
                    return WindowPlan{p.fit != Gemma4Fit::NoFit && !blind, p.expert_cache_slots};
                });
                window.tokens = std::max(window.tokens, kVentanaMinima);
                std::cerr << "[modelo] ventana automática: el modelo no cabe entero, se fija en "
                          << window.tokens << " tokens" << std::endl;
            }
        }
        s.placement = gemma4_placement(s.loader, window.tokens, kPlanTanda);
        if (s.placement.fit == Gemma4Fit::NoFit) {
            *error = "el modelo no cabe en las GPUs disponibles con un contexto de " +
                     std::to_string(window.tokens) + " tokens";
            return false;
        }
        if (s.placement.vision_dropped) {
            std::cerr << "[modelo] la visión no cabe junto al texto: se abre solo el texto" << std::endl;
        }
        return true;
    }

    // Las marcas del chat, la arquitectura, la caché de expertos y la memoria de trabajo del grafo.
    bool finish(ModelState& s, std::string* error) const override {
        s.chat = default_chat();
        read_chat_marks(s);
        if (!find_chat_tokens(s, error)) return false;
        // El grafo y sus buffers de trabajo son del MODELO: los comparten
        // todas las sesiones, y por eso los turnos van en serie.
        s.arch = detect_arch(s);
        make_expert_cache(s);
        if (!validate(s, error)) return false;
        const uint32_t scratch_tokens = max_prefill_tanda(s.loader, s.is_gemma4);
        s.engine->tensors().allocate_and_register("input_tokens", {1, scratch_tokens}, dtype::INT32());
        allocate_scratch(s, *s.engine, s.gb, scratch_tokens);
        if (s.split_active()) {
            s.secondary_engine->activate();
            allocate_scratch(s, *s.secondary_engine, s.secondary_gb, scratch_tokens);
            s.engine->activate();
            s.split = std::make_unique<Gemma4SplitForward>(*s.engine, *s.secondary_engine, split_tensor(s));
        }
        return true;
    }

protected:
    // Las marcas de chat antes de leer las del HNF, y el fin de texto si su tokenizer no lo dice.
    virtual ModelState::ChatMarks default_chat() const = 0;
    virtual int32_t fallback_eos() const = 0;
    virtual ArchDescriptor detect_arch(ModelState& s) const = 0;
    // La arquitectura con la que se hace la caché de expertos.
    virtual ArchDescriptor cache_arch_of(const ModelState& s) const { return s.arch; }
    virtual bool validate(const ModelState&, std::string*) const { return true; }
    virtual void allocate_scratch(ModelState& s, Engine& engine, GraphBuilder& gb, uint32_t tokens) const = 0;
    // El tensor que pasa de una GPU a la otra con el modelo repartido.
    virtual const char* split_tensor(const ModelState&) const { return "_s.hidden"; }

private:
    static void read_chat_marks(ModelState& s) {
        const auto mark = [&](const char* key, std::string& value) {
            value = s.model_config.get<std::string>(key, value);
        };
        mark("chat_turn_open", s.chat.turn_open);
        mark("chat_turn_close", s.chat.turn_close);
        mark("chat_think_open", s.chat.think_open);
        mark("chat_think_close", s.chat.think_close);
        mark("chat_assistant_role", s.chat.assistant_role);
        mark("chat_assistant_thinking", s.chat.assistant_thinking);
        mark("chat_assistant_no_thinking", s.chat.assistant_no_thinking);
        mark("chat_system_thinking", s.chat.system_thinking);
        mark("chat_system_no_thinking", s.chat.system_no_thinking);
        mark("chat_image", s.chat.image);
        mark("chat_audio", s.chat.audio);
        mark("chat_begin", s.chat.begin);
    }

    bool find_chat_tokens(ModelState& s, std::string* error) const {
        if (s.chat.turn_open.empty() || s.chat.turn_close.empty() || s.chat.assistant_role.empty()) {
            *error = "el HNF no trae las marcas del chat (chat_turn_open, chat_turn_close, "
                     "chat_assistant_role): hay que convertirlo de nuevo";
            return false;
        }

        auto ts = s.tokenizer->token_to_id(s.chat.turn_open);
        auto te = s.tokenizer->token_to_id(s.chat.turn_close);
        if (!ts || !te) {
            *error = "el modelo no trae tokens de turno canonicos";
            return false;
        }
        s.turn_start = *ts;
        s.turn_end = *te;
        s.eos_id = s.tokenizer->eos_token_id().value_or(fallback_eos());
        // Gemma 4 también («<|channel>» y «<channel|>»): sin sus marcas el motor no contaba su razonamiento
        // ni le aplicaba el presupuesto, y razonaba miles de tokens sin escribir nada (2026-12-20).
        if (!s.chat.think_open.empty()) s.think_open = s.tokenizer->token_to_id(s.chat.think_open);
        if (!s.chat.think_close.empty()) s.think_close = s.tokenizer->token_to_id(s.chat.think_close);
        return true;
    }

    void make_expert_cache(ModelState& s) const {
        ArchDescriptor cache_arch = cache_arch_of(s);
        if (const uint32_t slots = s.placement.expert_cache_slots; slots && cache_arch.has_moe()) {
            s.arch.moe_cache_slots = cache_arch.moe_cache_slots = std::min(slots, cache_arch.moe_experts);
            if (s.loader.expert_memory() == ExpertMemory::Disco) {
                s.loader.release_file();
                s.secondary_loader.release_file();
            }
            s.expert_cache = std::make_unique<ExpertCache>(*s.engine, cache_arch, s.arch.moe_cache_slots, &s.loader);
            if (s.split_active()) {
                s.secondary_engine->activate();
                s.secondary_expert_cache = std::make_unique<ExpertCache>(*s.secondary_engine, cache_arch, s.arch.moe_cache_slots,
                                                                         &s.secondary_loader);
                s.engine->activate();
            }
            // Con la copia completa y una sola tarjeta, los que faltan suben antes de calcular cada
            // capa (ExpertCache::set_upload_before): cada fallo cruza el PCIe una vez, por DMA, en vez
            // de leerse de la RAM dentro del kernel y subirse después. El decode pasa a CUDA Graph por
            // tramos. MiniCPM5 en una RTX 5070 Laptop (98 de 160 huecos, ~21 fallos por token): de
            // 73-75 a 95-100 tok/s, mismo texto. Sin caché (todo en VRAM) no cambia nada. Con reserva
            // o mapeo no se activa. HELIOS_SUBIDAS_SINCRONAS=1 vuelve a lo de antes, para comparar.
            const char* sincronas = getenv("HELIOS_SUBIDAS_SINCRONAS");
            const bool antes = !(sincronas && *sincronas && *sincronas != '0') && !s.secondary_expert_cache &&
                               s.expert_cache->set_upload_before(true);
            if (s.loader.expert_cpu() && !s.expert_cache->set_cpu_compute()) throw std::runtime_error("no pude pasar los expertos a la CPU");
            const size_t reserva = s.expert_cache->reserve_bytes() +
                (s.secondary_expert_cache ? s.secondary_expert_cache->reserve_bytes() : 0);
            std::cerr << "[modelo] caché de expertos: " << s.arch.moe_cache_slots << " de " << cache_arch.moe_experts
                      << " por capa en VRAM, el resto se lee de RAM" << (antes ? ", subidas antes de cada capa" : "");
            if (reserva) std::cerr << " (reserva anclada de " << reserva / (1024 * 1024) << " MB, uno de los huecos libre)";
            else std::cerr << " (" << expert_memory_name(s.loader.expert_memory()) << ")";
            std::cerr << std::endl;
        }
    }
};

class PlainFamily final : public GraphFamily {
public:
    bool accepts_head_lora() const override { return true; }

    // Qwen3.5: su torre no pasa por los adaptadores de Gemma; se reconoce por las
    // propiedades que deja el conversor y no ocupa VRAM hasta que llega una imagen.
    bool load_vision(ModelState& s, const ModelCapabilities&, std::string*) const override {
        if (!s.loader.has_block(BLOCK_VISION)) return true;
        Qwen35VisionConfig vision_config;
        if (vision_config.read(s.model_config)) {
            s.multimodal = std::make_unique<Qwen35VisionAdapter>(s, vision_config, max_prefill_tanda(s.loader, false));
            std::cerr << "[modelo] visión Qwen3.5: hasta " << vision_config.max_tokens()
                      << " puestos por imagen, pesos fuera de la VRAM" << std::endl;
        }
        return true;
    }

    uint64_t session_bytes(const ModelState& s, uint32_t n) const override {
        // Solo las capas con KV: en la familia Qwen3.5 las lineales llevan un estado
        // fijo, ya reservado (3 de cada 4 capas en el 9B).
        uint64_t cached = 0;
        for (uint32_t l = 0; l < s.arch.num_layers; ++l) cached += s.arch.is_linear(l) ? 0 : 1;
        const uint32_t heads = s.model_config.num_key_value_heads(), dim = s.model_config.head_dim();
        return 2ull * cached * kv_row_bytes(kv_format_for(heads, dim, requested_kv_format()), heads, dim) * n +
               QsaState::bytes_per_token(s.arch) * n;   // el indexador QSA del Qwen4
    }

    std::unique_ptr<SessionState> make_session_state(const SessionModel& model) const override {
        return make_plain_session_state(model);
    }

protected:
    // Las marcas que un Qwen no trae son las de Qwen3.5 (los convertidos antes de las marcas).
    ModelState::ChatMarks default_chat() const override { return {}; }
    int32_t fallback_eos() const override { return 151645; }
    // Repartido, cada motor solo ve sus capas: se detecta sobre los dos juntos.
    ArchDescriptor detect_arch(ModelState& s) const override {
        // Antes de detectar, que mira si la cabeza lleva LoRA. La cabeza está siempre en la GPU principal.
        s.info.loras = load_head_loras(s.loader, std::move(s.loose_loras), *s.engine, "text");
        return s.gb.detect_architecture(*s.engine, "text", s.model_config,
                                        s.split_active() ? s.secondary_engine.get() : nullptr);
    }
    void allocate_scratch(ModelState& s, Engine& engine, GraphBuilder& gb, uint32_t tokens) const override {
        gb.allocate_scratch(engine, s.model_config, s.arch, 1, tokens);
    }
    // Con hyper-connections (Qwen4) lo que pasa de una GPU a otra son las corrientes.
    const char* split_tensor(const ModelState& s) const override { return s.arch.has_hc() ? "_s.hc" : "_s.hidden"; }
};

class Gemma4Family final : public GraphFamily {
public:
    MoeCounts moe_counts(const HnfLoader& loader) const override {
        return {loader.gemma4_config().moe_experts, loader.gemma4_config().moe_top_k};
    }

    SamplingValues engine_sampling() const override {
        SamplingValues v;
        v.top_k = 64;
        v.top_p = 0.95f;
        return v;
    }

    bool load_vision(ModelState& s, const ModelCapabilities& caps, std::string* error) const override {
        // Solo si el plan le encontró sitio: si no, el modelo abre con texto y no anuncia visión.
        const auto* vision = caps.find(ModelModality::Vision);
        if (!vision || vision->status != AdapterStatus::RuntimeReady ||
            s.placement.vision == Gemma4VisionPlace::None) return true;
        std::string adapter_error;
        // The scratch bounds what any adapter may prefill: 6k for the
        // E4B tower path, one text chunk for the unified 12B.
        // La torre va donde la puso el plan (en la GPU 1 si no cabía con el
        // texto). Con el texto repartido, el prefill de la imagen cruza las dos.
        MultimodalPlacement placement;
        if (s.placement.vision == Gemma4VisionPlace::Secondary) {
            placement.vision_engine = s.secondary_engine.get();
        }
        if (s.split_active()) {
            placement.text_forward = [&s](CommandBuffer& input, uint32_t seq,
                                          const KVCacheParams& cache,
                                          Gemma4BidirectionalBlock block) {
                const Gemma4Config& gemma = s.loader.gemma4_config();
                s.split->update_device_cache_pos(int32_t(cache.cache_position), int32_t(seq));
                s.secondary_engine->activate();
                CommandBuffer rest = s.secondary_gb.gemma4().build_layers_cached(
                    *s.secondary_engine, s.model_config, gemma, s.arch, s.split_boundary,
                    s.arch.num_layers, 1, seq, cache, block);
                s.engine->activate();
                input.append(s.gb.gemma4().build_layers_cached(
                    *s.engine, s.model_config, gemma, s.arch, 0, s.split_boundary,
                    1, seq, cache, block));
                const CommandBuffer head = s.gb.gemma4().build_head(s.model_config, gemma, s.arch, seq);
                s.split->run({input, rest, head});
                s.engine->sync();
            };
        }
        s.multimodal = create_multimodal_adapter(
            vision->adapter_id, *s.engine, s.loader, s.gb, s.arch,
            max_prefill_tanda(s.loader, true), &adapter_error, std::move(placement));
        if (!s.multimodal) {
            *error = "no pude crear el adaptador visual: " + adapter_error;
            return false;
        }
        return true;
    }

    uint64_t session_bytes(const ModelState& s, uint32_t n) const override {
        return Gemma4KVCache::bytes_required(s.loader.gemma4_config(), s.model_config.num_key_value_heads(), 1, n,
                                             max_prefill_tanda(s.loader, true), requested_kv_format());
    }

    std::unique_ptr<SessionState> make_session_state(const SessionModel& model) const override {
        return make_gemma4_session_state(model);
    }

protected:
    // Un Gemma tiene que traer sus marcas en el HNF.
    ModelState::ChatMarks default_chat() const override { return ModelState::chat_from_hnf_only(); }
    int32_t fallback_eos() const override { return 1; }
    // Repartido no hace falta detectar nada.
    ArchDescriptor detect_arch(ModelState& s) const override {
        return s.split_active() ? gemma4_split_arch(s.model_config.num_hidden_layers())
                                : s.gb.detect_architecture(*s.engine, "text", s.model_config);
    }
    // Gemma lleva sus datos de MoE en su propia configuración: la caché los recibe en una
    // copia de la arquitectura, para no cambiar por qué camino se construye el grafo.
    ArchDescriptor cache_arch_of(const ModelState& s) const override {
        ArchDescriptor arch = s.arch;
        const Gemma4Config& gemma = s.loader.gemma4_config();
        arch.moe_experts = gemma.moe_experts;
        arch.moe_top_k = gemma.moe_top_k;
        arch.num_layers = s.model_config.num_hidden_layers();
        return arch;
    }
    bool validate(const ModelState& s, std::string* error) const override {
        if (!s.loader.gemma4_config().has_flag(GEMMA4_EXT_FLAG_MOE)) return true;
        const auto problems = validate_gemma4_moe_tensors(
            s.loader.gemma4_config(), s.model_config.hidden_size(), s.loader.tensors());
        if (!problems.empty()) {
            *error = "HNF MoE incoherente: " + problems.front();
            return false;
        }
        return true;
    }
    void allocate_scratch(ModelState& s, Engine& engine, GraphBuilder& gb, uint32_t tokens) const override {
        gb.gemma4().allocate_scratch(engine, s.model_config, s.loader.gemma4_config(), s.arch, 1, tokens);
    }
};

}  // namespace

std::unique_ptr<ModelFamily> make_plain_family() { return std::make_unique<PlainFamily>(); }
std::unique_ptr<ModelFamily> make_gemma4_family() { return std::make_unique<Gemma4Family>(); }

}  // namespace helios
