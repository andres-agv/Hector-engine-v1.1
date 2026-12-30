// La familia Inkling 2 en la carga (model_family.hpp). No va por el GraphBuilder: su paso lo da Inkling2Model
// (inkling2_model.hpp) y el estado de cada sesión, session_state_inkling2.cpp.
//
// El plan es sencillo: una GPU, los pesos densos en VRAM y los expertos en RAM con una caché de
// huecos en VRAM (expert_cache.hpp), tantos como quepan tras la caché K/V de la ventana. La
// ventana automática la elige la regla común (auto_window.hpp) con todo plan que cargue.

#include "model_family.hpp"
#include "auto_window.hpp"
#include "inkling2_vision_adapter.hpp"
#include "host_ram.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace helios {
namespace {

constexpr uint64_t kMiB = 1024ull * 1024;
// Filas de los búferes del paso: un prefill más largo se da en trozos de estas. Cada trozo lee una vez
// de la RAM los expertos que no están en VRAM, así que trozos grandes leen menos: con 1024 filas el
// prefill de 1046 tokens va a 324 tok/s y con 256 a 161 (4070 Ti, 63 huecos), por 244 MiB más de VRAM.
constexpr uint32_t kStepRows = 1024;
// Lo que no son pesos ni K/V: los búferes del paso con kStepRows filas, cuBLAS y margen.
constexpr uint64_t kStepReserve = 1280 * kMiB;
// La torre de visión, si el HNF la trae: los pesos van del fichero capa a capa a una ventana y la memoria
// de trabajo (sobre todo las puntuaciones de la atención, cabezas × parches² en FP16) se pide al pasar
// cada imagen; con el tope de 2.304 parches, unos 300 MiB.
constexpr uint64_t kVisionReserve = 384 * kMiB;

// HELIOS_INKLING_ANILLO=no guarda todas las posiciones también en las capas locales, como antes del
// 2026-12-13: para comparar el anillo con el modelo real (mismas tandas, mismos logits).
bool ring_wanted() {
    const char* value = getenv("HELIOS_INKLING_ANILLO");
    return !(value && std::string(value) == "no");
}
constexpr uint32_t kWindowMin = 2048, kWindowStep = 1024;

// Sus marcas de chat (chat_template.jinja del modelo). El HNF no las trae.
constexpr const char* kUser = "<|message_user|>";
constexpr const char* kModel = "<|message_model|>";
constexpr const char* kSystem = "<|message_system|>";
constexpr const char* kTool = "<|message_tool|>";
constexpr const char* kText = "<|content_text|>";
constexpr const char* kThinking = "<|content_thinking|>";
constexpr const char* kImage = "<|content_image|>";
constexpr const char* kEnd = "<|end_message|>";
constexpr const char* kEndSampling = "<|content_model_end_sampling|>";

class Inkling2Family final : public ModelFamily {
public:
    bool plan(ModelState& s, const Model::Config& config, LoadWindow& window, std::string* error) const override;
    bool finish(ModelState& s, std::string* error) const override;
    uint64_t session_bytes(const ModelState& s, uint32_t tokens) const override { return s.inkling->kv_bytes(tokens); }
    std::unique_ptr<SessionState> make_session_state(const SessionModel& model) const override {
        return make_inkling2_session_state(model);
    }
    std::string architecture(const ModelCapabilities&) const override { return "inkling2"; }
};

}  // namespace

std::unique_ptr<ModelFamily> make_inkling2_family() { return std::make_unique<Inkling2Family>(); }

std::vector<int32_t> encode_inkling2_chat(const HTFTokenizer& tokenizer, const std::vector<ChatMessage>& messages,
                                          bool first_turn, const std::string& effort, std::string* error,
                                          size_t images, const std::string& image_marker) {
    std::string text;
    bool effort_done = !first_turn;
    const auto put_effort = [&]() {
        text += std::string(kSystem) + kText + effort + kEnd;
        effort_done = true;
    };
    // Las imágenes del turno, cada una en su mensaje, delante del último de la persona.
    size_t last_user = messages.size();
    for (size_t i = messages.size(); i-- > 0;) {
        if (messages[i].role == "user") { last_user = i; break; }
    }
    if (images && last_user == messages.size()) {
        *error = "Inkling 2: las imágenes van con un mensaje de la persona";
        return {};
    }
    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage& m = messages[i];
        if (i == last_user) {
            if (!effort_done) put_effort();
            for (size_t k = 0; k < images; ++k) text += std::string(kUser) + kImage + image_marker + kEnd;
        }
        const char* role = m.role == "user" ? kUser : m.role == "assistant" ? kModel
                         : m.role == "system" ? kSystem : m.role == "tool" ? kTool : nullptr;
        if (!role) {
            *error = "Inkling 2 no conoce el rol '" + m.role + "'";
            return {};
        }
        if (!effort_done && m.role != "system") put_effort();
        text += std::string(role) + kText + m.content + kEnd;
        if (m.role == "assistant") text += kEndSampling;
    }
    if (!effort_done) put_effort();
    // Sin cabecera de respuesta: el modelo empieza él con <|content_thinking|> o <|content_text|>,
    // como en la referencia de transformers.
    return tokenizer.encode(text, false, false);
}

bool Inkling2Family::plan(ModelState& s, const Model::Config& config, LoadWindow& load_window, std::string* error) const {
    uint32_t& window = load_window.tokens;
    const ModelConfig& c = s.loader.config();
    const uint64_t experts = uint64_t(c.get<int64_t>("moe_experts", 0));
    const uint64_t top_k = uint64_t(c.get<int64_t>("moe_top_k", 0));
    // Las capas locales guardan un anillo de ventana + kStepRows: casi todo el K/V de una ventana
    // larga es de las globales (inkling2_model.hpp).
    const auto kv_bytes = [&](uint64_t n) {
        return Inkling2Model::kv_bytes(c, uint32_t(n), ring_wanted() ? kStepRows : uint32_t(n));
    };
    if (!experts || top_k >= experts) {
        *error = "Inkling 2: el HNF no trae los expertos (moe_experts, moe_top_k)";
        return false;
    }
    // Con huecos, la copia completa de los expertos va a RAM; lo demás del texto, a VRAM.
    s.loader.set_expert_cache_slots(uint32_t(top_k + 1));
    uint64_t dense = 0, expert_bytes = 0;
    for (const TensorEntry& tensor : s.loader.tensors()) {
        if (tensor.block != "text_model") continue;
        if (s.loader.is_cached_expert(tensor)) expert_bytes += tensor.size;
        else if (!s.loader.tensor_lives_in_host_ram(tensor)) dense += tensor.size;
    }
    const uint64_t per_slot = expert_bytes / experts;   // un hueco en todas las capas
    size_t free_bytes = 0, total = 0;
    if (cudaSetDevice(0) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        *error = "no pude medir la VRAM libre";
        return false;
    }
    Inkling2VisionConfig vision;
    uint64_t reserve = kStepReserve + std::max<uint64_t>(256 * kMiB, uint64_t(total) * 3 / 100) +
                       (vision.read(c) ? kVisionReserve : 0);
    if (const char* custom = getenv("HELIOS_VRAM_RESERVA_MB"); custom && *custom) {
        reserve = strtoull(custom, nullptr, 10) * kMiB;
    }
    const auto slots_for = [&](uint64_t n) -> uint64_t {
        const uint64_t used = dense + reserve + kv_bytes(n);
        return free_bytes > used ? std::min(experts, (free_bytes - used) / per_slot) : 0;
    };
    const uint32_t limit = c.get<uint32_t>("max_position_embeddings", 0);
    if (load_window.automatic) {
        load_window.automatic = false;   // se decide aquí
        uint32_t cap = config.auto_max_seq_cap;
        if (limit) cap = cap ? std::min(cap, limit) : limit;
        // Basta con que cargue. Hasta el 2026-12-30 se pedían 32 huecos: en 8 GB hay 29 con 8.192 tokens
        // y la ventana caía a kWindowMin, aunque 32.768 solo cuestan un 13 % de velocidad.
        const uint64_t enough = top_k + 1;
        const uint32_t top = choose_split_window(cap, [&](uint32_t n) {
            const uint64_t slots = slots_for(n);
            return WindowPlan{slots >= enough, slots >= experts ? 0 : uint32_t(slots)};
        });
        window = std::max(top - top % kWindowStep, kWindowMin);
        while (window > kWindowMin && slots_for(window) < enough) window -= kWindowStep;
    } else {
        window = config.max_seq_len;
    }
    if (const int requested = HnfLoader::expert_cache_request(); requested > 0) {
        s.placement.expert_cache_slots = uint32_t(std::min<uint64_t>(uint64_t(requested), experts));
    } else {
        s.placement.expert_cache_slots = uint32_t(slots_for(window));
    }
    const uint32_t slots = s.placement.expert_cache_slots;
    if (slots <= top_k) {
        *error = "Inkling 2 no cabe en la GPU con una ventana de " + std::to_string(window) + " tokens: quedan " +
                 std::to_string(free_bytes / kMiB) + " MiB libres y los pesos densos ocupan " +
                 std::to_string(dense / kMiB) + " MiB";
        return false;
    }
    if (slots >= experts) s.placement.expert_cache_slots = 0;   // todos caben: sin caché
    s.placement.fit = Gemma4Fit::Single;
    s.placement.primary_bytes = dense + kv_bytes(window) + per_slot * std::min<uint64_t>(slots, experts);
    s.loader.set_expert_cache_slots(s.placement.expert_cache_slots);
    std::cerr << "[modelo] Inkling 2: densos " << (dense >> 20) << " MiB, ventana " << window << " tokens (K/V "
              << ((kv_bytes(window)) >> 20) << " MiB), " << std::min<uint64_t>(slots, experts) << " de " << experts
              << " expertos por capa en VRAM (" << (per_slot >> 20) << " MiB cada uno); libre "
              << (free_bytes >> 20) << " MiB, reserva " << (reserve >> 20) << " MiB" << std::endl;
    return true;
}

bool Inkling2Family::finish(ModelState& s, std::string* error) const {
    // Las marcas del chat y las de control que no van al texto.
    s.chat = ModelState::chat_from_hnf_only();
    s.chat.turn_open = kUser;
    s.chat.turn_close = kEndSampling;
    s.chat.assistant_role = kModel;
    s.chat.think_open = kThinking;
    s.chat.think_close = kEnd;
    s.chat.system_thinking = "Thinking effort level: 0.9";
    s.chat.system_no_thinking = "Thinking effort level: 0";
    s.chat.turn_separator.clear();
    const auto id = [&](const char* token) -> int32_t {
        const auto found = s.tokenizer->token_to_id(token);
        if (!found) throw std::runtime_error(std::string("Inkling 2: el tokenizer no trae ") + token);
        return *found;
    };
    s.turn_start = id(kUser);
    s.turn_end = id(kEndSampling);
    s.eos_id = s.tokenizer->eos_token_id().value_or(s.turn_end);
    s.think_open = id(kThinking);
    s.think_close = id(kEnd);
    s.think_cut_tail = {id(kModel), id(kText)};
    s.silent_tokens = {id(kUser), id(kModel), id(kSystem), id(kTool), id(kText), id(kEnd), id(kEndSampling)};

    // El paso y sus búferes, compartidos por las sesiones; la caché de cada una la reserva su estado.
    s.inkling = std::make_unique<Inkling2Model>();
    if (!ring_wanted()) {
        s.inkling->use_ring(false);
        std::cerr << "[modelo] Inkling 2: sin anillo en las capas locales (HELIOS_INKLING_ANILLO=no)" << std::endl;
    }
    s.inkling->prepare(*s.engine, s.model_config, kStepRows, s.max_seq_len, 1, false);
    s.engine->tensors().allocate_and_register("input_tokens", {1, kPrefillChunk}, dtype::INT32());
    if (const uint32_t slots = s.placement.expert_cache_slots) {
        s.inkling->use_expert_cache(slots);
        // Un registro por pasada del bucle: la misma capa corre varias veces por token.
        if (s.loader.expert_memory() == ExpertMemory::Disco) s.loader.release_file();
        s.expert_cache = std::make_unique<ExpertCache>(*s.engine, s.inkling->expert_arch(), slots, &s.loader,
                                                       s.inkling->shape().passes);
        // Con la copia completa, los que faltan suben antes de calcular cada capa: cruzan el PCIe una
        // vez (ver ExpertCache::set_upload_before). HELIOS_INKLING_SUBIDAS=fondo vuelve a las subidas en
        // segundo plano, para comparar.
        const char* uploads = getenv("HELIOS_INKLING_SUBIDAS");
        const bool background = uploads && std::string(uploads) == "fondo";
        const bool cpu = s.loader.expert_cpu() && s.expert_cache->set_cpu_compute();
        const bool before = !cpu && !background && s.expert_cache->set_upload_before(true);
        const bool async = !cpu && !before && s.expert_cache->set_async_uploads(true);
        std::cerr << "[modelo] caché de expertos: " << slots << " de " << s.inkling->shape().experts
                  << " por capa en VRAM, subidas "
                  << (cpu ? "unas pocas tras cada token, y el resto en la CPU" : before ? "antes de cada capa" : async ? "en segundo plano" : "síncronas") << " ("
                  << expert_memory_name(s.loader.expert_memory()) << ")" << std::endl;
    }
    if (Inkling2VisionConfig vision; vision.read(s.loader.config())) {
        // La imagen va en su propio mensaje con un marcador, que el adaptador expande a la rejilla.
        s.multimodal = std::make_unique<Inkling2VisionAdapter>(s, vision);
        s.chat.image = s.tokenizer->id_to_token(vision.image_token);
        std::cerr << "[modelo] Inkling 2: visión con hasta " << vision.max_patches / (vision.merge * vision.merge)
                  << " tokens por imagen, pesos leídos del fichero" << std::endl;
    }
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) == cudaSuccess) {
        std::cerr << "[modelo] Inkling 2 cargado: quedan " << (free_bytes >> 20) << " MiB libres para la caché K/V ("
                  << (s.inkling->kv_bytes(s.max_seq_len) >> 20) << " MiB por sesión)" << std::endl;
    }
    return true;
}

}  // namespace helios
