// La familia Muse Glimmer en la carga (model_family.hpp). Es densa: o cabe entera en una GPU o se reparte por capas
// entre dos, sin caché de expertos. Su paso lo da GlimmerModel (glimmer_model.hpp) y el estado de cada sesión,
// session_state_glimmer.cpp. La visión, en glimmer_vision_adapter.hpp.

#include "model_family.hpp"
#include "auto_window.hpp"
#include "glimmer_draft.hpp"
#include "glimmer_vision_adapter.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace helios {
namespace {

// Con una ventana menor que esta, el sitio del borrador hace más falta para la conversación.
constexpr uint32_t kDraftWindow = 16384;

int layer_of(const std::string& tensor) {
    const size_t at = tensor.find(".layer");
    return at == std::string::npos ? -1 : std::atoi(tensor.c_str() + at + 6);
}

class GlimmerFamily final : public ModelFamily {
public:
    bool plan(ModelState& s, const Model::Config& config, LoadWindow& window, std::string* error) const override {
        const GlimmerShape shape = GlimmerShape::read(s.loader.config());
        std::vector<uint64_t> weights(shape.layers, 0);
        uint64_t common = 0, draft_weights = 0;
        for (const TensorEntry& t : s.loader.tensors()) {
            if (t.block == "draft") draft_weights += t.size;
            if (t.block != "text_model" || s.loader.tensor_lives_in_host_ram(t)) continue;
            const int l = layer_of(t.name);
            if (l >= int(shape.layers)) throw std::runtime_error("Glimmer: el HNF trae más capas de las que dice");
            (l < 0 ? common : weights[size_t(l)]) += t.size;
        }
        // El borrador va en la principal, con la cabeza. HELIOS_BORRADOR=no lo apaga.
        const char* wanted = getenv("HELIOS_BORRADOR");
        uint64_t draft = 0;
        if (const auto d = draft_weights && !(wanted && std::string(wanted) == "no") ? DraftShape::read(s.loader, shape) : std::nullopt) {
            const GlimmerDraft plan(*d, shape);
            draft = draft_weights + plan.working_bytes(kPrefillChunk) + plan.session_bytes();
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
        const uint64_t primary = devices >= 1 ? usable_vram(0) : 0, secondary = devices >= 2 ? usable_vram(1) : 0;
        cudaSetDevice(0);
        const char* forced = getenv("HELIOS_REPARTO_FORZADO");   // como en el camino general (gemma4_split.cpp)
        const auto place_with = [&](uint32_t tokens, uint64_t extra) {
            if (forced && *forced) {
                const int cut = std::atoi(forced);
                if (cut < 1 || cut >= int(shape.layers)) throw std::runtime_error("HELIOS_REPARTO_FORZADO fuera de rango para este modelo");
                Gemma4Placement p;
                p.fit = Gemma4Fit::Split;
                p.boundary = uint32_t(cut);
                return p;
            }
            std::vector<uint64_t> bytes = weights;
            const std::vector<KvLayer> cache = shape.kv_layers(tokens, kPrefillChunk);
            for (uint32_t l = 0; l < shape.layers; ++l) bytes[l] += 2 * cache[l].bytes();
            return plan_gemma4_placement(bytes, common + extra, 0, primary, secondary);
        };
        // Sin él se genera mucho más despacio, pero la conversación cabe: se queda fuera si con él no se llega a la ventana
        // que se pide o, si la elige el motor, a la menor de las que busca.
        s.use_draft = draft && place_with(window.automatic ? kDraftWindow : window.tokens, draft).fit != Gemma4Fit::NoFit;
        if (draft && !s.use_draft) std::cerr << "[modelo] el borrador no cabe (" << (draft >> 20) << " MiB): se genera sin él" << std::endl;
        const auto place = [&](uint32_t tokens) { return place_with(tokens, s.use_draft ? draft : 0); };
        if (window.automatic) {
            if (place(kVentanaMinima).fit == Gemma4Fit::Single) {
                window.tokens = kVentanaMinima;   // cabe en una: se elige con los pesos ya puestos
            } else {
                window.automatic = false;
                uint32_t cap = config.auto_max_seq_cap;
                if (const uint32_t limit = s.loader.config().get<uint32_t>("max_position_embeddings", 0)) cap = cap ? std::min(cap, limit) : limit;
                const auto fits = [&](uint32_t tokens) { return place(tokens).fit != Gemma4Fit::NoFit; };
                window.tokens = std::max(kVentanaMinima, choose_split_window(cap, [&](uint32_t n) { return WindowPlan{fits(n), 0}; }));
                while (window.tokens > kVentanaMinima && !fits(window.tokens)) window.tokens -= 1024;
                std::cerr << "[modelo] ventana automática: el modelo no cabe en una GPU, se fija en " << window.tokens << " tokens" << std::endl;
            }
        }
        s.placement = place(window.tokens);
        uint64_t text = common;
        for (uint64_t b : weights) text += b;
        if (s.placement.fit == Gemma4Fit::NoFit) {
            *error = "el modelo no cabe en las GPUs disponibles con un contexto de " + std::to_string(window.tokens) + " tokens: pesa " +
                     std::to_string(text >> 20) + " MiB y quedan " + std::to_string(primary >> 20) + " + " + std::to_string(secondary >> 20) + " MiB";
            return false;
        }
        std::cerr << "[modelo] Glimmer: pesos " << (text >> 20) << " MiB, K/V " << (KVCache::bytes_required(shape.kv_layers(window.tokens, kPrefillChunk)) >> 20)
                  << " MiB" << (s.use_draft ? ", borrador " + std::to_string(draft >> 20) + " MiB" : "") << " con " << window.tokens << " tokens; libre tras la reserva " << (primary >> 20) << " + " << (secondary >> 20)
                  << " MiB" << std::endl;
        return true;
    }

    bool finish(ModelState& s, std::string*) const override {
        // Las marcas del chat, que el conversor comprueba contra la plantilla.
        const auto text = [&](const char* key) {
            const std::string value = s.model_config.get<std::string>(key, "");
            if (value.empty()) throw std::runtime_error(std::string("Glimmer: al HNF le falta ") + key);
            return value;
        };
        const auto id = [&](const std::string& token) {
            const auto found = s.tokenizer->token_to_id(token);
            if (!found) throw std::runtime_error("Glimmer: el tokenizer no trae " + token);
            return *found;
        };
        const std::string start = text("channel_start"), message = text("channel_message");
        s.chat = ModelState::chat_from_hnf_only();
        s.chat.turn_open = start;
        s.chat.turn_close = text("channel_turn_end");
        s.chat.assistant_role = "assistant";
        s.chat.think_open = " to=" + text("channel_reasoning") + message;
        s.chat.think_close = text("channel_end");
        s.chat.assistant_no_thinking = " to=" + text("channel_answer") + message;
        s.chat.turn_separator.clear();
        s.channels = {id(start), id(message), id(s.chat.think_close), text("channel_reasoning")};
        s.turn_start = id(start);
        s.turn_end = id(s.chat.turn_close);
        // El fin de texto; el del turno, que también está en `stop_token_ids`, ya es turn_end.
        s.eos_id = s.tokenizer->eos_token_id().value_or(s.turn_end);
        s.think_close = id(s.chat.think_close);
        // Tras cortar el razonamiento elige él a quién le habla (a la persona o a una herramienta).
        s.think_cut_tail = s.tokenizer->encode(start + s.chat.assistant_role, false, false);

        s.glimmer = std::make_unique<GlimmerModel>(GlimmerShape::read(s.model_config));
        s.arch.prefix = "text";
        s.arch.num_layers = s.glimmer->shape().layers;
        s.engine->tensors().allocate_and_register("input_tokens", {1, kPrefillChunk}, dtype::INT32());
        if (s.use_draft) {
            s.draft = std::make_unique<GlimmerDraft>(*DraftShape::read(s.loader, s.glimmer->shape()), s.glimmer->shape());
            s.glimmer->capture(s.draft->shape().targets);
            if (!s.loader.load_block(BLOCK_DRAFT, *s.engine)) throw std::runtime_error("no pude cargar el borrador: " + s.loader.last_error());
        }
        const uint32_t logit_rows = s.draft ? s.draft->shape().block : 1;
        s.glimmer->prepare(*s.engine, kPrefillChunk, logit_rows);
        if (s.draft) s.draft->prepare(*s.engine, s.split_active() ? s.secondary_engine.get() : nullptr, s.split_boundary);
        if (s.split_active()) {
            s.secondary_engine->activate();
            s.glimmer->prepare(*s.secondary_engine, kPrefillChunk, logit_rows);
            s.engine->activate();
            s.split = std::make_unique<Gemma4SplitForward>(*s.engine, *s.secondary_engine, GlimmerModel::kHidden);
        }
        if (GlimmerVisionConfig vision; vision.read(s.loader.config())) {
            s.multimodal = std::make_unique<GlimmerVisionAdapter>(s, vision);
            s.chat.image = s.tokenizer->id_to_token(vision.image_token);
            std::cerr << "[modelo] Glimmer: visión con hasta " << vision.max_tokens << " tokens por imagen, pesos leídos del fichero" << std::endl;
        }
        return true;
    }

    uint64_t session_bytes(const ModelState& s, uint32_t tokens) const override {
        return KVCache::bytes_required(s.glimmer->shape().kv_layers(tokens, kPrefillChunk)) + (s.draft ? s.draft->session_bytes() : 0);
    }
    std::unique_ptr<SessionState> make_session_state(const SessionModel& model) const override { return make_glimmer_session_state(model); }
    std::string architecture(const ModelCapabilities&) const override { return "muse_glimmer"; }
};

// Como su plantilla: lo que escribe quien llama no puede abrir ni cerrar mensajes.
std::string escaped(std::string text) {
    for (const auto& [from, to] : {std::pair<const char*, const char*>{"<|", "< |"}, {"<image>", "< image>"}, {"<video>", "< video>"}}) {
        const std::string what = from, with = to;
        for (size_t at = 0; (at = text.find(what, at)) != std::string::npos; at += with.size()) text.replace(at, what.size(), with);
    }
    return text;
}

}  // namespace

std::unique_ptr<ModelFamily> make_glimmer_family() { return std::make_unique<GlimmerFamily>(); }

std::vector<int32_t> encode_glimmer_chat(const HTFTokenizer& tokenizer, const std::vector<ChatMessage>& messages, bool first_turn,
                                         bool no_thinking, const std::string& images, std::string* error) {
    std::string text;
    size_t next = 0, last_user = messages.size();
    for (size_t i = messages.size(); i-- > 0 && last_user == messages.size();) if (messages[i].role == "user") last_user = i;
    if (!images.empty() && last_user == messages.size()) {
        *error = "la imagen va en un mensaje de la persona y el turno no trae ninguno";
        return {};
    }
    if (first_turn) {
        // El `system` de su plantilla, sin la fecha ni herramientas: quien las quiera manda el prompt con la plantilla.
        text = "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence "
               "Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
        if (!messages.empty() && messages[0].role == "system") {
            text += escaped(messages[0].content) + "\n\n";
            next = 1;
        }
        // El esfuerzo por defecto de la plantilla (xhigh) y, sin razonar, el menor (low).
        text += std::string("Reasoning strength: ") + (no_thinking ? "8" : "512") + ".\n\n"
                "Use the appropriate recipient for each message:\n\n"
                "- \"self\": private reasoning and tool planning.\n"
                "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to "
                "the user before or between tool calls.\n"
                "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for "
                "the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>";
    }
    for (; next < messages.size(); ++next) {
        const ChatMessage& m = messages[next];
        if (m.role != "user" && m.role != "assistant" && m.role != "system") {
            *error = "Glimmer: el formato propio no conoce el rol '" + m.role + "'";
            return {};
        }
        text += "<|start|>" + m.role + (m.role == "assistant" ? " to=user<|message|>" : "<|message|>") + (next == last_user ? images : "") + escaped(m.content) + "<|eot|>";
    }
    text += std::string("<|start|>assistant") + (no_thinking ? " to=user<|message|>" : "");
    return tokenizer.encode(text, false, false);
}

}  // namespace helios
