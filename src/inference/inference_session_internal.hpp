#pragma once

// Lo que comparten los ficheros de la sesión de inferencia (inference_session.hpp):
// el estado del modelo (Model::Impl) y el de cada sesión (InferenceSession::Impl).
// Solo lo incluyen esos ficheros; no es interfaz del motor. Quién lleva qué:
//   inference_session.cpp          API pública de la sesión, anillos y attach
//   inference_model.cpp            Model::load, paso a paso
//   inference_model_*.cpp          sus pasos y lo de cada familia (model_family.hpp)
//   inference_session_kv.cpp       rebobinar, vaciar, copias y posiciones del texto
//   inference_session_prompt.cpp   codificar mensajes, anclas y prefijo reaprovechado
//   inference_session_forward.cpp  un token o una tanda: entrada, paso y muestreo
//   session_state*.cpp             el estado de cada familia (KV, anillos, capas lineales)
//                                  y su paso del grafo, con una GPU o con dos
//   inference_session_turn.cpp     run_turn: el turno entero
//   qwen35_vision_adapter.*        la visión de la familia Qwen3.5

#include "inference_session.hpp"
#include "expert_cache.hpp"
#include "message_channels.hpp"
#include "session_state.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

#include "engine.hpp"
#include "graph_builder.hpp"
#include "gemma4_kv_cache.hpp"
#include "gemma4_split.hpp"
#include "hnf_loader.hpp"
#include "inkling2_model.hpp"
#include "glimmer_draft.hpp"
#include "glimmer_model.hpp"
#include "htf_tokenizer.hpp"
#include "kv_cache.hpp"
#include "multimodal_adapter.hpp"
#include "sampler.hpp"

namespace helios {

class ModelFamily;

// Tanda del prefill de TEXTO. Cada tanda descuantiza todos los pesos una vez,
// así que tandas mayores amortizan ese coste fijo. Con la atención por GEMMs ya
// no se vuelve cuadrática dentro de la tanda. Medido a 15k tokens: 1024 frente
// a 512 baja el prefill un 15 % (12B) y un 20 % (E4B); 2048 apenas añade y
// empeora Qwen. Las capas deslizantes de Gemma reservan ventana + tanda.
constexpr uint32_t kPrefillChunk = 1024;
// Techo del turno CON IMAGEN, que el adaptador prefillea de una vez y no puede
// trocear. Es independiente del anterior: los dos caminos están separados en
// run_turn. Solo comparten los buffers, dimensionados al mayor de los dos.
constexpr uint32_t kMultimodalPrefill = 6144;
constexpr uint32_t kScratchTokens =
    kPrefillChunk > kMultimodalPrefill ? kPrefillChunk : kMultimodalPrefill;

// La tanda más grande que un prefill de este modelo empuja de una vez. La usan dos
// reservas que tienen que coincidir: la memoria de trabajo del modelo y el anillo de las
// capas deslizantes de cada sesión, que guarda ventana + tanda.
//
// Gemma de solo texto nunca pasa de kPrefillChunk. Tampoco el adaptador unificado, que
// solo prefillea el adjunto (<= 752 tokens) y deja el texto de alrededor a las tandas
// normales, ni una torre con bloque de imagen bidireccional (26B, ~282 tokens). Solo la
// torre que mete la imagen entera de un golpe (E2B/E4B) necesita el techo multimodal.
// Los demás modelos tampoco: la visión de la familia Qwen3.5 (y del Qwen4) entra en tandas
// de kPrefillChunk. Hasta el 2026-12-06 se les reservaban 6144, y la memoria de trabajo
// del Qwen 3.5 9B ocupaba 1376 MiB: en 8 GB no quedaba sitio para la ventana.
//
// Hasta el 2026-11-13 el anillo miraba solo si el HNF traía visión y reservaba 6144 huecos
// de tanda también en el 26B, cuya memoria de trabajo es de 1024: sitio que ningún prefill
// podía llegar a usar, en cada capa deslizante y en cada sesión, la auxiliar incluida.
inline uint32_t max_prefill_tanda(const HnfLoader& loader, bool is_gemma4) {
    const bool image_block_only = loader.config().get<std::string>(
        "use_bidirectional_attention", "") == "vision";
    return is_gemma4 && loader.has_gemma4_vision_config() && !image_block_only
               ? kScratchTokens : kPrefillChunk;
}

// Inkling 2 (inference_model_inkling2.cpp). Su formato de chat:
// `<|message_user|><|content_text|>…<|end_message|>`, con el esfuerzo de
// razonamiento en un `system` antes del primer mensaje que no lo es (solo en el primer turno). Con
// `images`, antes del último mensaje de la persona va un mensaje de imagen por cada una
// (`<|message_user|><|content_image|>` + `image_marker` + `<|end_message|>`), como en su plantilla.
std::vector<int32_t> encode_inkling2_chat(const HTFTokenizer& tokenizer, const std::vector<ChatMessage>& messages,
                                          bool first_turn, const std::string& effort, std::string* error,
                                          size_t images = 0, const std::string& image_marker = {});

// Muse Glimmer (inference_model_glimmer.cpp): el formato de su plantilla, sin herramientas. En el primer turno lleva
// delante el `system` de la plantilla, con el del cliente dentro si lo hay. `images`: los marcadores que empiezan el último
// mensaje de la persona, uno por imagen.
std::vector<int32_t> encode_glimmer_chat(const HTFTokenizer& tokenizer, const std::vector<ChatMessage>& messages, bool first_turn,
                                         bool no_thinking, const std::string& images, std::string* error);

struct OwnedStream {
    cudaStream_t handle = nullptr;
    ~OwnedStream() { if (handle) cudaStreamDestroy(handle); }
};

// ============================================================================
// Estado COMPARTIDO: los pesos y todo lo que se deriva de ellos.
// ============================================================================
struct Model::Impl {
    Impl();
    ~Impl();
    OwnedStream compute_stream;
    EngineConfig engine_config;
    bool use_cuda_graphs = true;
    std::unique_ptr<Engine> engine;
    HnfLoader loader;
    // Lo propio de este modelo en la carga (model_family.hpp).
    std::unique_ptr<ModelFamily> family;
    std::vector<HeadLora> loose_loras;  // las de Config::lora_paths, hasta que suben a la GPU
    // Dónde va cada cosa (gemma4_placement). Con reparto, la segunda GPU lleva las capas
    // [split_boundary, N); split_boundary puede ser 0 (todas allí, embedding y cabeza aquí).
    Gemma4Placement placement;
    uint32_t split_boundary = 0;
    bool split_active() const { return placement.fit == Gemma4Fit::Split; }
    OwnedStream secondary_stream;
    std::unique_ptr<Engine> secondary_engine;
    HnfLoader secondary_loader;
    GraphBuilder secondary_gb;
    std::unique_ptr<Gemma4SplitForward> split;
    // Caché de expertos de cada motor (HELIOS_EXPERTOS_CACHE), para un MoE que no cabe.
    std::unique_ptr<ExpertCache> expert_cache, secondary_expert_cache;
    // Inkling 2: su paso, en vez del grafo del GraphBuilder (inference_model_inkling2.cpp).
    std::unique_ptr<Inkling2Model> inkling;
    std::unique_ptr<GlimmerModel> glimmer;   // Muse Glimmer, igual (inference_model_glimmer.cpp)
    std::unique_ptr<GlimmerDraft> draft;     // su borrador, si el HNF lo trae y cabe
    bool use_draft = false;                  // lo decide el plan
    // Before `multimodal`: the unified adapter reads this loader's hints and
    // must be destroyed first.
    HnfLoader modality_loader;
    const HTFTokenizer* tokenizer = nullptr;
    ModelConfig model_config;
    GraphBuilder gb;
    ArchDescriptor arch{};
    Model::Info info;
    std::unique_ptr<MultimodalAdapter> multimodal;

    bool is_gemma4 = false;
    int32_t turn_start = 0, turn_end = 0, eos_id = 0;
    std::optional<int32_t> think_open, think_close;
    // El formato propio de los modelos ChatML (los que no son Gemma), el que usa `encode`
    // cuando la conversación no llega formateada con la plantilla. Las marcas vienen del HNF
    // (propiedades chat_*, que escribe el conversor); si el fichero no las trae, las de la
    // familia Qwen3.5, que eran las que el motor llevaba escritas.
    // Gemma 4 las lee del HNF sin respaldo: el fichero tiene que traerlas (`chat_from_hnf_only`).
    struct ChatMarks {
        std::string turn_open = "<|im_start|>", turn_close = "<|im_end|>";
        std::string think_open = "<think>", think_close = "</think>";
        std::string assistant_role = "assistant";                        // el rol de la respuesta
        std::string assistant_thinking;                                  // tras «assistant\n», con presupuesto
        std::string assistant_no_thinking = "<think>\n\n</think>\n\n";     // y sin él
        std::string system_thinking, system_no_thinking;                 // un `system` al empezar (Qwen4)
        // Lo que el prompt escribe en el sitio de cada adjunto; vacío si no los admite.
        std::string image = "<|vision_start|><|image_pad|><|vision_end|>", audio;
        // Lo que la plantilla escribe al empezar la conversación, antes del primer turno
        // (MiniCPM5: `<s>`; chat_begin). Vacío en los demás.
        std::string begin;
        // Lo que va tras el cierre de un turno (Inkling 2 no pone nada).
        std::string turn_separator = "\n";
    } chat;
    // Glimmer: la respuesta va en mensajes con destinatario (message_channels.hpp).
    ChannelTokens channels;
    // Marcas de control que entran al KV pero no al texto visible (las de Inkling 2 entre el
    // razonamiento y la respuesta).
    std::vector<int32_t> silent_tokens;
    // Los que solo puede escribir el prompt (marcas de adjuntos): el muestreo los veta.
    std::vector<int32_t> prompt_only_tokens;
    // Lo que entra tras la marca de cierre cuando el motor corta el razonamiento.
    std::vector<int32_t> think_cut_tail;
    bool silent(int32_t token) const {
        return std::find(silent_tokens.begin(), silent_tokens.end(), token) != silent_tokens.end();
    }
    // Sin ninguna marca: lo que el HNF no traiga, el modelo no lo tiene.
    static ChatMarks chat_from_hnf_only() {
        ChatMarks m;
        m.turn_open.clear();
        m.turn_close.clear();
        m.think_open.clear();
        m.think_close.clear();
        m.assistant_role.clear();
        m.assistant_no_thinking.clear();
        m.image.clear();
        return m;
    }
    uint32_t max_seq_len = 4096;

    // Parametros mecanicos del muestreo: se fijan UNA vez, con los pesos (los del
    // modelo, en `info.sampling`). Cada sesion se hace su propio muestreador.
    float cfg_freq = 0.0f;
    int penalty_window = 384;
    int seed = 0;

    size_t sesiones = 0;

    // Las sesiones comparten los buffers de trabajo del grafo, asi que un
    // turno excluye a otro. Serializar es la respuesta honesta mientras el
    // scratch sea comun: fingir concurrencia daria resultados corruptos en
    // vez de lentos.
    std::timed_mutex en_uso;
};

// ============================================================================
// Estado POR SESION: lo que define una conversacion, y nada mas.
// ============================================================================
struct InferenceSession::Impl {
    std::shared_ptr<Model> modelo;   // mantiene vivos los pesos
    Model::Impl& M;

    // Alias con los nombres de siempre: el cuerpo del turno no se entera de
    // que ahora hay dos objetos.
    Engine* engine;
    HnfLoader& loader;
    GraphBuilder& gb;
    const HTFTokenizer* tokenizer;
    ModelConfig model_config;
    ArchDescriptor arch;
    MultimodalAdapter* multimodal;
    ModelInfo info;
    bool is_gemma4;
    int32_t turn_start, turn_end, eos_id;
    std::optional<int32_t> think_open, think_close;

    // --- lo que de verdad es de esta conversacion ---
    uint32_t max_seq_len = 0;
    // El KV, los anillos o el estado lineal, según el modelo, y su paso del grafo
    // (session_state.hpp). Se crea en attach.
    std::unique_ptr<SessionState> state;
    Sampler sampler;
    SamplingConfig sample_config;
    // Lo que pidió el turno en curso para su muestreo; 0, lo del modelo.
    int turn_topk = 0;
    bool turn_thinks = false;
    float turn_topp = 0.0f, turn_rep = 0.0f;

    // Los tokens que hay AHORA MISMO en el KV, en orden. Sirve para saber qué
    // parte de un prompt nuevo ya está procesada. Se mantiene junto a position():
    // si alguna vez dejan de coincidir, se deja de reaprovechar en vez de
    // arriesgar un contexto corrupto.
    //
    // Un adjunto ocupa en el KV muchos puestos que no son tokens del tokenizador:
    // se anota como su marcador seguido de `kKvFill` hasta completar lo que ocupa.
    // Así un prompt reenviado, que trae un solo marcador por imagen, se puede
    // comparar con lo que hay y la imagen ya procesada no se vuelve a pedir.
    static constexpr int32_t kKvFill = std::numeric_limits<int32_t>::min();
    std::vector<int32_t> kv_tokens;
    bool kv_tracked = true;
    // Snapshot seguro para una petición cancelada mientras espera el modelo.
    std::atomic<uint32_t> published_position{0};

    // Prefijo propio en el registro de tensores del motor. Sin esto, la
    // segunda sesion registraria "_kv.layer0.k" encima de la primera y las dos
    // escribirian en el mismo cache: no serian dos conversaciones, seria una
    // con dos voces.
    std::string kv_prefix;

    explicit Impl(std::shared_ptr<Model> m)
        : modelo(std::move(m)), M(*modelo->impl_),
          engine(M.engine.get()), loader(M.loader), gb(M.gb),
          tokenizer(M.tokenizer), model_config(M.model_config), arch(M.arch),
          multimodal(M.multimodal.get()), info(M.info),
          is_gemma4(M.is_gemma4), turn_start(M.turn_start),
          turn_end(M.turn_end), eos_id(M.eos_id),
          think_open(M.think_open), think_close(M.think_close) {}

    ~Impl();

    void invalidate_graphs() { state->invalidate_graphs(); }

    // Lo que el estado necesita del modelo (session_state.hpp).
    SessionModel session_model() const;

    uint32_t position() const { return state->position(); }
    // Antes de escribir `n` puestos en el KV. Quien alimenta comprueba antes si cabe y lo dice
    // como `context_full`; esto es la última barrera: sin ella el KV recorta la posición en
    // silencio, las escrituras dan la vuelta y pisan el principio de la conversación.
    void require_room(size_t n) const {
        if (position() + n > max_seq_len) {
            throw std::runtime_error("el contexto se desborda: " + std::to_string(position()) + " + " +
                                     std::to_string(n) + " de " + std::to_string(max_seq_len));
        }
    }
    void advance(uint32_t n) {
        state->advance(n);
        published_position.store(position(), std::memory_order_relaxed);
    }
    // Vuelve al puesto `p` del KV, o a la copia del estado lineal más cercana por debajo.
    void rewind(uint32_t p);
    void clear();
    // El seguimiento solo vale si describe el KV entero: si una cuenta no cuadra,
    // se renuncia en vez de reaprovechar un contexto que no se sabe cuál es.
    void untrack() { kv_tracked = false; kv_tokens.clear(); }
    // Anota un adjunto que ocupa `slots` puestos del KV.
    void track_attachment(int32_t marker, uint32_t slots) {
        if (!kv_tracked || slots == 0) return;
        kv_tokens.push_back(marker);
        kv_tokens.insert(kv_tokens.end(), slots - 1, kKvFill);
    }
    // Qwen3.5 con visión: lo que hay que sumar al puesto en la caché para tener la posición
    // de un token de texto. Vale 0 hasta que entra una imagen, que ocupa filas×columnas
    // puestos y solo avanza la posición lo que mide su lado. `rope_steps` guarda, por cada
    // cambio, a partir de qué puesto rige y cuánto valía antes, para poder rebobinar.
    int32_t rope_delta = 0;
    std::vector<std::pair<uint32_t, int32_t>> rope_steps;
    // Deja en _s.rope3 la posición (igual en los tres ejes) de `n` tokens de texto que van a
    // ocupar los puestos desde `first`. En los dos motores, si el modelo está repartido.
    void write_text_positions(uint32_t first, uint32_t n);
    void write_positions(const std::vector<int32_t>& rows);
    // Un punto al que se podrá volver. Sin capas lineales no hace nada.
    void snapshot(bool anchor);
    // Dónde acaban las instrucciones con que empezó la conversación (sus turnos `system`),
    // 0 si no se sabe. Su ancla no se desaloja (LinearState::keep).
    uint32_t instructions_end = 0;
    // Con el modelo repartido, lo pendiente en las dos tarjetas.
    void sync_all();
    bool prefix_usable() const {
        return kv_tracked && kv_tokens.size() == position();
    }
    bool can_rewind(uint32_t p) const { return state->can_rewind(p); }

    // Codifica los mensajes NUEVOS como fragmento incremental: la historia ya
    // está en KV, así que la plantilla completa (con su BOS) solo vale para el
    // primer prefill de la sesión.
    // `no_thinking`: el turno no tiene presupuesto para pensar.
    std::vector<int32_t> encode(const std::vector<ChatMessage>& messages,
                                const char* marcador, bool no_thinking,
                                std::string* error_code, std::string* error);

    // `anchors`: índices de `ids`, en orden, delante de los cuales se deja un ancla del
    // estado lineal (ver `prefill_anchors`); vacío, ninguna.
    std::optional<int32_t> forward_batch(const std::vector<int32_t>& ids,
        cudaStream_t stream, const std::atomic<bool>& cancel,
        uint32_t& processed, const PrefillProgressCallback& on_progress,
        const std::vector<size_t>& anchors = {});

    // Deja de alimentar el prefijo de `ids` que ya está en el KV: rebobina hasta donde
    // dejan de coincidir, lo quita de `ids` y devuelve los puestos reaprovechados. Si
    // no se puede reaprovechar nada, vacía el KV y devuelve 0.
    // `change`: ver `TurnStats::prompt_change`.
    uint32_t reuse_prefix(std::vector<int32_t>& ids, std::string* change);
    // Los tokens [from, to) en una línea, para el registro: sin saltos ni UTF-8 a medias.
    std::string log_text(const std::vector<int32_t>& tokens, size_t from, size_t to) const;

    // Cuántos inicios de turno del prompt, de los últimos, llevan ancla.
    static constexpr size_t kTurnAnchors = 3;

    // Dónde dejar anclas del estado lineal al leer `ids`: delante de los últimos
    // `kTurnAnchors` inicios de turno y en la marca de pensamiento (`thinking_anchor`).
    // Vacío si el modelo no tiene capas lineales.
    //
    // Los inicios de turno son donde un prompt nuevo suele apartarse del anterior: un
    // mensaje editado o regenerado, o una sesión de fondo que repite las mismas
    // instrucciones con otro mensaje detrás. Sin copia del estado justo ahí, el
    // rebobinado caía en la copia anterior, a menudo el principio, y no se
    // reaprovechaba nada (el extractor de la memoria de Hex, con el Qwen 3.5 9B:
    // 0 de 330 tokens comunes).
    //
    // Si `ids` empieza la conversación, también al final de sus turnos `system`
    // (`instructions_end`): cuando el contexto se llena, Hex suelta los turnos más antiguos
    // y deja las instrucciones, y sin copia ahí el turno siguiente se leía entero.
    std::vector<size_t> prefill_anchors(const std::vector<int32_t>& ids) const;
    // El inicio del primer turno que no es `system`, si antes hay alguno; 0 si no.
    size_t leading_system_end(const std::vector<int32_t>& ids) const;
    // Las de `all` que caen en [begin, end), contadas desde `begin`.
    static std::vector<size_t> anchors_in(const std::vector<size_t>& all, size_t begin, size_t end) {
        std::vector<size_t> out;
        for (size_t a : all) {
            if (a >= begin && a < end) out.push_back(a - begin);
        }
        return out;
    }

    // Dónde empieza el pensamiento con el que acaba el prompt: el índice de la última
    // marca de apertura de `ids` si detrás de ella solo hay espacios en blanco y, como
    // mucho, la marca de cierre (`<think>\n` pensando, `<think>\n\n</think>\n\n` sin
    // pensar). SIZE_MAX si no acaba así o si el modelo no tiene capas lineales.
    //
    // Las plantillas que quitan el razonamiento de los turnos ya contestados (Qwen 3.5 y
    // 3.6) reescriben el turno siguiente justo ahí: el prompt nuevo coincide con el KV
    // hasta esa marca y ya no después. Una caché se rebobina a cualquier puesto, pero el
    // estado recurrente vuelve a su copia más cercana por debajo, y sin una copia en ese
    // punto cada turno volvía al principio del anterior.
    size_t thinking_anchor(const std::vector<int32_t>& ids) const;
    int32_t forward_one(int32_t token, cudaStream_t stream);

    // Temperatura negativa: la del modelo, según el turno razone o no.
    SamplingConfig build_sampling(float temperature) const {
        const SamplingValues& model = M.info.sampling.of(turn_thinks);
        if (temperature < 0.0f) temperature = model.temperature;
        SamplingConfig c = temperature < 0.01f
            ? SamplingConfig::greedy()
            : SamplingConfig::creative(temperature, turn_topk > 0 ? turn_topk : model.top_k,
                                       turn_topp > 0.0f ? turn_topp : model.top_p);
        c.repetition_penalty = turn_rep > 0.0f ? turn_rep : model.repetition_penalty;
        c.frequency_penalty = M.cfg_freq;
        return c;
    }

    // El penalty jamás debe caer sobre tokens especiales: penalizar </think>
    // es lo que rompía el cierre del pensamiento en el oráculo.
    // Qwen3 pone sus especiales a partir de 151643; Qwen3.5, con otro vocabulario, a
    // partir de 248044. Con el corte de Qwen3 casi la mitad del vocabulario de Qwen3.5
    // se quedaría sin penalizar.
    bool penalizable(int32_t id) const {
        if (M.channels.active()) return id < 200000;   // Glimmer: desde <|begin_of_text|>
        return is_gemma4 || id < (arch.has_linear() ? 248044 : 151643);
    }
};

}  // namespace helios
