#pragma once

// Sesión de inferencia reutilizable — E1 del plan de evacuación cognitiva.
//
// Encapsula lo que SÍ pertenece a Héctor según la tabla de propiedad del plan:
// HNF, tokenizer, plantillas del modelo, KV, prefill, decode y sampling. Nada
// más. Aquí no hay identidad, memoria, perfiles, actos, registro social ni
// presupuestos cognitivos: los topes de tokens son parámetros mecánicos y
// quien decide sus valores es el llamante.
//
// `helios_chat` NO usa esta clase: sigue intacto como oráculo hasta que la
// ruta nueva demuestre paridad. Duplicar la composición durante la transición
// es deliberado — es más barato que arriesgar el oráculo contra el que se
// mide todo lo demás.

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "head_lora.hpp"
#include "chat_template.hpp"
#include "model_sampling.hpp"

namespace helios {

// ============================================================================
// MODELO COMPARTIDO
// ============================================================================
// Lo que se carga una vez y no pertenece a ninguna conversación: los pesos del
// HNF, el tokenizer, las plantillas, el grafo y sus buffers de trabajo, el
// adaptador visual. Cargarlo cuesta segundos y gigabytes de VRAM; el estado de
// una conversación cuesta un KV.
//
// La separación no es estética. Sin ella, "otra sesión" significa "otro
// proceso con el modelo entero otra vez", y eso pone un techo absurdo a
// cualquier cosa que necesite dos hilos de conversación sobre la misma GPU.
//
// Héctor NO sabe para qué se usa cada sesión. Aquí no hay reflexión, ni
// consolidación, ni chat: hay sesiones genéricas sobre unos pesos. Para qué
// sirve cada una lo decide quien llama.
class Qwen35VisionAdapter;
class Inkling2VisionAdapter;

class Model {
public:
    struct Config {
        std::string hnf_path;
        // Optional modality-only HNF (Gemma 4 12B unified image/audio embedders).
        std::string multimodal_hnf_path;
        // LoRA sueltas de la cabeza (carpetas PEFT), que se suman a la que traiga el HNF (head_lora.hpp).
        std::vector<std::string> lora_paths;
        uint32_t max_seq_len = 4096;
        // Ventana elegida al cargar según la VRAM libre (ver Model::load), con
        // max_seq_len ignorado. auto_max_seq_cap la limita; 0 = el techo del modelo.
        bool auto_max_seq_len = false;
        uint32_t auto_max_seq_cap = 0;
        float temperature = -1.0f;  // la de todos los turnos que no pidan otra; negativa: la del modelo
        bool use_cuda_graphs = true; // replay frente a ejecución normal para A/B
        bool use_split_attention = true; // solo geometrías/longitudes validadas; false para A/B
        bool use_coalesced_prefill = true; // geometrías Gemma validadas; false para A/B
        bool use_flash_decode = true;      // decode partido en la secuencia; false para A/B
        // Flash desde el primer token: el umbral se aplica al empezar el turno y
        // con 1024 los turnos cortos se quedaban con la referencia, que se frena
        // con el contexto (informe de 2026-12-07). Se deja para A/B.
        uint32_t flash_decode_min_seq = 0;
        bool use_gemm_prefill = true;      // atención de prefill con GEMMs de cuBLAS; false para A/B
        bool use_flash_prefill = true;     // atención de prefill fusionada (HD128, y HD256/512 de Gemma); false para A/B
    };

    // De dónde sale la ventana cuando la elige Model::load, en bytes.
    struct MemoryPlan {
        bool automatic = false;
        uint64_t total = 0;
        uint64_t free_after_weights = 0;  // VRAM libre con pesos y buffers ya cargados
        uint64_t reserve = 0;             // prefill, visión, sesión auxiliar y margen
        uint64_t kv = 0;                  // KV de la sesión principal con la ventana elegida
        uint32_t model_limit = 0;         // max_position_embeddings (0 si no consta)
        uint32_t cap = 0;                 // tope pedido (0 = ninguno)
    };

    struct Info {
        std::string architecture;
        uint32_t max_seq_len = 0;
        MemoryPlan memory;
        bool multimodal = false;
        std::string vision_adapter;   // vacío si no hay
        bool vision_dropped = false;  // el HNF trae visión, pero en esta carga no cupo en la VRAM
        // Plantilla Jinja que viaja en el HNF, tal cual, o vacía si el fichero no la
        // trae. El motor no la interpreta: es para el cliente que formatea el prompt.
        std::string chat_template;
        // Token inicial y final tal como los declara el tokenizer del HNF, en texto
        // (p. ej. "<bos>"). Vacíos si el tokenizer no los declara. Son los valores
        // de `bos_token` y `eos_token` que espera esa plantilla.
        std::string bos_token;
        std::string eos_token;
        // Las marcas entre las que este modelo razona antes de contestar, tal como
        // están en el tokenizer del HNF («<think>» y «</think>», o las de canal de
        // Gemma 4). `thinking_close` vacío: el modelo no razona. Son para el cliente,
        // que separa con ellas el razonamiento de la respuesta.
        std::string thinking_open;
        std::string thinking_close;
        // Cómo llama este modelo a herramientas (ver `ToolFormat`), sacado de la
        // plantilla y del tokenizer del HNF. `tool_syntax` vacío: no llama.
        std::string tool_syntax;
        std::string tool_call_open;
        std::string tool_call_close;
        std::string tool_response_open;
        std::string tool_response_close;
        // Las marcas del chat con las que el motor formatea (propiedades chat_* del HNF,
        // o las de su familia si no las trae), para el cliente que escribe el prompt.
        // `chat_image` y `chat_audio` vacíos: esta carga no admite esa clase de adjunto.
        std::string chat_turn_open, chat_turn_close, chat_assistant_role;
        std::string chat_assistant_thinking, chat_assistant_no_thinking;
        std::string chat_system_thinking, chat_system_no_thinking;
        std::string chat_image, chat_audio;
        // Con qué se muestrea lo que un turno no fija: lo que el fabricante publica (en
        // el HNF) y, lo que no dice, lo del motor.
        ModelSampling sampling;
        std::vector<LoraInfo> loras;  // las que están puestas, la del HNF primero
    };

    // Carga los pesos. Devuelve nullptr y llena `error` si no puede.
    static std::shared_ptr<Model> load(const Config& config, std::string* error);

    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Info& info() const;

    // Cuántas sesiones se han creado sobre estos pesos. Permite comprobar
    // desde fuera que de verdad se están compartiendo.
    size_t sessions_created() const;

private:
    Model();
    friend class InferenceSession;
    friend class Qwen35VisionAdapter;   // mete la imagen por las capas del texto
    friend class Inkling2VisionAdapter; // y la de Inkling 2, por su paso
    struct Impl;
    // Pasos de load: lo de los modelos del GraphBuilder (inference_model.cpp) y lo de Inkling 2,
    // que lleva su propio paso (inference_model_inkling2.cpp).
    static bool finish_graph_model(Impl& s, uint32_t layers, std::string* error);
    static bool plan_inkling2(Impl& s, const Config& config, uint32_t& window, std::string* error);
    static bool finish_inkling2(Impl& s, std::string* error);
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// SESIÓN
// ============================================================================
class InferenceSession {
public:
    // Los nombres de siempre siguen valiendo: quien ya usaba
    // InferenceSession::Config no tiene que cambiar nada.
    using Config = Model::Config;
    using ModelInfo = Model::Info;

    struct GenConfig {
        // Negativa: la del modelo (`Info::sampling`), según el turno razone o no.
        float temperature = -1.0f;
        // El resto del muestreo de este turno. 0 en cualquiera: el del modelo. top_k se recorta a 64. Con temperatura 0 no cuentan top_k ni
        // top_p; la penalización sí.
        int top_k = 0;
        float top_p = 0.0f;
        float repetition_penalty = 0.0f;
        int max_visible_tokens = 512;
        int max_thinking_tokens = 400;
        // Opt-in para adaptadores externos: prompt ya formateado y paradas token.
        // No interpreta herramientas ni decide qué acción debe ejecutarse.
        bool preformatted = false;
        bool close_turn = true;
        // Reaprovechar el prefijo que ya está en el KV en vez de reprocesarlo.
        // Con prompt preformateado el adaptador reenvía la conversación entera
        // cada vez: sin esto, la segunda generación de un turno vuelve a digerir
        // los cinco mil tokens que acaba de leer para añadir mil.
        bool reuse_prefix = false;
        std::vector<std::string> stop_tokens;
        // Tokens que, al emitirse, dejan el resto del turno en greedy. El adaptador
        // pone aquí el que abre una llamada a herramienta: la conversación puede
        // muestrearse con temperatura y los argumentos de la llamada salen exactos.
        std::vector<std::string> greedy_after_tokens;
        // El prompt termina con el pensamiento ya abierto (la plantilla de Qwen acaba en
        // «<think>\n»): lo que se genere hasta «</think>» es pensamiento. Se queda en el
        // texto visible, que es donde el adaptador lo separa, pero gasta de
        // max_thinking_tokens; agotado, el motor escribe él «</think>» y el modelo pasa
        // a contestar. Sin esto un razonamiento en bucle corría hasta el tope visible.
        bool thinking_open = false;
    };

    // Adjunto prestado: el motor recibe píxeles RGB8 ya decodificados o audio
    // PCM float32. PNG, JPEG o WebM no cruzan esta frontera — los decodifica
    // quien tenga librería para ello, que no es Héctor.
    struct ImageAttachment {
        const void* data = nullptr;
        size_t byte_size = 0;
        uint32_t width = 0, height = 0;
        size_t row_stride_bytes = 0;
        // Audio: mono PCM float32 a sample_rate. Los campos de imagen quedan a 0.
        bool audio = false;
        uint32_t sample_rate = 0, channels = 0;
    };

    enum class FinishReason { Eos, MaxTokens, Stop, Cancelled, ContextFull };
    static const char* finish_reason_name(FinishReason r);

    struct TurnStats {
        bool stopped_on_token = false;
        uint32_t prefill_tokens = 0;
        uint32_t generated_tokens = 0;
        uint32_t thinking_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        uint32_t cache_position_before = 0;
        uint32_t cache_position = 0;
        // Tokens que no hubo que volver a prefillear por estar ya en el KV.
        uint32_t prefill_reused = 0;
        // Si se vuelve a leer algo que ya estaba (64 tokens o más): dónde se aparta el prompt de lo que había en
        // el KV, con un poco del texto de cada lado. En una línea; vacío si no.
        std::string prompt_change;
        uint32_t decode_graph_captures = 0;
        uint32_t decode_graph_replays = 0;
        uint32_t decode_graph_fallbacks = 0;
        double queue_ms = 0.0;
        // Desde run_turn hasta el primer fragmento visible; -1 si no lo hubo.
        double first_token_ms = -1.0;
    };

    // Fragmento de texto VISIBLE, siempre UTF-8 completo: el protocolo lo
    // mete en una cadena JSON y un multibyte partido la invalidaría.
    using TextCallback = std::function<void(const std::string&)>;
    // Latido del pensamiento: solo el contador, nunca el contenido.
    using ThinkingCallback = std::function<void(uint32_t)>;
    // El prefill real, en cuanto termina y ANTES del primer fragmento: el
    // protocolo exige que su evento preceda a cualquier text_delta y con
    // cifras verdaderas, no ceros de relleno.
    using PrefillCallback = std::function<void(uint32_t tokens, double ms)>;
    // Progreso por tanda de texto completada; total excluye el prefijo reutilizado.
    // No sustituye al evento final on_prefill. Puede señalar cancel_flag.
    using PrefillProgressCallback =
        std::function<void(uint32_t processed, uint32_t total, double ms)>;

    InferenceSession();
    ~InferenceSession();
    InferenceSession(const InferenceSession&) = delete;
    InferenceSession& operator=(const InferenceSession&) = delete;

    // Carga un modelo SOLO para esta sesión. Sigue existiendo porque hay
    // llamantes de una sola conversación para los que montar un `Model`
    // aparte no aporta nada.
    bool load(const Config& config, std::string* error);

    // Se engancha a unos pesos ya cargados. Varias sesiones sobre el mismo
    // `Model` comparten VRAM y no comparten NADA de la conversación: cada una
    // tiene su KV, su muestreador y sus comandos de decode. El grafo CUDA
    // compartido se invalida y vuelve a capturar al comenzar cada turno.
    //
    // EN SERIE. Comparten los buffers de trabajo del grafo, así que dos turnos
    // a la vez se pisarían las activaciones. Un cerrojo interno los serializa:
    // si dos hilos entran a la vez, uno espera. Correr de verdad en paralelo
    // pide scratch por sesión, y eso todavía no está.
    // `max_seq_len` a 0 usa el del modelo. Una sesión auxiliar —preámbulos,
    // extracciones— no necesita la ventana entera y su KV cuesta VRAM.
    // Con `ring_owner`, usa los anillos deslizantes de esa sesión en vez de
    // reservar los suyos; ver save_rings.
    bool attach(std::shared_ptr<Model> model, std::string* error,
                uint32_t max_seq_len = 0, InferenceSession* ring_owner = nullptr);

    // Préstamo de anillos: el dueño los guarda en RAM antes del turno de quien
    // los toma prestados y los recupera al acabar. Entre medias el KV del dueño
    // no vale. Quien los toma también puede guardar los suyos al acabar y
    // recuperarlos antes de su turno siguiente (save_rings/restore_rings sobre
    // sí mismo): así conserva su KV y reaprovecha el prefijo. Si no tiene copia,
    // debe empezar con reset: su contenido anterior ya se ha sobrescrito.
    bool borrows_rings() const;
    bool save_rings();
    bool restore_rings();

    const ModelInfo& info() const;

    // Prefijo con el que esta sesión registra su KV en el motor. Dos sesiones
    // tienen prefijos distintos: es lo que impide que una escriba en el caché
    // de la otra.
    const std::string& kv_namespace() const;

    uint32_t cache_position() const;
    // Expertos que el decode ha tenido que leer de la RAM por no estar en la caché de
    // VRAM, acumulado de todas las sesiones del modelo. 0 si el modelo no lleva caché.
    uint64_t expert_ram_reads() const;
    void reset();
    // Para medir: vacía el KV, lee `ids` de uno en uno y devuelve el argmax tras cada
    // token (el de i predice el i+1). Va por el mismo camino que el decode, con la
    // colocación y la caché de expertos de la carga.
    // Con `on_logits`, además, los logits de cada posición desde `from` (en FP32, los de la posición
    // i predicen el token i+1), para medir la fidelidad con el texto forzado (compare_forced.py).
    std::vector<int32_t> argmax_each(const std::vector<int32_t>& ids, uint32_t from = 0,
                                     const std::function<void(uint32_t, const std::vector<float>&)>& on_logits = {});

    // Añade `messages` al KV y genera. Devuelve false y llena `error_code` /
    // `error` si el turno no pudo ejecutarse.
    //
    // Semántica del KV (§4 del protocolo): si falla ANTES de emitir texto
    // visible, se intenta volver a `cache_position_before`; si el anillo ya
    // perdió esa ventana, se vacía el KV y el llamante debe reenviar el historial.
    // Un error de ejecución visual también vacía el KV. La posición resultante
    // se devuelve en stats. Cancelar antes de ejecutar no cambia el KV. Durante
    // prefill se vuelve al inicio efectivo, o se vacía si el anillo lo perdió.
    // Durante decode se conserva lo generado y se respeta close_turn.
    // La cancelación visual se comprueba antes/después del adaptador; no
    // interrumpe su operación interna. Los callbacks se ejecutan bajo el cerrojo
    // del modelo: pueden señalar cancelación, pero no ejecutar/resetear sesiones.
    // `attachments` vacío = turno de solo texto. Si no hay adaptador visual
    // en el HNF, un turno con adjunto falla con `unsupported_attachment`.
    bool run_turn(const std::vector<ChatMessage>& messages,
                  const std::vector<ImageAttachment>& attachments,
                  const GenConfig& gen,
                  const TextCallback& on_text,
                  const ThinkingCallback& on_thinking,
                  const PrefillCallback& on_prefill,
                  const std::atomic<bool>& cancel_flag,
                  TurnStats* stats,
                  FinishReason* reason,
                  std::string* error_code,
                  std::string* error,
                  const PrefillProgressCallback& on_prefill_progress = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace helios
