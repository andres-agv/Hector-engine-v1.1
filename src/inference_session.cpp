#include "inference_session.hpp"
#include "linear_state.hpp"
#include "expert_cache.hpp"
#include "qwen35_vision.hpp"
#include "tool_format.hpp"

#include <mutex>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "engine.hpp"
#include "graph_builder.hpp"
#include "gemma4_kv_cache.hpp"
#include "gemma4_split.hpp"
#include "gemma4_validator.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include "hnf_loader.hpp"
#include "host_ram.hpp"
#include "htf_tokenizer.hpp"
#include "kv_cache.hpp"
#include "model_capabilities.hpp"
#include "multimodal_adapter.hpp"
#include "sampler.hpp"
#include "../kernels/kernels.hpp"

namespace helios {
namespace {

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
uint32_t max_prefill_tanda(const HnfLoader& loader, bool is_gemma4) {
    const bool image_block_only = loader.config().get<std::string>(
        "use_bidirectional_attention", "") == "vision";
    return is_gemma4 && loader.has_gemma4_vision_config() && !image_block_only
               ? kScratchTokens : kPrefillChunk;
}

// Ventana automática (Model::Config::auto_max_seq_len): lo que se deja fuera
// del KV al elegirla. Medido en el E4B el 29/10/2026, RTX 5070 Laptop:
// el primer prefill deja ~350 MiB reservados (cuBLAS y descompresión) que no
// dependen de la ventana, igual con 11k que con 126k tokens; la torre visual
// mapeada tiene un pico de 336 MiB. Margen para lo que ocupen otros procesos
// (en el sobremesa la misma GPU mueve los monitores). HELIOS_VRAM_RESERVA_MB
// sustituye la suma entera.
constexpr uint64_t kMiB = 1024ull * 1024;
constexpr uint64_t kReservaPrefill = 512 * kMiB;
constexpr uint64_t kReservaVision = 384 * kMiB;
constexpr uint64_t kMargenMinimo = 256 * kMiB;
constexpr uint32_t kVentanaAuxiliar = 4096;   // HexOS abre la auxiliar con 3072
constexpr uint32_t kPasoVentana = 1024;
constexpr uint32_t kVentanaMinima = 4096;
// Si ni la mínima cabe con la reserva entera: ventana corta y margen recortado.
// Las reservas de prefill y visión ya llevan ~200 MiB de holgura sobre lo medido.
// Medido el 06/12/2026: 9B con un juego abierto, 1356 MiB libres, --ctx 4000 iba bien.
constexpr uint32_t kVentanaApurada = 2048;
constexpr uint64_t kMargenApurado = 64 * kMiB;
constexpr uint32_t kVentanaSinLimite = 32768; // si el HNF no declara su máximo
// Ventana de un modelo que no cabe entero (repartido o con caché de expertos): ahí
// cada token de KV le quita sitio a los pesos, así que no se apura la VRAM.
constexpr uint32_t kVentanaAjustada = 8192;

// Un fragmento solo se emite cuando es UTF-8 completo. El protocolo lo mete
// en una cadena JSON, y un multibyte partido la invalida — ya nos mordió una
// vez en la UI con "cr??ticas".
size_t utf8_complete_prefix(const std::string& s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    // Retrocede hasta el inicio del último carácter.
    while (i > 0 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) i--;
    if (i == 0) return 0;
    unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    size_t len = (lead < 0x80) ? 1
               : ((lead & 0xE0) == 0xC0) ? 2
               : ((lead & 0xF0) == 0xE0) ? 3
               : ((lead & 0xF8) == 0xF0) ? 4 : 1;
    return (i - 1 + len <= n) ? n : i - 1;
}

float env_f(const char* k, float def) {
    const char* v = getenv(k);
    return v ? static_cast<float>(atof(v)) : def;
}
int env_i(const char* k, int def) {
    const char* v = getenv(k);
    return v ? atoi(v) : def;
}

// Declared before Engine in Model so the stream outlives every GPU resource.
struct OwnedStream {
    cudaStream_t handle = nullptr;
    ~OwnedStream() { if (handle) cudaStreamDestroy(handle); }
};

}  // namespace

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

// ============================================================================
// Estado COMPARTIDO: los pesos y todo lo que se deriva de ellos.
// ============================================================================
struct Model::Impl {
    OwnedStream compute_stream;
    EngineConfig engine_config;
    bool use_cuda_graphs = true;
    std::unique_ptr<Engine> engine;
    HnfLoader loader;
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
    struct ChatMarks {
        std::string turn_open = "<|im_start|>", turn_close = "<|im_end|>";
        std::string think_open = "<think>", think_close = "</think>";
        std::string assistant_thinking;                                  // tras «assistant\n», con presupuesto
        std::string assistant_no_thinking = "<think>\n\n</think>\n\n";     // y sin él
        std::string system_thinking, system_no_thinking;                 // un `system` al empezar (Qwen4)
    } chat;
    uint32_t max_seq_len = 4096;
    float base_temperature = 0.7f;

    // Parametros mecanicos del muestreo: se leen del entorno UNA vez, con los
    // pesos. Cada sesion se hace su propio muestreador a partir de ellos.
    float cfg_rep = 1.0f, cfg_freq = 0.0f, cfg_topp = 0.95f;
    int cfg_topk = 64;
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
// Visión de la familia Qwen3.5
// ============================================================================
// La torre (qwen35_vision.hpp) da un vector por cada bloque de 2×2 parches. Entran en el
// texto como tokens causales corrientes, así que van por las mismas capas que el texto: lo
// único distinto es que su entrada es el vector en vez de un embedding, y su posición, que
// es en tres ejes. El texto de antes y de después del marcador lo procesa la sesión.
class Qwen35VisionAdapter final : public MultimodalAdapter {
public:
    Qwen35VisionAdapter(Model::Impl& model, const Qwen35VisionConfig& config, uint32_t chunk)
        : M_(model), runner_(model.loader, config), chunk_(chunk) {
        if (cudaMalloc(&vectors_, size_t(config.max_tokens()) * config.out_hidden * sizeof(half)) != cudaSuccess) {
            vectors_ = nullptr;
            throw std::runtime_error("sin memoria para los vectores de la imagen");
        }
    }
    ~Qwen35VisionAdapter() override {
        M_.engine->activate();
        if (vectors_) cudaFree(vectors_);
    }

    const char* id() const override { return "helios.qwen35.vision.v1"; }
    MultimodalAdapterLimits limits() const override {
        return {attachment_kind_bit(AttachmentKind::ImageRgb8), 1, 1u << 20, size_t{300} * 1024 * 1024};
    }
    int32_t marker_token(AttachmentKind kind) const override {
        return kind == AttachmentKind::ImageRgb8 ? runner_.config().image_token : -1;
    }
    bool prefix_is_text() const override { return true; }

    bool prefill(const MultimodalTurnInput& turn, const KVCacheParams& cache,
                 MultimodalPrefillResult& result, std::string* error) override {
        result = {};
        const auto fail = [&](const std::string& why) { if (error) *error = why; return false; };
        if (turn.attachments.size() != 1 || turn.attachments.front().kind != AttachmentKind::ImageRgb8) {
            return fail("la visión de Qwen3.5 admite una imagen RGB8 por turno");
        }
        try {
            const TurnAttachment& image = turn.attachments.front();
            Engine& engine = *M_.engine;
            engine.activate();
            Qwen35ImageGrid grid;
            std::string why;
            if (!runner_.run({static_cast<const uint8_t*>(image.data), image.width, image.height, image.row_stride_bytes},
                             vectors_, grid, engine.config().stream, &why)) {
                return fail(why);
            }
            const uint32_t total = grid.tokens(), width = runner_.config().out_hidden;
            if (width != M_.model_config.hidden_size()) return fail("la torre visual no da vectores del ancho del texto");
            if (cache.max_cache_len == 0 || cache.cache_position + total + 8 >= cache.max_cache_len) {
                return fail("la imagen no cabe en el contexto restante");
            }
            // Todos los vectores comparten el «tiempo»; fila y columna cuentan desde donde
            // empieza la imagen.
            const int32_t start = int32_t(cache.cache_position) + turn.position_delta;
            for (uint32_t done = 0; done < total; done += chunk_) {
                const uint32_t n = std::min(chunk_, total - done), slot = cache.cache_position + done;
                std::vector<int32_t> rows(size_t(n) * 3);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t token = done + i;
                    rows[3 * i] = start;
                    rows[3 * i + 1] = start + int32_t(token / grid.columns);
                    rows[3 * i + 2] = start + int32_t(token % grid.columns);
                }
                const KVCacheParams here{cache.kv_prefix, slot, cache.max_cache_len};
                const auto put = [&](Engine& target) {
                    cudaMemcpy(target.tensors().at("_s.rope3").ptr, rows.data(), rows.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                };
                const size_t bytes = size_t(n) * width * sizeof(half);
                const half* source = vectors_ + size_t(done) * width;
                if (M_.arch.has_ple()) {
                    // Qwen4: la PLE de n-gramas lee los ids del paso. Por cada vector de la
                    // imagen va el token de imagen, como en la referencia.
                    TensorInfo& ids = engine.tensors().at("input_tokens");
                    ids.shape = {1, n};
                    const std::vector<int32_t> image(n, M_.arch.ple_params[3]);
                    if (cudaMemcpy(ids.ptr, image.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                        return fail("no pude dejar los ids de la imagen");
                    }
                }
                if (M_.split) {
                    M_.secondary_engine->activate();
                    put(*M_.secondary_engine);
                    CommandBuffer rest = M_.secondary_gb.build_span_layers(
                        *M_.secondary_engine, M_.model_config, M_.arch, M_.split_boundary, M_.arch.num_layers, 1, n, here);
                    engine.activate();
                    put(engine);
                    M_.split->update_device_cache_pos(int32_t(slot), int32_t(n));
                    CommandBuffer first = M_.gb.build_span_layers(engine, M_.model_config, M_.arch, 0, M_.split_boundary, 1, n, here);
                    const CommandBuffer head = M_.gb.build_head_only(M_.model_config, M_.arch, n);
                    if (cudaMemcpy(engine.tensors().at("_s.hidden").ptr, source, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        return fail("no pude dejar la imagen en la entrada del texto");
                    }
                    M_.split->run({first, rest, head});
                } else {
                    put(engine);
                    engine.update_device_cache_pos(slot, n);
                    CommandBuffer layers = M_.gb.build_span_layers(engine, M_.model_config, M_.arch, 0, M_.arch.num_layers, 1, n, here);
                    layers.append(M_.gb.build_head_only(M_.model_config, M_.arch, n));
                    if (cudaMemcpy(engine.tensors().at("_s.hidden").ptr, source, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                        return fail("no pude dejar la imagen en la entrada del texto");
                    }
                    engine.execute(layers);
                }
                engine.sync();
            }
            result.sequence_tokens = total;
            result.injected_tokens = total;
            result.attachment_count = 1;
            result.position_delta_change = int32_t(std::max(grid.rows, grid.columns)) - int32_t(total);
            return true;
        } catch (const std::exception& e) {
            return fail(e.what());
        }
    }

private:
    Model::Impl& M_;
    Qwen35VisionRunner runner_;
    uint32_t chunk_;
    half* vectors_ = nullptr;
};

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
const Model::Info& Model::info() const { return impl_->info; }
size_t Model::sessions_created() const { return impl_->sesiones; }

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
    KVCacheConfig kv_config;
    KVCache kv_cache;
    Gemma4KVCache gemma_kv_cache;
    Gemma4KVCache secondary_kv_cache;
    // Qwen3.5: el estado de las capas lineales, que no llevan caché. Con el modelo
    // repartido, la caché y el estado de las capas de la segunda GPU viven allí.
    LinearState linear;
    KVCache secondary_plain_cache;
    LinearState secondary_linear;
    std::vector<char> saved_rings;
    std::vector<char> secondary_saved_rings;
    Sampler sampler;
    SamplingConfig sample_config;
    CommandBuffer decode_cb;
    CommandBuffer decode_rest, decode_head;
    bool decode_cb_built = false;
    bool graph_unavailable = false;
    uint32_t graph_captures = 0, graph_replays = 0, graph_fallbacks = 0;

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

    ~Impl() {
        std::lock_guard<std::timed_mutex> lock(M.en_uso);
        engine->sync();
        invalidate_graphs();
        // External tensor views must not outlive this session's allocations.
        if (!kv_prefix.empty()) {
            linear.release(*engine);
            if (M.split && !is_gemma4) {
                // Lo reservado en la segunda GPU se libera con ella activa.
                M.secondary_engine->activate();
                secondary_linear.release(*M.secondary_engine);
                secondary_plain_cache.free();
                engine->activate();
            }
            // Todas las capas del modelo: con capas lineales la caché solo cubre las de
            // atención y sus nombres no son correlativos.
            for (uint32_t l = 0; l < arch.num_layers; ++l) {
                Engine& owner = M.split && l >= M.split_boundary ? *M.secondary_engine : *engine;
                const auto base = kv_prefix + ".layer" + std::to_string(l);
                owner.tensors().remove(base + ".k");
                owner.tensors().remove(base + ".v");
            }
        }
    }

    void invalidate_graphs() {
        if (M.split) {
            M.secondary_engine->activate();
            M.secondary_engine->invalidate_graph();
            engine->activate();
        }
        engine->invalidate_graph();
    }

    // Las mismas piezas de build_gemma4_forward_cached, cada una en su GPU.
    void build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest,
                     CommandBuffer& head) {
        const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
        if (!is_gemma4) {
            M.secondary_engine->activate();
            rest = M.secondary_gb.build_span_layers(*M.secondary_engine, model_config, arch,
                                                    M.split_boundary, arch.num_layers, 1, seq, params);
            engine->activate();
            first = gb.build_span_input(*engine, arch, "input_tokens", 1, seq);
            first.append(gb.build_span_layers(*engine, model_config, arch, 0, M.split_boundary, 1, seq, params));
            head = gb.build_head_only(model_config, arch, seq);
            return;
        }
        const Gemma4Config& gemma = loader.gemma4_config();
        M.secondary_engine->activate();
        rest = M.secondary_gb.build_gemma4_layers_cached(
            *M.secondary_engine, model_config, gemma, arch, M.split_boundary, arch.num_layers,
            1, seq, params);
        engine->activate();
        first = gb.build_gemma4_input(*engine, model_config, gemma, arch, "input_tokens", 1, seq);
        first.append(gb.build_gemma4_layers_cached(*engine, model_config, gemma, arch, 0,
                                                   M.split_boundary, 1, seq, params));
        head = gb.build_gemma4_head(model_config, gemma, arch, seq);
    }

    uint32_t position() const {
        return is_gemma4 ? gemma_kv_cache.position() : kv_cache.position();
    }
    void advance(uint32_t n) {
        if (is_gemma4) gemma_kv_cache.advance(n); else kv_cache.advance(n);
        published_position.store(position(), std::memory_order_relaxed);
    }
    void rewind(uint32_t p) {
        if (is_gemma4 && !gemma_kv_cache.rewind_to(p)) {
            clear(); // The required ring window has already been overwritten.
            return;
        }
        // Un estado recurrente no se deshace: se vuelve a la copia más cercana por debajo
        // y la sesión queda AHÍ, no en p. Quien llama mira position() después.
        if (linear.active() && p < position()) {
            sync_all();
            const std::optional<uint32_t> restored = linear.restore_at_or_before(p);
            if (secondary_linear.active()) {
                // Las dos se guardan a la vez, así que caen en la misma copia.
                M.secondary_engine->activate();
                const std::optional<uint32_t> other = secondary_linear.restore_at_or_before(p);
                engine->activate();
                if (other != restored) { clear(); return; }
            }
            if (!restored) { clear(); return; }
            p = *restored;
        }
        if (!is_gemma4) kv_cache.rewind_to(p);
        while (!rope_steps.empty() && rope_steps.back().first > p) {
            rope_delta = rope_steps.back().second;
            rope_steps.pop_back();
        }
        if (kv_tokens.size() > p) kv_tokens.resize(p);
        published_position.store(position(), std::memory_order_relaxed);
    }
    void clear() {
        if (is_gemma4) gemma_kv_cache.reset(); else kv_cache.reset();
        if (linear.active()) {
            sync_all();
            linear.reset();
            if (secondary_linear.active()) {
                M.secondary_engine->activate();
                secondary_linear.reset();
                engine->activate();
            }
        }
        kv_tokens.clear();
        kv_tracked = true;
        rope_delta = 0;
        rope_steps.clear();
        published_position.store(0, std::memory_order_relaxed);
    }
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
    void write_text_positions(uint32_t first, uint32_t n) {
        if (!arch.rope_axes3) return;
        std::vector<int32_t> rows(size_t(n) * 3);
        for (uint32_t i = 0; i < n; ++i) {
            rows[3 * i] = rows[3 * i + 1] = rows[3 * i + 2] = int32_t(first + i) + rope_delta;
        }
        write_positions(rows);
    }
    void write_positions(const std::vector<int32_t>& rows) {
        const auto put = [&](Engine& target) {
            cudaMemcpy(target.tensors().at("_s.rope3").ptr, rows.data(), rows.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice);
        };
        if (M.split) {
            M.secondary_engine->activate();
            put(*M.secondary_engine);
            engine->activate();
        }
        put(*engine);
    }
    // Un punto al que se podrá volver. Sin capas lineales no hace nada.
    void snapshot(bool anchor) {
        if (!linear.active()) return;
        sync_all();
        linear.save(position(), anchor);
        if (secondary_linear.active()) {
            M.secondary_engine->activate();
            secondary_linear.save(position(), anchor);
            engine->activate();
        }
    }
    // Con el modelo repartido, lo pendiente en las dos tarjetas.
    void sync_all() {
        if (M.split) {
            M.secondary_engine->activate();
            M.secondary_engine->sync();
            engine->activate();
        }
        engine->sync();
    }
    bool prefix_usable() const {
        return kv_tracked && kv_tokens.size() == position();
    }
    bool can_rewind(uint32_t p) const {
        return p <= position() && (!is_gemma4 || gemma_kv_cache.can_rewind_to(p));
    }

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
    std::vector<size_t> prefill_anchors(const std::vector<int32_t>& ids) const {
        std::vector<size_t> out;
        if (!linear.active()) return out;
        for (size_t i = ids.size(); i-- > 1 && out.size() < kTurnAnchors;) {
            if (ids[i] == turn_start) out.push_back(i);
        }
        const size_t think_at = thinking_anchor(ids);
        if (think_at != SIZE_MAX) out.push_back(think_at);
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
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
    size_t thinking_anchor(const std::vector<int32_t>& ids) const {
        if (!linear.active() || !think_open) return SIZE_MAX;
        const auto it = std::find(ids.rbegin(), ids.rend(), *think_open);
        if (it == ids.rend()) return SIZE_MAX;
        const size_t at = static_cast<size_t>(ids.rend() - it) - 1;
        constexpr size_t kMaxTail = 8;   // `<think>\n\n</think>\n\n` son 4 tokens
        if (ids.size() - at - 1 > kMaxTail) return SIZE_MAX;
        for (size_t i = at + 1; i < ids.size(); ++i) {
            if (think_close && ids[i] == *think_close) continue;
            const std::string piece = tokenizer->decode({ids[i]});
            if (piece.empty() || piece.find_first_not_of(" \t\r\n") != std::string::npos) return SIZE_MAX;
        }
        return at;
    }
    int32_t forward_one(int32_t token, cudaStream_t stream);

    SamplingConfig build_sampling(float temperature) const {
        SamplingConfig c = temperature < 0.01f
            ? SamplingConfig::greedy()
            : SamplingConfig::creative(temperature, M.cfg_topk, M.cfg_topp);
        c.repetition_penalty = M.cfg_rep;
        c.frequency_penalty = M.cfg_freq;
        return c;
    }

    // El penalty jamás debe caer sobre tokens especiales: penalizar </think>
    // es lo que rompía el cierre del pensamiento en el oráculo.
    // Qwen3 pone sus especiales a partir de 151643; Qwen3.5, con otro vocabulario, a
    // partir de 248044. Con el corte de Qwen3 casi la mitad del vocabulario de Qwen3.5
    // se quedaría sin penalizar.
    bool penalizable(int32_t id) const {
        return is_gemma4 || id < (arch.has_linear() ? 248044 : 151643);
    }
};

std::vector<int32_t> InferenceSession::Impl::encode(
        const std::vector<ChatMessage>& messages,
        const char* marcador, bool no_thinking,
        std::string* error_code, std::string* error) {
    // El adaptador busca su marcador dentro del turno ya formateado para
    // expandirlo a los soft tokens de la imagen. Sin él, el prefill visual
    // falla aunque los píxeles estén perfectos.
    std::vector<ChatMessage> msgs = messages;
    if (marcador) {
        for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
            if (it->role == "user") { it->content = marcador + ("\n" + it->content); break; }
        }
    }
    const std::vector<ChatMessage>& messages_ref = msgs;
    if (is_gemma4) {
        // Gemma 4 no admite un `system` nuevo entre turnos: su plantilla lo
        // fusiona con el primer user. En vez de inventarnos un encaje, se
        // rechaza y que E2 decida cómo entregar lo efímero.
        if (position() > 0) {
            for (const auto& m : messages_ref) {
                if (m.role == "system") {
                    *error_code = "unsupported_role_sequence";
                    *error = "Gemma 4 no admite un mensaje 'system' entre "
                             "turnos; solo al inicio de la sesión";
                    return {};
                }
            }
        }
        Gemma4ChatOptions options;
        options.add_generation_prompt = true;
        auto ids = tokenizer->encode(format_gemma4_chat(messages_ref, options),
                                     false, false);
        const int32_t bos = tokenizer->bos_token_id().value_or(2);
        if (position() > 0 && !ids.empty() && ids.front() == bos) {
            ids.erase(ids.begin());   // el BOS ya está en el KV
        }
        return ids;
    }

    std::vector<int32_t> ids;
    auto push = [&](const std::string& s) {
        auto seg = tokenizer->encode(s, false, false);
        ids.insert(ids.end(), seg.begin(), seg.end());
    };
    const auto turn = [&](const std::string& role, const std::string& content) {
        ids.push_back(turn_start);
        push(role + "\n" + content);
        ids.push_back(turn_end);
        push("\n");
    };
    // El Qwen4 empieza toda conversación con un `system` que dice cuánto razonar, antes de
    // cualquier otro: es lo que hace su codificador de referencia. Va en el primer turno de
    // la sesión; los siguientes llegan con la historia ya en el KV.
    const auto& chat = M.chat;
    const std::string& effort = no_thinking ? chat.system_no_thinking : chat.system_thinking;
    if (position() == 0 && !effort.empty()) turn("system", effort);
    for (const auto& m : messages_ref) turn(m.role, m.content);
    ids.push_back(turn_start);
    push("assistant\n");
    // Lo que la plantilla pone al empezar la respuesta. Sin pensar, cierra el pensamiento
    // (Qwen3.5/3.6: `<think>\n\n</think>\n\n`, Qwen4: `<think></think>`): sin ese bloque
    // el modelo lo abre él, el motor se lo cierra por presupuesto y la respuesta llega
    // precedida de saltos de línea. Con presupuesto, la del Qwen4 lo deja abierto.
    const std::string& start = no_thinking ? chat.assistant_no_thinking : chat.assistant_thinking;
    if (think_open && think_close && !start.empty()) push(start);
    return ids;
}

int32_t InferenceSession::Impl::forward_one(int32_t token, cudaStream_t stream) {
    auto* input_info = engine->tensors().get("input_tokens");
    input_info->shape = {1, 1};
    cudaMemcpy(input_info->ptr, &token, sizeof(int32_t), cudaMemcpyHostToDevice);
    uint32_t pos = position();
    if (is_gemma4) gemma_kv_cache.note_write_end(pos + 1);
    write_text_positions(pos, 1);
    if (M.split) M.split->update_device_cache_pos(pos, 1);
    else engine->update_device_cache_pos(pos, 1);

    if (M.split) {
        const Gemma4SplitForward::Parts parts{decode_cb, decode_rest, decode_head};
        if (!decode_cb_built) {
            build_split(1, pos, decode_cb, decode_rest, decode_head);
            decode_cb_built = true;
            M.split->run(parts);
            engine->sync();
        } else if (M.use_cuda_graphs && !graph_unavailable) {
            const bool replay = M.split->graphs_ready();
            M.split->replay(parts);
            if (M.split->graphs_ready()) {
                if (replay) ++graph_replays; else ++graph_captures;
            } else {
                ++graph_fallbacks;
                graph_unavailable = true; // do not retry the same failure per token
            }
        } else {
            M.split->run(parts);
        }
    } else if (!decode_cb_built) {
        if (is_gemma4) {
            const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
            decode_cb = gb.build_gemma4_forward_cached(
                *engine, model_config, loader.gemma4_config(), arch,
                "input_tokens", 1, 1, params);
        } else {
            decode_cb = gb.build_forward_cached(
                *engine, model_config, arch, "input_tokens", 1, 1,
                kv_prefix, pos, kv_config.max_seq_len);
        }
        decode_cb_built = true;
        engine->execute(decode_cb);
        engine->sync();
    } else if (M.use_cuda_graphs && !graph_unavailable) {
        const bool replay = engine->graph_ready();
        engine->execute_graph_replay(decode_cb);
        if (engine->graph_ready()) {
            if (replay) ++graph_replays; else ++graph_captures;
        } else {
            ++graph_fallbacks;
            graph_unavailable = true; // do not retry the same failure per token
        }
    } else {
        engine->execute(decode_cb);
    }
    advance(1);
    if (M.expert_cache) {
        // Lo que este token leyó de la RAM sube a la caché antes del siguiente.
        sync_all();
        M.expert_cache->after_token();
        if (M.secondary_expert_cache) {
            M.secondary_engine->activate();
            M.secondary_expert_cache->after_token();
            engine->activate();
        }
    }
    if (position() % LinearState::kEvery == 0) snapshot(false);
    if (kv_tracked) kv_tokens.push_back(token);
    auto* logits = gb.get_logits(*engine);
    return sampler.sample((const half*)logits->ptr, model_config.vocab_size(),
                          sample_config, stream);
}

std::optional<int32_t> InferenceSession::Impl::forward_batch(
        const std::vector<int32_t>& ids, cudaStream_t stream,
        const std::atomic<bool>& cancel, uint32_t& processed,
        const PrefillProgressCallback& on_progress, const std::vector<size_t>& anchors) {
    int32_t next = 0;
    size_t done = 0;
    size_t next_anchor = 0;   // la primera de `anchors` que falta por dejar
    while (next_anchor < anchors.size() && anchors[next_anchor] == 0) {
        snapshot(true);
        ++next_anchor;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto report = [&]() {
        processed = static_cast<uint32_t>(done);
        if (on_progress) on_progress(processed, static_cast<uint32_t>(ids.size()),
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count());
    };
    while (done < ids.size()) {
        if (cancel.load(std::memory_order_relaxed)) return std::nullopt;
        size_t n = std::min(static_cast<size_t>(kPrefillChunk), ids.size() - done);
        // La tanda se corta en el ancla para que el estado quede justo ahí.
        const bool anchor_left = next_anchor < anchors.size();
        if (anchor_left) n = std::min(n, anchors[next_anchor] - done);
        const bool to_anchor = anchor_left && done + n == anchors[next_anchor];
        if (to_anchor) {
            ++next_anchor;
            while (next_anchor < anchors.size() && anchors[next_anchor] <= done + n) ++next_anchor;
        }
        if (n == 1) {
            next = forward_one(ids[done], stream); done += 1;
            if (to_anchor) snapshot(true);
            report(); continue;
        }

        auto* input_info = engine->tensors().get("input_tokens");
        input_info->shape = {1, static_cast<uint32_t>(n)};
        cudaMemcpy(input_info->ptr, ids.data() + done, n * sizeof(int32_t),
                   cudaMemcpyHostToDevice);
        uint32_t pos = position();
        if (is_gemma4) gemma_kv_cache.note_write_end(pos + static_cast<uint32_t>(n));
        write_text_positions(pos, static_cast<uint32_t>(n));
        // Prefill mutates scratch views, including zero-copy QKV/gate splits.
        // The next decode must rebuild its views before capture or eager use.
        invalidate_graphs();
        decode_cb_built = false;
        CommandBuffer pcb;
        if (M.split) {
            CommandBuffer rest, head;
            M.split->update_device_cache_pos(int32_t(pos), int32_t(n));
            build_split(static_cast<uint32_t>(n), pos, pcb, rest, head);
            M.split->run({pcb, rest, head});
        } else if (is_gemma4) {
            const KVCacheParams params{kv_prefix, pos, kv_config.max_seq_len};
            pcb = gb.build_gemma4_forward_cached(
                *engine, model_config, loader.gemma4_config(), arch,
                "input_tokens", 1, static_cast<uint32_t>(n), params);
        } else {
            pcb = gb.build_forward_cached(
                *engine, model_config, arch, "input_tokens", 1,
                static_cast<uint32_t>(n), kv_prefix, pos, kv_config.max_seq_len);
        }
        if (!M.split) engine->execute(pcb);
        engine->sync();
        advance(static_cast<uint32_t>(n));
        snapshot(to_anchor);
        if (kv_tracked) kv_tokens.insert(kv_tokens.end(), ids.begin() + done,
                                         ids.begin() + done + n);
        if (to_anchor) {
            // La tanda del ancla nunca es la última: su muestreo no serviría de nada.
            done += n;
            report();
            continue;
        }
        auto* logits = gb.get_logits(*engine);
        next = sampler.sample((const half*)logits->ptr, model_config.vocab_size(),
                              sample_config, stream);
        done += n;
        report();
    }
    return cancel.load(std::memory_order_relaxed) ? std::nullopt
                                                : std::optional<int32_t>(next);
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

// ¿La tarjeta lee memoria paginable (un fichero mapeado)? Solo con el driver de Linux.
static bool pageable_memory_readable() {
    int device = 0, pageable = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device);
    }
    (void)cudaGetLastError();
    return pageable != 0;
}

// RAM que la carga del texto va a anclar en cada modo de los expertos (host_ram.hpp).
// `base`: las tablas de embeddings de solo consulta, más el mayor de esos tensores, que
// pasa por un búfer normal antes de anclarse; con HELIOS_EMBED_MMAP y un driver que lea
// memoria paginable no se ancla nada (son páginas del fichero bajo demanda). `full`: la
// copia completa de los expertos y su búfer de paso. `reserve`: la reserva con `slots`
// huecos (uno libre para los intercambios) y el búfer de 64 MiB con que se lee del fichero.
// `ring`: el anillo del modo mapeo, los que no están en VRAM de la capa más grande, y el
// mismo búfer de paso.
static ExpertMemoryNeeds expert_memory_needs(const HnfLoader& loader, uint32_t slots, uint32_t experts,
                                             uint32_t top_k) {
    ExpertMemoryNeeds needs;
    needs.can_map = pageable_memory_readable();
    const char* mapped = getenv("HELIOS_EMBED_MMAP");
    const bool embed_mapped = mapped && *mapped == '1' && needs.can_map;
    uint64_t base = 0, base_largest = 0, full_largest = 0;
    uint64_t ring_gate_up = 0, ring_down = 0;
    for (const TensorEntry& tensor : loader.tensors()) {
        if (tensor.block != "text_model" || !loader.tensor_lives_in_host_ram(tensor)) continue;
        if (loader.is_cached_expert(tensor)) {
            needs.full += tensor.size;
            full_largest = std::max<uint64_t>(full_largest, tensor.size);
            if (experts) needs.reserve += tensor.size / experts * (experts - (slots - 1));
            if (experts && slots < experts) {
                uint64_t& ring = tensor.name.find("gate_up") != std::string::npos ? ring_gate_up : ring_down;
                ring = std::max<uint64_t>(ring, tensor.size / experts * (experts - slots));
            }
        } else if (!(HnfLoader::is_ngram_table(tensor) ? needs.can_map || HnfLoader::ngram_table_mode() != HnfLoader::NgramTable::Pinned
                                                       : embed_mapped)) {
            // La tabla de n-gramas va mapeada salvo con HELIOS_PLE_TABLA=anclada; las de embeddings,
            // con HELIOS_EMBED_MMAP.
            base += tensor.size;
            base_largest = std::max<uint64_t>(base_largest, tensor.size);
        }
    }
    needs.base = base + base_largest;
    if (needs.full) {
        needs.full += full_largest;
        needs.reserve += uint64_t(64) << 20;
        needs.ring = ring_gate_up + ring_down + (uint64_t(64) << 20);
    }
    needs.can_reserve = slots > top_k && slots < experts;
    needs.can_ring = slots >= top_k && slots < experts && !loader.file_path().empty();
    return needs;
}

std::shared_ptr<Model> Model::load(const Config& config, std::string* error) {
    std::shared_ptr<Model> m(new Model());
    auto& s = *m->impl_;
    try {
        const cudaError_t stream_status = cudaStreamCreate(&s.compute_stream.handle);
        if (stream_status != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA stream: ") + cudaGetErrorString(stream_status));
        }
        s.engine_config.stream = s.compute_stream.handle;
        s.engine_config.use_split_attention = config.use_split_attention;
        s.engine_config.use_coalesced_prefill = config.use_coalesced_prefill;
        s.engine_config.use_flash_decode = config.use_flash_decode;
        s.engine_config.flash_decode_min_seq = config.flash_decode_min_seq;
        s.engine_config.use_gemm_prefill = config.use_gemm_prefill;
        s.engine_config.use_flash_prefill = config.use_flash_prefill;
        s.use_cuda_graphs = config.use_cuda_graphs;
        if (!s.loader.open(config.hnf_path)) {
            *error = "no pude abrir el HNF";
            return nullptr;
        }
        const uint32_t layers = s.loader.config().num_hidden_layers();
        // Ventana automática. Si con la mínima el modelo cabe entero en una tarjeta, la
        // ventana se elige más abajo, con los pesos ya cargados y la VRAM libre medida. Si
        // hay que repartirlo o tirar de caché de expertos, KV y pesos compiten por la misma
        // VRAM y el plan necesita la ventana ya: se fija una moderada (el tope puede bajarla).
        uint32_t plan_seq = config.max_seq_len;
        bool auto_window = config.auto_max_seq_len;
        if (auto_window) {
            const uint32_t limit = s.loader.config().get<uint32_t>("max_position_embeddings", 0);
            const Gemma4Placement roomy = gemma4_placement(s.loader, kVentanaMinima, kPrefillChunk,
                                                           max_prefill_tanda(s.loader, s.is_gemma4));
            if (roomy.fit == Gemma4Fit::Single && roomy.expert_cache_slots == 0 && !roomy.vision_dropped) {
                plan_seq = kVentanaMinima;
            } else {
                auto_window = false;
                plan_seq = kVentanaAjustada;   // el tope solo puede bajarla
                if (config.auto_max_seq_cap) plan_seq = std::min(plan_seq, config.auto_max_seq_cap);
                if (limit) plan_seq = std::min(plan_seq, limit);
                plan_seq = std::max(plan_seq, kVentanaMinima);
                std::cerr << "[modelo] ventana automática: el modelo no cabe entero, se fija en "
                          << plan_seq << " tokens" << std::endl;
            }
        }
        s.placement = gemma4_placement(s.loader, plan_seq, kPrefillChunk, max_prefill_tanda(s.loader, s.is_gemma4));
        if (s.placement.fit == Gemma4Fit::NoFit) {
            *error = "el modelo no cabe en las GPUs disponibles con un contexto de " +
                     std::to_string(plan_seq) + " tokens";
            return nullptr;
        }
        if (s.placement.vision_dropped) {
            std::cerr << "[modelo] la visión no cabe junto al texto: se abre solo el texto" << std::endl;
        }
        s.split_boundary = s.placement.boundary;
        // Si el modelo solo cabe con caché de expertos, los dos cargadores dejan la copia
        // completa de los expertos en RAM.
        s.loader.set_expert_cache_slots(s.placement.expert_cache_slots);
        s.secondary_loader.set_expert_cache_slots(s.placement.expert_cache_slots);
        // Lo que va a RAM se ancla, y anclar más de lo que hay no da un error: deja el
        // sistema sin memoria. Se mira antes de cargar nada y, con caché de expertos, se
        // elige dónde viven los que no están en VRAM según la RAM que hay (host_ram.hpp).
        {
            uint32_t experts = 0, top_k = 0;
            if (s.loader.has_gemma4_config()) {
                experts = s.loader.gemma4_config().moe_experts;
                top_k = s.loader.gemma4_config().moe_top_k;
            } else {
                experts = uint32_t(s.loader.config().get<int64_t>("moe_experts", 0));
                top_k = uint32_t(s.loader.config().get<int64_t>("moe_top_k", 0));
            }
            const uint32_t slots = s.placement.expert_cache_slots;
            const ExpertMemoryNeeds needs = expert_memory_needs(s.loader, slots, experts, top_k);
            const uint64_t available = host_ram_available();
            const uint64_t margin = host_ram_margin();
            // En Windows, además, lo anclado no puede pasar de la memoria compartida que el
            // sistema deja ver a la tarjeta. Con varias, la más pequeña.
            uint64_t shared_budget = 0;
            int devices = 0;
            if (cudaGetDeviceCount(&devices) == cudaSuccess) {
                for (int d = 0; d < devices; ++d) {
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
                    const uint64_t b = platform::gpu_shared_budget_bytes(
                        reinterpret_cast<const unsigned char*>(prop.luid));
                    if (b && (!shared_budget || b < shared_budget)) shared_budget = b;
                }
            }
            (void)cudaGetLastError();
            const uint64_t pin_limit = host_pin_limit(shared_budget);
            if (slots && needs.full) {
                const ExpertMemoryChoice choice = choose_expert_memory(
                    needs, available, host_ram_total(), margin, expert_memory_request(), pin_limit);
                if (!choice.ok) {
                    *error = choice.error;
                    return nullptr;
                }
                s.loader.set_expert_memory(choice.mode);
                s.secondary_loader.set_expert_memory(choice.mode);
                std::cerr << "[modelo] expertos fuera de VRAM: " << expert_memory_name(choice.mode) << ", "
                          << (choice.pinned >> 20) << " MiB anclados (copia completa " << (needs.full >> 20)
                          << ", reserva " << (needs.reserve >> 20) << "; disponibles " << (available >> 20)
                          << ", margen " << (margin >> 20);
                if (pin_limit) std::cerr << ", anclable " << (pin_limit >> 20);
                std::cerr << ")" << std::endl;
            } else if (pin_limit && needs.base > pin_limit) {
                *error = "el sistema no deja anclar tanto: este modelo deja " + std::to_string(needs.base >> 20) +
                         " MiB en RAM anclada y la tarjeta solo puede ver " + std::to_string(pin_limit >> 20) +
                         " MiB de memoria compartida";
                return nullptr;
            } else if (!host_ram_fits(needs.base)) {
                *error = "no hay RAM suficiente: este modelo deja " + std::to_string(needs.base >> 20) +
                         " MiB en RAM anclada y hay " + std::to_string(available >> 20) +
                         " MiB disponibles (se dejan " + std::to_string(margin >> 20) +
                         " MiB para el sistema)";
                return nullptr;
            }
        }
        // La segunda GPU hace falta con capas repartidas o con la torre allí sola.
        const bool second_gpu_used = s.split_active() || s.placement.vision == Gemma4VisionPlace::Secondary;
        if (second_gpu_used) s.engine_config.device = 0;
        s.engine = std::make_unique<Engine>(s.engine_config);
        kernels::register_all_kernels(*s.engine);
        if (second_gpu_used) {
            // Con el reparto forzado en un equipo de una sola tarjeta, los dos motores van
            // sobre ella (HELIOS_REPARTO_FORZADO, solo para pruebas).
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 1;
            const int second_device = devices >= 2 ? 1 : 0;
            const cudaError_t second_gpu = cudaSetDevice(second_device);
            const cudaError_t second_stream = second_gpu == cudaSuccess
                ? cudaStreamCreate(&s.secondary_stream.handle) : second_gpu;
            if (second_stream != cudaSuccess) {
                throw std::runtime_error(std::string("segunda GPU: ") + cudaGetErrorString(second_stream));
            }
            EngineConfig secondary_config = s.engine_config;
            secondary_config.device = second_device;
            secondary_config.stream = s.secondary_stream.handle;
            s.secondary_engine = std::make_unique<Engine>(secondary_config);
            kernels::register_all_kernels(*s.secondary_engine);
            s.engine->activate();
        }
        if (!s.split_active() && s.placement.vision == Gemma4VisionPlace::Secondary) {
            std::cerr << "[modelo] texto entero en GPU 0, visión en GPU 1" << std::endl;
        }
        if (s.split_active()) {
            if (s.split_boundary == 0) {
                std::cerr << "[modelo] todas las capas en GPU 1; embedding y cabeza en GPU 0" << std::endl;
            } else {
                std::cerr << "[modelo] capas 0-" << s.split_boundary - 1 << " en GPU 0, "
                          << s.split_boundary << "-" << layers - 1 << " en GPU 1" << std::endl;
            }
            s.secondary_engine->activate();
            if (!s.secondary_loader.open(config.hnf_path)) {
                *error = s.secondary_loader.last_error();
                return nullptr;
            }
            const uint32_t boundary = s.split_boundary;
            s.secondary_loader.set_tensor_filter([=](const TensorEntry& tensor) {
                return gemma4_tensor_in_span(tensor, boundary, layers, false);
            });
            if (!s.secondary_loader.load_block(BLOCK_TEXT_MODEL, *s.secondary_engine)) {
                *error = s.secondary_loader.last_error();
                return nullptr;
            }
            s.engine->activate();
            s.loader.set_tensor_filter([=](const TensorEntry& tensor) {
                return gemma4_tensor_in_span(tensor, 0, boundary, true);
            });
        }

        s.model_config = s.loader.config();
        if (!s.loader.load_block(BLOCK_TEXT_MODEL, *s.engine)) {
            *error = "no pude cargar el bloque de texto";
            return nullptr;
        }
        s.tokenizer = s.loader.tokenizer("text");
        if (!s.tokenizer) {
            *error = "el HNF no trae tokenizer embebido";
            return nullptr;
        }
        s.is_gemma4 = s.loader.has_gemma4_config();
        if (!s.is_gemma4) {
            const auto mark = [&](const char* key, std::string& value) {
                value = s.model_config.get<std::string>(key, value);
            };
            mark("chat_turn_open", s.chat.turn_open);
            mark("chat_turn_close", s.chat.turn_close);
            mark("chat_think_open", s.chat.think_open);
            mark("chat_think_close", s.chat.think_close);
            mark("chat_assistant_thinking", s.chat.assistant_thinking);
            mark("chat_assistant_no_thinking", s.chat.assistant_no_thinking);
            mark("chat_system_thinking", s.chat.system_thinking);
            mark("chat_system_no_thinking", s.chat.system_no_thinking);
        }

        auto ts = s.tokenizer->token_to_id(s.is_gemma4 ? "<|turn>" : s.chat.turn_open);
        auto te = s.tokenizer->token_to_id(s.is_gemma4 ? "<turn|>" : s.chat.turn_close);
        if (!ts || !te) {
            *error = "el modelo no trae tokens de turno canonicos";
            return nullptr;
        }
        s.turn_start = *ts;
        s.turn_end = *te;
        s.eos_id = s.tokenizer->eos_token_id().value_or(s.is_gemma4 ? 1 : 151645);
        if (!s.is_gemma4) {
            s.think_open = s.tokenizer->token_to_id(s.chat.think_open);
            s.think_close = s.tokenizer->token_to_id(s.chat.think_close);
        }
        s.max_seq_len = plan_seq;
        s.base_temperature = config.temperature;

        // El grafo y sus buffers de trabajo son del MODELO: los comparten
        // todas las sesiones, y por eso los turnos van en serie.
        // Repartido, cada motor solo ve sus capas. Gemma no necesita detectar nada; el
        // camino general detecta en la principal, que tiene la capa 0 y la primera de
        // atención (gemma4_placement lo garantiza), y se le dice cuántas son en total.
        s.arch = !s.split_active() ? s.gb.detect_architecture(*s.engine, "text", s.model_config)
               : s.is_gemma4 ? gemma4_split_arch(s.model_config.num_hidden_layers())
               : s.gb.detect_architecture(*s.engine, "text", s.model_config,
                                          s.model_config.num_hidden_layers());
        // Gemma lleva sus datos de MoE en su propia configuración: la caché los recibe en una
        // copia de la arquitectura, para no cambiar por qué camino se construye el grafo.
        ArchDescriptor cache_arch = s.arch;
        if (s.is_gemma4) {
            const Gemma4Config& gemma = s.loader.gemma4_config();
            cache_arch.moe_experts = gemma.moe_experts;
            cache_arch.moe_top_k = gemma.moe_top_k;
            cache_arch.num_layers = layers;
        }
        if (const uint32_t slots = s.placement.expert_cache_slots; slots && cache_arch.has_moe()) {
            s.arch.moe_cache_slots = cache_arch.moe_cache_slots = std::min(slots, cache_arch.moe_experts);
            s.expert_cache = std::make_unique<ExpertCache>(*s.engine, cache_arch, s.arch.moe_cache_slots, &s.loader);
            if (s.split_active()) {
                s.secondary_engine->activate();
                s.secondary_expert_cache = std::make_unique<ExpertCache>(*s.secondary_engine, cache_arch, s.arch.moe_cache_slots,
                                                                         &s.secondary_loader);
                s.engine->activate();
            }
            const size_t reserva = s.expert_cache->reserve_bytes() +
                (s.secondary_expert_cache ? s.secondary_expert_cache->reserve_bytes() : 0);
            std::cerr << "[modelo] caché de expertos: " << s.arch.moe_cache_slots << " de " << cache_arch.moe_experts
                      << " por capa en VRAM, el resto se lee de RAM";
            if (reserva) std::cerr << " (reserva anclada de " << reserva / (1024 * 1024) << " MB, uno de los huecos libre)";
            else std::cerr << " (" << expert_memory_name(s.loader.expert_memory()) << ")";
            std::cerr << std::endl;
        }
        if (s.is_gemma4 && s.loader.gemma4_config().has_flag(GEMMA4_EXT_FLAG_MOE)) {
            const auto problems = validate_gemma4_moe_tensors(
                s.loader.gemma4_config(), s.model_config.hidden_size(), s.loader.tensors());
            if (!problems.empty()) {
                *error = "HNF MoE incoherente: " + problems.front();
                return nullptr;
            }
        }
        // Gemma de solo texto nunca prefillea más de kPrefillChunk.
        // Conservar el techo multimodal para los demás caminos.
        const bool multimodal_file = !config.multimodal_hnf_path.empty();
        const uint32_t scratch_tokens = max_prefill_tanda(s.loader, s.is_gemma4);
        s.engine->tensors().allocate_and_register(
            "input_tokens", {1, scratch_tokens}, dtype::INT32());
        if (s.is_gemma4) {
            s.gb.allocate_gemma4_scratch(*s.engine, s.model_config,
                                         s.loader.gemma4_config(), s.arch,
                                         1, scratch_tokens);
            if (s.split_active()) {
                s.secondary_engine->activate();
                s.secondary_gb.allocate_gemma4_scratch(*s.secondary_engine, s.model_config,
                                                       s.loader.gemma4_config(), s.arch,
                                                       1, scratch_tokens);
                s.engine->activate();
                s.split = std::make_unique<Gemma4SplitForward>(*s.engine, *s.secondary_engine, "_s.hidden");
            }
        } else {
            s.gb.allocate_scratch(*s.engine, s.model_config, s.arch,
                                  1, scratch_tokens);
            if (s.split_active()) {
                s.secondary_engine->activate();
                s.secondary_gb.allocate_scratch(*s.secondary_engine, s.model_config, s.arch, 1, scratch_tokens);
                s.engine->activate();
                // Con hyper-connections (Qwen4) lo que pasa de una GPU a otra son las corrientes.
                s.split = std::make_unique<Gemma4SplitForward>(*s.engine, *s.secondary_engine,
                                                               s.arch.has_hc() ? "_s.hc" : "_s.hidden");
            }
        }

        // Sin penalización de repetición por defecto, en ninguna familia. Hasta el 19/11 lo
        // que no era Gemma 4 heredaba la del oráculo (1,15 y 0,1 por frecuencia). Con el
        // Qwen3.6 35B dirigido en greedy por HexOS cortaba el turno a media palabra («Voy a
        // proponer la versión correg»): la ventana arrastra el código de la llamada anterior,
        // los tokens corrientes quedan castigados y <|im_end|>, que nunca se penaliza, gana.
        // Quien la quiera la pide con HELIOS_REP / HELIOS_FREQ.
        s.cfg_rep  = env_f("HELIOS_REP", 1.0f);
        s.cfg_freq = env_f("HELIOS_FREQ", 0.0f);
        s.penalty_window = env_i("HELIOS_WINDOW", 384);
        std::cerr << "[modelo] muestreo: repetición " << s.cfg_rep << ", frecuencia " << s.cfg_freq
                  << ", ventana " << s.penalty_window << std::endl;
        s.cfg_topk = env_i("HELIOS_TOPK", s.is_gemma4 ? 64 : 50);
        s.cfg_topp = env_f("HELIOS_TOPP", s.is_gemma4 ? 0.95f : 0.9f);
        s.seed = env_i("HELIOS_SEED", 0);

        const ModelCapabilities caps = inspect_model_capabilities(s.loader);
        const auto* vision = caps.find(ModelModality::Vision);
        // Solo si el plan le encontró sitio: si no, el modelo abre con texto y no anuncia visión.
        if (vision && vision->status == AdapterStatus::RuntimeReady &&
            s.placement.vision != Gemma4VisionPlace::None) {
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
                    CommandBuffer rest = s.secondary_gb.build_gemma4_layers_cached(
                        *s.secondary_engine, s.model_config, gemma, s.arch, s.split_boundary,
                        s.arch.num_layers, 1, seq, cache, block);
                    s.engine->activate();
                    input.append(s.gb.build_gemma4_layers_cached(
                        *s.engine, s.model_config, gemma, s.arch, 0, s.split_boundary,
                        1, seq, cache, block));
                    const CommandBuffer head = s.gb.build_gemma4_head(s.model_config, gemma, s.arch, seq);
                    s.split->run({input, rest, head});
                    s.engine->sync();
                };
            }
            s.multimodal = create_multimodal_adapter(
                vision->adapter_id, *s.engine, s.loader, s.gb, s.arch,
                scratch_tokens, &adapter_error, std::move(placement));
            if (!s.multimodal) {
                *error = "no pude crear el adaptador visual: " + adapter_error;
                return nullptr;
            }
        }
        // Qwen3.5: su torre no pasa por los adaptadores de Gemma; se reconoce por las
        // propiedades que deja el conversor y no ocupa VRAM hasta que llega una imagen.
        if (!s.multimodal && !s.is_gemma4 && s.loader.has_block(BLOCK_VISION)) {
            Qwen35VisionConfig vision_config;
            if (vision_config.read(s.model_config)) {
                s.multimodal = std::make_unique<Qwen35VisionAdapter>(s, vision_config, scratch_tokens);
                std::cerr << "[modelo] visión Qwen3.5: hasta " << vision_config.max_tokens()
                          << " puestos por imagen, pesos fuera de la VRAM" << std::endl;
            }
        }
        if (multimodal_file) {
            if (s.multimodal) {
                *error = "el HNF de texto ya trae visión; sobra --multimodal";
                return nullptr;
            }
            if (!s.modality_loader.open(config.multimodal_hnf_path)) {
                *error = "no pude abrir el HNF multimodal: " + s.modality_loader.last_error();
                return nullptr;
            }
            std::string adapter_error;
            s.multimodal = create_gemma4_unified_adapter(
                *s.engine, s.loader, s.modality_loader, s.gb, s.arch,
                scratch_tokens, &adapter_error);
            if (!s.multimodal) {
                *error = "no pude crear el adaptador multimodal: " + adapter_error;
                return nullptr;
            }
        }
        if (auto_window) {
            // Pesos, buffers y adaptadores ya están en VRAM: lo que queda libre
            // es lo que hay de verdad para el KV, monitores y otros procesos incluidos.
            const uint32_t tanda = max_prefill_tanda(s.loader, s.is_gemma4);
            const uint32_t kv_heads = s.model_config.num_key_value_heads();
            auto kv_bytes = [&](uint32_t n) -> uint64_t {
                if (s.is_gemma4) {
                    return Gemma4KVCache::bytes_required(s.loader.gemma4_config(),
                                                         kv_heads, 1, n, tanda);
                }
                // Solo las capas con KV: en la familia Qwen3.5 las lineales llevan un estado
                // fijo, ya reservado (3 de cada 4 capas en el 9B).
                uint64_t cached = 0;
                for (uint32_t l = 0; l < s.arch.num_layers; ++l) cached += s.arch.is_linear(l) ? 0 : 1;
                return 2ull * cached * kv_heads * s.model_config.head_dim() * n * sizeof(half);
            };
            size_t libre = 0, total = 0;
            if (cudaMemGetInfo(&libre, &total) != cudaSuccess) {
                *error = "no pude medir la VRAM libre para elegir la ventana";
                return nullptr;
            }
            uint64_t reserva = kReservaPrefill + (s.multimodal ? kReservaVision : 0) +
                               kv_bytes(kVentanaAuxiliar) +
                               std::max<uint64_t>(kMargenMinimo, (uint64_t)total * 3 / 100);
            const char* reserva_env = getenv("HELIOS_VRAM_RESERVA_MB");
            const bool reserva_fija = reserva_env && *reserva_env;
            if (reserva_fija) reserva = strtoull(reserva_env, nullptr, 10) * kMiB;
            const uint32_t limite = s.model_config.get<uint32_t>("max_position_embeddings", 0);
            uint32_t techo = limite ? limite : kVentanaSinLimite;
            if (config.auto_max_seq_cap) techo = std::min(techo, config.auto_max_seq_cap);
            techo -= techo % kPasoVentana;
            uint32_t elegida = 0;
            for (uint32_t n = techo; n >= kVentanaMinima; n -= kPasoVentana) {
                if (kv_bytes(n) + reserva <= libre) {
                    elegida = n;
                    break;
                }
            }
            // Con la tarjeta apurada (un juego abierto) es mejor una ventana corta que no
            // cargar: se quita la reserva de la ventana auxiliar y se recorta el margen, y
            // se prueba de kVentanaMinima hacia abajo. Lo que necesita el prefill (y la
            // visión) se respeta siempre. Con HELIOS_VRAM_RESERVA_MB manda esa reserva.
            const uint64_t apurada = kReservaPrefill + (s.multimodal ? kReservaVision : 0) + kMargenApurado;
            if (!elegida && !reserva_fija) {
                for (uint32_t n = std::min(techo, kVentanaMinima); n >= kVentanaApurada; n -= kPasoVentana) {
                    if (kv_bytes(n) + apurada <= libre) {
                        elegida = n;
                        reserva = apurada;
                        std::cerr << "[modelo] AVISO: la VRAM va justa; ventana reducida a " << n
                                  << " tokens sin reserva para la ventana auxiliar" << std::endl;
                        break;
                    }
                }
            }
            if (!elegida) {
                *error = "no cabe una ventana de " + std::to_string(reserva_fija ? kVentanaMinima : kVentanaApurada) +
                         " tokens: quedan " + std::to_string(libre / kMiB) +
                         " MiB libres con el modelo cargado y la reserva es de " +
                         std::to_string((reserva_fija ? reserva : apurada) / kMiB) + " MiB";
                return nullptr;
            }
            s.max_seq_len = elegida;
            s.info.memory = Model::MemoryPlan{true, total, libre, reserva, kv_bytes(elegida),
                                              limite, config.auto_max_seq_cap};
            std::cerr << "[modelo] ventana automática: " << elegida << " tokens (libres "
                      << libre / kMiB << " MiB, reserva " << reserva / kMiB << " MiB, KV "
                      << kv_bytes(elegida) / kMiB << " MiB)" << std::endl;
        }
        s.info.architecture = caps.text_architecture;
        s.info.max_seq_len = s.max_seq_len;
        // Solo se anuncia lo que el ejecutable puede cumplir de verdad.
        if (s.multimodal) s.info.vision_adapter = s.multimodal->id();
        s.info.multimodal = (s.multimodal != nullptr);
        s.info.vision_dropped = s.placement.vision_dropped;
        s.info.chat_template = s.loader.chat_template();
        if (const auto id = s.tokenizer->bos_token_id()) s.info.bos_token = s.tokenizer->id_to_token(*id);
        if (const auto id = s.tokenizer->eos_token_id()) s.info.eos_token = s.tokenizer->id_to_token(*id);
        // Se anuncia lo que hay en el tokenizer: sin la marca que cierra, no razona.
        {
            const std::string open = s.is_gemma4 ? "<|channel>" : s.chat.think_open;
            const std::string close = s.is_gemma4 ? "<channel|>" : s.chat.think_close;
            if (s.tokenizer->token_to_id(close)) {
                s.info.thinking_close = close;
                if (s.tokenizer->token_to_id(open)) s.info.thinking_open = open;
            }
        }
        // Y cómo llama a herramientas, si su plantilla sabe ofrecérselas.
        {
            const ToolFormat tools = detect_tool_format(
                s.info.chat_template,
                [&](const std::string& token) { return s.tokenizer->token_to_id(token).has_value(); });
            s.info.tool_syntax = tools.syntax;
            s.info.tool_call_open = tools.call_open;
            s.info.tool_call_close = tools.call_close;
            s.info.tool_response_open = tools.response_open;
            s.info.tool_response_close = tools.response_close;
        }
        return m;
    } catch (const std::exception& e) {
        *error = e.what();
        return nullptr;
    }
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

bool InferenceSession::run_turn(const std::vector<ChatMessage>& messages,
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
                                const PrefillProgressCallback& on_prefill_progress) {
    // Las sesiones comparten los buffers de trabajo del grafo: dos turnos a la
    // vez se pisarian los activaciones. Se serializan. Es una espera, no una
    // corrupcion — y cuando el scratch sea por sesion, esta linea se cae sola.
    using clock = std::chrono::steady_clock;
    const auto started = clock::now();
    *stats = TurnStats{};
    *reason = FinishReason::Eos;
    error_code->clear();
    error->clear();
    std::unique_lock<std::timed_mutex> en_serie(impl_->M.en_uso, std::defer_lock);
    for (;;) {
        if (cancel_flag.load(std::memory_order_relaxed)) {
            *reason = FinishReason::Cancelled;
            stats->cache_position_before = stats->cache_position = cache_position();
            stats->queue_ms = std::chrono::duration<double, std::milli>(clock::now() - started).count();
            return true;
        }
        if (en_serie.try_lock_for(std::chrono::milliseconds(5))) break;
    }
    stats->queue_ms = std::chrono::duration<double, std::milli>(clock::now() - started).count();
    auto& s = *impl_;
    const uint32_t antes = s.position();
    stats->cache_position_before = stats->cache_position = antes;
    if (cancel_flag.load(std::memory_order_relaxed)) {
        *reason = FinishReason::Cancelled;
        return true;
    }
    // Engine owns a single executable graph. Rebind it at every turn so no
    // session can replay another session's KV pointers or stale scratch shapes.
    s.invalidate_graphs();
    s.decode_cb_built = false;
    s.graph_unavailable = false;
    s.graph_captures = s.graph_replays = s.graph_fallbacks = 0;
    struct GraphStatsGuard {
        Impl& session;
        TurnStats& stats;
        ~GraphStatsGuard() {
            stats.decode_graph_captures = session.graph_captures;
            stats.decode_graph_replays = session.graph_replays;
            stats.decode_graph_fallbacks = session.graph_fallbacks;
        }
    } graph_stats{s, *stats};
    stats->cache_position_before = antes;
    stats->cache_position = antes;
    stats->stopped_on_token = false;

    std::vector<int32_t> stops;
    for (const auto& token : gen.stop_tokens) {
        auto id = s.tokenizer->token_to_id(token);
        if (!id) {
            *error_code = "invalid_stop_token"; *error = "token de parada inexistente";
            return false;
        }
        stops.push_back(*id);
    }
    std::vector<int32_t> greedy_after;
    for (const auto& token : gen.greedy_after_tokens) {
        auto id = s.tokenizer->token_to_id(token);
        if (!id) {
            *error_code = "invalid_greedy_token"; *error = "token de greedy inexistente";
            return false;
        }
        greedy_after.push_back(*id);
    }
    if (gen.preformatted && messages.size() != 1) {
        *error_code = "invalid_preformatted";
        *error = "prompt preformateado requiere exactamente un mensaje";
        return false;
    }
    // Un turno lleva adjuntos de una sola clase: imagen o audio.
    const bool audio = !attachments.empty() && attachments.front().audio;
    for (const auto& a : attachments) {
        if (a.audio != audio) {
            *error_code = "mixed_attachments";
            *error = "un turno no puede mezclar imagen y audio";
            return false;
        }
    }
    const AttachmentKind kind = audio ? AttachmentKind::AudioPcmF32 : AttachmentKind::ImageRgb8;
    // Sin preformatear, el último mensaje de la persona lleva un marcador por adjunto.
    std::string marcadores;
    for (size_t i = 0; i < attachments.size(); ++i) {
        if (i) marcadores += "\n";
        marcadores += audio ? "<|audio|>" : "<|image|>";
    }
    std::vector<int32_t> ids = gen.preformatted
        ? s.tokenizer->encode(messages[0].content, false, false)
        : s.encode(messages, attachments.empty() ? nullptr : marcadores.c_str(),
                   gen.max_thinking_tokens <= 0, error_code, error);
    if (ids.empty()) {
        if (error_code->empty()) {
            *error_code = "empty_turn";
            *error = "los mensajes no produjeron tokens";
        }
        return false;   // nada tocado: el KV sigue donde estaba
    }
    if (!attachments.empty() && !s.multimodal) {
        *error_code = "unsupported_attachment";
        *error = "este modelo no declara adaptador multimodal";
        return false;
    }
    if (gen.preformatted && !attachments.empty() && s.multimodal->marker_token(kind) < 0) {
        *error_code = "unsupported_attachment";
        *error = audio ? "el modelo no admite audio" : "el modelo no declara configuracion visual";
        return false;
    }
    // Reaprovechar lo ya procesado. Se compara en TOKENS y no en texto: partir la
    // cadena y tokenizar cada trozo aparte puede dar tokens distintos en la
    // costura, y ese error no se ve, se nota semanas después. Aquí se tokeniza el
    // prompt entero igual que siempre y solo se deja de alimentar el prefijo que
    // ya coincide, retrocediendo el KV a donde dejan de parecerse.
    if (cancel_flag.load(std::memory_order_relaxed)) {
        *reason = FinishReason::Cancelled;
        return true;
    }
    uint32_t reutilizados = 0;
    if (gen.preformatted && gen.reuse_prefix && s.prefix_usable()) {
        // `puesto[i]` es el puesto del KV donde empieza el token i del prompt. Coincide
        // con i hasta el primer adjunto ya procesado, que ocupa muchos puestos para un
        // solo marcador del prompt (ver `kKvFill`).
        std::vector<uint32_t> puesto;
        size_t en_kv = 0;
        while (puesto.size() < ids.size() && en_kv < s.kv_tokens.size() &&
               s.kv_tokens[en_kv] == ids[puesto.size()]) {
            puesto.push_back(static_cast<uint32_t>(en_kv));
            ++en_kv;
            while (en_kv < s.kv_tokens.size() && s.kv_tokens[en_kv] == Impl::kKvFill) ++en_kv;
        }
        size_t comun = puesto.size();
        // Keep the final token for forward when the entire prompt matches.
        // Validate the actual target before discarding any input IDs.
        if (comun == ids.size() && comun > 0) --comun;
        // Dejar el KV vacío no aporta nada y complica el resto; con cero comunes
        // se reinicia como siempre.
        const uint32_t destino = comun < puesto.size() ? puesto[comun] : static_cast<uint32_t>(en_kv);
        if (comun > 0 && s.can_rewind(destino)) {
            s.rewind(destino);
            // Con capas lineales el rebobinado cae en la copia del estado más cercana, que
            // puede quedar antes del destino: solo se da por procesado lo que hay de verdad.
            // Si cae en mitad de un adjunto no hay token del prompt que empiece ahí.
            if (s.position() != destino) {
                const auto at = std::lower_bound(puesto.begin(), puesto.begin() + static_cast<long>(comun),
                                                 s.position());
                if (at != puesto.begin() + static_cast<long>(comun) && *at == s.position()) {
                    comun = static_cast<size_t>(at - puesto.begin());
                } else {
                    s.clear();
                    comun = 0;
                }
            }
            ids.erase(ids.begin(), ids.begin() + static_cast<long>(comun));
            reutilizados = s.position();
        } else {
            s.clear();
        }
    }
    // Con prompt preformateado el marcador lo coloca quien renderiza la plantilla,
    // y aquí ya no hay mensajes que anotar. Se comprueba en vez de suponerlo: sin
    // marcador el prefill visual falla en silencio aunque los pixeles esten bien, y
    // un marcador sin adjunto entraría como un token cualquiera. Los marcadores del
    // prefijo que se reaprovecha no cuentan: sus adjuntos ya están en el KV.
    if (gen.preformatted && s.multimodal) {
        for (const AttachmentKind k : {AttachmentKind::ImageRgb8, AttachmentKind::AudioPcmF32}) {
            const int32_t marker = s.multimodal->marker_token(k);
            if (marker < 0) continue;
            const size_t marcadores = static_cast<size_t>(std::count(ids.begin(), ids.end(), marker));
            const size_t esperados = (!attachments.empty() && k == kind) ? attachments.size() : 0;
            if (marcadores != esperados) {
                *error_code = "image_marker_mismatch";
                *error = "el prompt preformateado trae " + std::to_string(marcadores) +
                         (k == AttachmentKind::AudioPcmF32 ? " marcadores de audio" : " marcadores de imagen") +
                         " que no están ya en el contexto y el turno " +
                         std::to_string(esperados) + " adjuntos";
                stats->cache_position = s.position();
                return false;
            }
        }
    }
    stats->prefill_reused = reutilizados;
    const uint32_t base = s.position();
    // El principio del turno es a donde se vuelve si se cancela o falla.
    s.snapshot(true);
    stats->cache_position_before = base;
    stats->cache_position = base;
    if (base + ids.size() + 8 >= s.kv_config.max_seq_len) {
        *error_code = "context_full";
        *error = "el turno no cabe en el contexto restante";
        return false;
    }

    // Config MECÁNICA COMPLETA por turno: reconstruirla evita que un turno
    // greedy deje al siguiente creativo corriendo en greedy.
    s.sample_config = s.build_sampling(gen.temperature);

    cudaStream_t stream = s.M.engine_config.stream;
    std::string visible, pending;
    uint32_t visible_tokens = 0, thinking = 0, generated = 0;
    // Con el formato propio, el prompt puede dejar abierto el pensamiento (con presupuesto,
    // `<think>` en el Qwen4 y `<think>\n` en un Qwen3.5 convertido con sus marcas): el
    // modelo ya no escribe la marca y el turno empieza pensando.
    const std::string& start = gen.max_thinking_tokens <= 0 ? s.M.chat.assistant_no_thinking
                                                            : s.M.chat.assistant_thinking;
    bool in_think = !gen.preformatted && !s.is_gemma4 && s.think_open && s.think_close &&
                    start.find(s.M.chat.think_open) != std::string::npos &&
                    start.find(s.M.chat.think_close) == std::string::npos;
    bool think_cut = false;
    // Pensamiento que venía abierto en el prompt: visible, pero con presupuesto.
    bool inline_think = gen.thinking_open && s.think_close.has_value();
    *reason = FinishReason::Eos;

    // Volcar la cola pendiente sin dejar UTF-8 a medias: lo incompleto se
    // sustituye por U+FFFD porque emitirlo crudo invalidaría la cadena JSON.
    auto flush_pending = [&]() {
        if (pending.empty()) return;
        size_t cut = utf8_complete_prefix(pending);
        std::string chunk = pending.substr(0, cut);
        if (cut < pending.size()) chunk += "\xEF\xBF\xBD";
        pending.clear();
        if (!chunk.empty()) {
            visible += chunk;
            if (stats->first_token_ms < 0) stats->first_token_ms =
                std::chrono::duration<double, std::milli>(clock::now() - started).count();
            if (on_text) on_text(chunk);
        }
    };

    try {
        auto t0 = clock::now();
        int32_t next = 0;
        bool prefill_cancelled = cancel_flag.load(std::memory_order_relaxed);
        // Donde el turno siguiente puede apartarse de este: inicios de turno y, si su
        // plantilla quita el pensamiento, la marca de pensamiento.
        const std::vector<size_t> anchors = s.prefill_anchors(ids);
        if (!prefill_cancelled && !attachments.empty()) {
            // Los adaptadores admiten un adjunto por llamada, así que el prompt se
            // recorre de marcador en marcador: el texto que hay antes de cada uno y
            // después el adjunto. La sesión solo avanza su posición lógica cuando la
            // llamada tuvo éxito.
            //
            // Si lo que rodea al marcador es texto causal (Gemma 4 12B, Qwen 3.5),
            // solo el marcador pasa por el adaptador y todo el texto va por el prefill
            // normal. Si no, el adaptador se lleva también el texto cercano a su
            // marcador (y, con el último, el que queda detrás), pero no el lejano: su
            // scratch no da para una conversación entera reenviada.
            constexpr size_t kNear = 512;
            const int32_t marker = s.multimodal->marker_token(kind);
            const bool text_apart = s.multimodal->prefix_is_text();
            size_t from = 0;
            uint32_t fed = 0;
            for (size_t k = 0; k < attachments.size() && !prefill_cancelled; ++k) {
                const bool last = k + 1 == attachments.size();
                const auto at = marker < 0 ? ids.end()
                    : std::find(ids.begin() + static_cast<long>(from), ids.end(), marker);
                if (at == ids.end()) {
                    *error_code = "image_marker_mismatch";
                    *error = "el turno trae " + std::to_string(attachments.size()) +
                             " adjuntos y solo " + std::to_string(k) + " marcadores para ellos";
                    if (s.position() != base) s.rewind(base);
                    stats->cache_position = s.position();
                    return false;
                }
                const size_t pos = static_cast<size_t>(at - ids.begin());
                const size_t head_end = text_apart ? pos : (pos - from > kNear ? pos - kNear : from);
                const size_t marked_end = (!text_apart && last) ? ids.size() : pos + 1;
                const std::vector<int32_t> head(ids.begin() + static_cast<long>(from),
                                                ids.begin() + static_cast<long>(head_end));
                const std::vector<int32_t> marked(ids.begin() + static_cast<long>(head_end),
                                                  ids.begin() + static_cast<long>(marked_end));
                uint32_t head_tokens = 0;
                if (!head.empty() &&
                    !s.forward_batch(head, stream, cancel_flag, head_tokens, on_prefill_progress,
                                     Impl::anchors_in(anchors, from, head_end))) {
                    prefill_cancelled = true;
                    break;
                }
                fed += head_tokens;
                const auto& a = attachments[k];
                MultimodalTurnInput turn;
                turn.formatted_token_ids = marked;
                turn.attachments.push_back({kind, a.data, a.byte_size,
                                            a.audio ? "audio/pcm-f32" : "image/rgb8",
                                            a.width, a.height, a.row_stride_bytes,
                                            a.sample_rate, a.channels});
                std::string verr;
                if (!validate_multimodal_turn(turn, s.multimodal->limits(), &verr)) {
                    *error_code = "invalid_attachment";
                    *error = verr;
                    if (s.position() != base) s.rewind(base);
                    stats->cache_position = s.position();
                    return false;
                }
                MultimodalPrefillResult pr;
                // El prefill visual reescribe las vistas de scratch igual que
                // forward_batch: el próximo decode tiene que reconstruir las suyas.
                s.invalidate_graphs();
                s.decode_cb_built = false;
                turn.position_delta = s.rope_delta;
                if (cancel_flag.load(std::memory_order_relaxed)) {
                    prefill_cancelled = true;
                    break;
                }
                if (!s.multimodal->prefill(turn, {s.kv_prefix, s.position(),
                                                  s.kv_config.max_seq_len},
                                           pr, &verr)) {
                    *error_code = "attachment_prefill_failed";
                    *error = verr;
                    s.clear(); // partial visual writes may have overwritten the ring
                    stats->cache_position = s.position();
                    return false;
                }
                s.advance(pr.sequence_tokens);
                if (pr.position_delta_change) {
                    // A partir de aquí el texto ya no está en la posición de su puesto.
                    s.rope_steps.emplace_back(s.position(), s.rope_delta);
                    s.rope_delta += pr.position_delta_change;
                }
                // Los puestos del adjunto no son tokens del tokenizador: se anotan
                // como su marcador y relleno. El adjunto ocupa lo que sobra tras
                // descontar el texto que el adaptador se llevó con él, y está donde
                // estaba su marcador.
                {
                    const auto mark = std::find(marked.begin(), marked.end(), marker);
                    const size_t texto = marked.size() - 1;
                    if (mark == marked.end() || pr.sequence_tokens <= texto ||
                        std::count(marked.begin(), marked.end(), marker) != 1) {
                        s.untrack();
                    } else if (s.kv_tracked) {
                        s.kv_tokens.insert(s.kv_tokens.end(), marked.begin(), mark);
                        s.track_attachment(marker, pr.sequence_tokens - static_cast<uint32_t>(texto));
                        s.kv_tokens.insert(s.kv_tokens.end(), mark + 1, marked.end());
                    }
                }
                fed += pr.sequence_tokens;
                from = marked_end;
            }
            if (!prefill_cancelled) {
                const std::vector<int32_t> after(ids.begin() + static_cast<long>(from), ids.end());
                uint32_t after_tokens = 0;
                if (!after.empty()) {
                    // El texto tras el último adjunto: ahí está el final del prompt.
                    auto result = s.forward_batch(after, stream, cancel_flag,
                                                  after_tokens, on_prefill_progress,
                                                  Impl::anchors_in(anchors, from, ids.size()));
                    prefill_cancelled = !result.has_value();
                    if (result) next = *result;
                } else {
                    auto* logits = s.gb.get_logits(*s.engine);
                    next = s.sampler.sample(static_cast<const half*>(logits->ptr),
                                            s.model_config.vocab_size(),
                                            s.sample_config, stream);
                }
                stats->prefill_tokens = fed + after_tokens;
            }
        } else if (!prefill_cancelled) {
            auto result = s.forward_batch(ids, stream, cancel_flag,
                                         stats->prefill_tokens, on_prefill_progress, anchors);
            prefill_cancelled = !result.has_value();
            if (result) next = *result;
            // El final del prompt: a donde vuelve el turno siguiente si la respuesta que
            // viene ahora no se reenvía igual (pensamiento recortado, otra generación).
            if (result) s.snapshot(true);
        }
        auto t1 = clock::now();
        stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (on_prefill) on_prefill(stats->prefill_tokens, stats->prefill_ms);
        if (prefill_cancelled || cancel_flag.load(std::memory_order_relaxed)) {
            *reason = FinishReason::Cancelled;
            // No cerrar una entrada incompleta. El anillo decide si puede
            // recuperar base; si no, rewind vacía el KV para el reintento.
            s.rewind(base);
            stats->cache_position = s.position();
            return true;
        }

        const int hard_cap = gen.max_visible_tokens + gen.max_thinking_tokens + 64;
        bool natural_stop = false;
        while (generated < static_cast<uint32_t>(hard_cap)) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                *reason = FinishReason::Cancelled;
                break;
            }
            if (next == s.eos_id || next == s.turn_end) {
                natural_stop = true;
                *reason = FinishReason::Eos;
                break;
            }
            if (std::find(stops.begin(), stops.end(), next) != stops.end()) {
                stats->stopped_on_token = true;
                *reason = FinishReason::Stop;
                break;
            }
            if (s.position() + 4 >= s.kv_config.max_seq_len) {
                *reason = FinishReason::ContextFull;
                break;
            }
            // Desde aquí el turno es una llamada: lo que sigue (nombre y argumentos)
            // se elige sin azar. La config se reconstruye entera en el turno siguiente.
            if (!greedy_after.empty() && s.sample_config.temperature >= 0.01f &&
                std::find(greedy_after.begin(), greedy_after.end(), next) != greedy_after.end()) {
                s.sample_config = s.build_sampling(0.0f);
            }

            if (inline_think) {
                if (next == *s.think_close) {
                    inline_think = false;
                } else if (static_cast<int>(++thinking) > gen.max_thinking_tokens) {
                    // Presupuesto agotado: el token muestreado se descarta y en su lugar
                    // entra «</think>», en el KV y en el texto. Si el adaptador pidió
                    // greedy a partir del cierre, vale igual cuando lo cierra el motor.
                    pending += s.tokenizer->decode({*s.think_close});
                    if (std::find(greedy_after.begin(), greedy_after.end(), *s.think_close) != greedy_after.end())
                        s.sample_config = s.build_sampling(0.0f);
                    next = s.forward_one(*s.think_close, stream);
                    inline_think = false;
                    think_cut = true;
                    generated++;
                    continue;
                }
            }

            if (s.think_open && next == *s.think_open) in_think = true;

            if (in_think) {
                thinking++;
                if ((thinking % 16) == 0 && on_thinking) on_thinking(thinking);
                if (s.think_close && next == *s.think_close) in_think = false;
                if (static_cast<int>(thinking) >= gen.max_thinking_tokens &&
                    s.think_close && in_think) {
                    next = s.forward_one(*s.think_close, stream);
                    in_think = false;
                    think_cut = true;
                    generated++;
                    continue;
                }
            } else {
                pending += s.tokenizer->decode({next});
                size_t cut = utf8_complete_prefix(pending);
                if (cut > 0) {
                    std::string chunk = pending.substr(0, cut);
                    pending.erase(0, cut);
                    visible += chunk;
                    if (stats->first_token_ms < 0) stats->first_token_ms =
                        std::chrono::duration<double, std::milli>(clock::now() - started).count();
                    if (on_text) on_text(chunk);
                }
                visible_tokens++;
            }

            // El penalty ve el token ACTUAL antes de muestrear el siguiente:
            // registrarlo después desplaza la ventana una posición y el
            // sampler no ve lo que acaba de emitir. Sin esto, repetition y
            // frequency penalty están desconectados y no hay paridad posible.
            if (!in_think && s.penalizable(next)) s.sampler.add_context(next);
            generated++;

            const bool tope_visible =
                static_cast<int>(visible_tokens) >= gen.max_visible_tokens;
            // Aunque se corte por presupuesto, el token DEBE entrar al KV:
            // si no, el usuario lo ve y la siguiente generación no.
            // Quien siga esta respuesta reenvía el prompt con todo lo dicho, y el motor
            // vuelve un token atrás para tener de qué muestrear: con capas lineales eso
            // solo cuesta un token si hay copia del estado justo antes del último.
            if (tope_visible || generated >= static_cast<uint32_t>(hard_cap)) s.snapshot(true);
            next = s.forward_one(next, stream);
            if (tope_visible) { *reason = FinishReason::MaxTokens; break; }
        }
        if (generated >= static_cast<uint32_t>(hard_cap)) {
            *reason = FinishReason::MaxTokens;
        }
        flush_pending();
        if (*reason == FinishReason::Cancelled && generated == 0) {
            s.rewind(base);
            stats->cache_position = s.position();
            return true;
        }

        // CERRAR EL TURNO, igual que el oráculo: el terminal muestreado aún no
        // está en KV. Sin esto la continuidad se rompe en el turno 2 aunque el
        // primero parezca perfecto. También cuando el modelo termina por sí mismo:
        // la plantilla escribe la respuesta anterior acabada en «<|im_end|>\n» (o
        // «<turn|>\n»), y sin ese cierre el turno siguiente del formato propio
        // empezaba con dos tokens menos que la plantilla (Qwen4 contra
        // encoding_qwen4.py, 2026-12-05). Quien reenvía su prompt (close_turn=false)
        // pone él el cierre.
        const bool forzado = (*reason != FinishReason::Eos) || think_cut;
        if (gen.close_turn && (natural_stop || forzado)) {
            if (s.position() + 2 < s.kv_config.max_seq_len) {
                (void)s.forward_one(s.turn_end, stream);
                for (int32_t t : s.tokenizer->encode("\n", false, false)) {
                    if (s.position() + 2 >= s.kv_config.max_seq_len) break;
                    (void)s.forward_one(t, stream);
                }
            }
        }
        auto t2 = clock::now();
        stats->decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    } catch (const std::exception& e) {
        flush_pending();
        *error_code = "engine_failure";
        *error = e.what();
        stats->generated_tokens = generated;
        stats->thinking_tokens = thinking;
        // Sin texto visible, volver al inicio si sigue residente; si se perdió
        // la ventana, vaciar el KV. Con texto visible, conservar lo procesado.
        // Al suelo REAL de este prefill, que con reaprovechamiento ya no es
        // `antes`: retroceder más arriba dejaría en el KV tokens que se quitaron.
        if (!attachments.empty()) s.clear();
        else if (visible.empty()) s.rewind(base);
        stats->cache_position = s.position();
        return false;
    }

    stats->generated_tokens = generated;
    stats->thinking_tokens = thinking;
    stats->cache_position = s.position();
    return true;
}

}  // namespace helios
