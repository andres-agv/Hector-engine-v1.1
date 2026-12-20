// Model: la carga de los pesos que comparten las sesiones (inference_session.hpp). Decide
// dónde va cada cosa (GPUs, RAM, caché de expertos), carga el texto y la visión y elige
// la ventana automática con la VRAM que queda.

#include "inference_session_internal.hpp"
#include "prompt_only_tokens.hpp"
#include "qsa_state.hpp"
#include "qwen35_vision_adapter.hpp"
#include "tool_format.hpp"
#include "vram_budget.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include <cuda_fp16.h>

#include "gemma4_validator.hpp"
#include "host_ram.hpp"
#include "expert_cpu_rule.hpp"
#include "moe_cpu.hpp"
#include "model_capabilities.hpp"
#include "../kernels/kernels.hpp"

namespace helios {
namespace {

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

float env_f(const char* k, float def) {
    const char* v = getenv(k);
    return v ? static_cast<float>(atof(v)) : def;
}
int env_i(const char* k, int def) {
    const char* v = getenv(k);
    return v ? atoi(v) : def;
}

}  // namespace

// Lo que sigue a la carga del texto en los modelos que van por el GraphBuilder: las marcas
// del chat, la arquitectura, la caché de expertos y la memoria de trabajo del grafo.
bool Model::finish_graph_model(Impl& s, uint32_t layers, std::string* error) {
    // Las marcas del chat vienen del HNF. Las que un Qwen no trae son las de Qwen3.5
    // (los convertidos antes de las marcas); un Gemma tiene que traerlas.
    if (s.is_gemma4) s.chat = Model::Impl::chat_from_hnf_only();
    {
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
    s.eos_id = s.tokenizer->eos_token_id().value_or(s.is_gemma4 ? 1 : 151645);
    // Gemma 4 también («<|channel>» y «<channel|>»): sin sus marcas el motor no contaba su razonamiento
    // ni le aplicaba el presupuesto, y razonaba miles de tokens sin escribir nada (2026-12-20).
    if (!s.chat.think_open.empty()) s.think_open = s.tokenizer->token_to_id(s.chat.think_open);
    if (!s.chat.think_close.empty()) s.think_close = s.tokenizer->token_to_id(s.chat.think_close);

    // El grafo y sus buffers de trabajo son del MODELO: los comparten
    // todas las sesiones, y por eso los turnos van en serie.
    // Repartido, cada motor solo ve sus capas. Gemma no necesita detectar nada; el
    // camino general detecta sobre los dos motores juntos.
    s.arch = !s.split_active() ? s.gb.detect_architecture(*s.engine, "text", s.model_config)
           : s.is_gemma4 ? gemma4_split_arch(s.model_config.num_hidden_layers())
           : s.gb.detect_architecture(*s.engine, "text", s.model_config, s.secondary_engine.get());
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
    if (s.is_gemma4 && s.loader.gemma4_config().has_flag(GEMMA4_EXT_FLAG_MOE)) {
        const auto problems = validate_gemma4_moe_tensors(
            s.loader.gemma4_config(), s.model_config.hidden_size(), s.loader.tensors());
        if (!problems.empty()) {
            *error = "HNF MoE incoherente: " + problems.front();
            return false;
        }
    }
    // Gemma de solo texto nunca prefillea más de kPrefillChunk.
    // Conservar el techo multimodal para los demás caminos.
    const uint32_t scratch_tokens = max_prefill_tanda(s.loader, s.is_gemma4);
    s.engine->tensors().allocate_and_register(
        "input_tokens", {1, scratch_tokens}, dtype::INT32());
    if (s.is_gemma4) {
        s.gb.gemma4().allocate_scratch(*s.engine, s.model_config,
                                     s.loader.gemma4_config(), s.arch,
                                     1, scratch_tokens);
        if (s.split_active()) {
            s.secondary_engine->activate();
            s.secondary_gb.gemma4().allocate_scratch(*s.secondary_engine, s.model_config,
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
    return true;
}

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
const Model::Info& Model::info() const { return impl_->info; }
size_t Model::sessions_created() const { return impl_->sesiones; }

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
                                             uint32_t top_k, bool split) {
    ExpertMemoryNeeds needs;
    needs.can_map = pageable_memory_readable();
    needs.can_cpu = !split && moe_cpu::supported();
    needs.mostly_cached = slots * 2 >= experts;
    const char* mapped = getenv("HELIOS_EMBED_MMAP");
    const bool embed_mapped = mapped && *mapped == '1' && needs.can_map;
    uint64_t base = 0, base_largest = 0, full_largest = 0;
    uint64_t ring_gate_up = 0, ring_down = 0;
    for (const TensorEntry& tensor : loader.tensors()) {
        if (tensor.block != "text_model" || !loader.tensor_lives_in_host_ram(tensor)) continue;
        if (loader.is_cached_expert(tensor)) {
            needs.full += tensor.size;
            needs.expert_bytes += tensor.size;
            if (tensor.name.find("gate_up") != std::string::npos) ++needs.expert_layers;
            if (moe_cpu::format_named(tensor.dtype) == moe_cpu::Format::None) needs.can_cpu = false;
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
        const bool inkling = is_inkling2(s.loader);
        if (inkling) {
            // Inkling 2 lleva su propio plan: los expertos que no caben van a la caché.
            if (!plan_inkling2(s, config, plan_seq, error)) return nullptr;
            auto_window = false;
        } else {
            if (auto_window) {
                const uint32_t limit = s.loader.config().get<uint32_t>("max_position_embeddings", 0);
                const Gemma4Placement roomy = gemma4_placement(s.loader, kVentanaMinima,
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
            s.placement = gemma4_placement(s.loader, plan_seq, max_prefill_tanda(s.loader, s.is_gemma4));
            if (s.placement.fit == Gemma4Fit::NoFit) {
                *error = "el modelo no cabe en las GPUs disponibles con un contexto de " +
                         std::to_string(plan_seq) + " tokens";
                return nullptr;
            }
            if (s.placement.vision_dropped) {
                std::cerr << "[modelo] la visión no cabe junto al texto: se abre solo el texto" << std::endl;
            }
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
            ExpertMemoryNeeds needs = expert_memory_needs(s.loader, slots, experts, top_k, s.split_active());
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
                if (expert_cpu_request() == ExpertCpuRequest::Auto && needs.can_cpu && needs.can_ring) {
                    ExpertCpuCase c;
                    c.expert_bytes = needs.expert_bytes, c.layers = needs.expert_layers;
                    c.experts = experts, c.slots = slots, c.top_k = top_k;
                    const char* hilos = getenv("HELIOS_EXPERTOS_CPU_HILOS");
                    c.link_gib_s = measure_link_gib_s();
                    c.cpu_gib_s = measure_expert_cpu_gib_s(hilos ? atoi(hilos) : 0);
                    const ExpertCpuEstimate e = estimate_expert_cpu(c);
                    needs.cpu_pays = e.pays;
                    std::cerr << "[modelo] expertos en la CPU: " << describe(c, e)
                              << (e.pays ? ": se usa la CPU si caben en la RAM" : ": no compensa") << std::endl;
                }
                const ExpertMemoryChoice choice = choose_expert_memory(
                    needs, available, host_ram_total(), margin, expert_memory_request(), pin_limit, expert_cpu_request());
                if (!choice.ok) {
                    *error = choice.error;
                    return nullptr;
                }
                s.loader.set_expert_memory(choice.mode);
                s.secondary_loader.set_expert_memory(choice.mode);
                s.loader.set_expert_cpu(choice.cpu);
                std::cerr << "[modelo] expertos fuera de VRAM: " << expert_memory_name(choice.mode)
                          << (choice.cpu ? " y calculados en la CPU, " : ", ")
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
        s.max_seq_len = plan_seq;
        s.base_temperature = config.temperature;
        if (inkling ? !finish_inkling2(s, error) : !finish_graph_model(s, layers, error)) return nullptr;
        const bool multimodal_file = !config.multimodal_hnf_path.empty();
        const uint32_t scratch_tokens = max_prefill_tanda(s.loader, s.is_gemma4);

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
        if (!inkling && vision && vision->status == AdapterStatus::RuntimeReady &&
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
                scratch_tokens, &adapter_error, std::move(placement));
            if (!s.multimodal) {
                *error = "no pude crear el adaptador visual: " + adapter_error;
                return nullptr;
            }
        }
        // Qwen3.5: su torre no pasa por los adaptadores de Gemma; se reconoce por las
        // propiedades que deja el conversor y no ocupa VRAM hasta que llega una imagen.
        if (!inkling && !s.multimodal && !s.is_gemma4 && s.loader.has_block(BLOCK_VISION)) {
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
                return 2ull * cached * kv_heads * s.model_config.head_dim() * n * sizeof(half) +
                       QsaState::bytes_per_token(s.arch) * n;   // el indexador QSA del Qwen4
            };
            size_t libre = 0, total = 0;
            if (cudaMemGetInfo(&libre, &total) != cudaSuccess) {
                *error = "no pude medir la VRAM libre para elegir la ventana";
                return nullptr;
            }
            // En Windows cudaMemGetInfo no siempre ve a los demás procesos (el escritorio, el
            // navegador, un juego): la ventana salía de más, la tarjeta se llenaba y WDDM pasaba a
            // la RAM lo que no cabía, sin error y mucho más lento (9B en una 2060 SUPER de 8 GB con
            // 28k, 2026-12-09). free_vram_bytes() se queda con lo menor de CUDA y de lo que WDDM
            // dice que no usa nadie; en Linux es lo mismo que cudaMemGetInfo.
            const size_t libre_cuda = libre;
            libre = std::min<size_t>(libre, free_vram_bytes());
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
                      << libre / kMiB << " MiB";
            if (libre != libre_cuda) std::cerr << " de " << libre_cuda / kMiB << " que ve CUDA";
            std::cerr << ", reserva " << reserva / kMiB << " MiB, KV "
                      << kv_bytes(elegida) / kMiB << " MiB)" << std::endl;
        }
        s.info.architecture = inkling ? "inkling2" : caps.text_architecture;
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
            const std::string& open = s.chat.think_open;
            const std::string& close = s.chat.think_close;
            if (s.tokenizer->token_to_id(close)) {
                s.info.thinking_close = close;
                if (s.tokenizer->token_to_id(open)) s.info.thinking_open = open;
            }
        }
        // Las marcas del chat; las de los adjuntos, solo si esta carga los admite.
        s.info.chat_turn_open = s.chat.turn_open;
        s.info.chat_turn_close = s.chat.turn_close;
        s.info.chat_assistant_role = s.chat.assistant_role;
        s.info.chat_assistant_thinking = s.chat.assistant_thinking;
        s.info.chat_assistant_no_thinking = s.chat.assistant_no_thinking;
        s.info.chat_system_thinking = s.chat.system_thinking;
        s.info.chat_system_no_thinking = s.chat.system_no_thinking;
        if (s.multimodal && s.multimodal->marker_token(AttachmentKind::ImageRgb8) >= 0)
            s.info.chat_image = s.chat.image;
        if (s.multimodal && s.multimodal->marker_token(AttachmentKind::AudioPcmF32) >= 0)
            s.info.chat_audio = s.chat.audio;
        // Lo que solo escribe el prompt: el muestreo de cada sesión lo veta.
        {
            std::vector<const ModelConfig*> configs = {&s.model_config};
            for (BlockID block : {BLOCK_VISION, BLOCK_AUDIO})
                if (s.loader.has_config_for_block(block)) configs.push_back(&s.loader.config_for_block(block));
            std::vector<int32_t> writes = {s.turn_start, s.turn_end, s.eos_id};
            if (s.think_open) writes.push_back(*s.think_open);
            if (s.think_close) writes.push_back(*s.think_close);
            for (const std::string& mark : {s.chat.think_open, s.chat.think_close})
                if (const auto id = s.tokenizer->token_to_id(mark)) writes.push_back(*id);
            const HTFTokenizer& tok = *s.tokenizer;
            s.prompt_only_tokens = prompt_only_tokens(
                configs, {s.chat.image, s.chat.audio},
                [&](const std::string& text) { return tok.encode(text); },
                [&](int32_t id) { return tok.is_added_token(id); }, writes);
            std::cerr << "[modelo] tokens vetados al generar (solo del prompt):";
            for (int32_t id : s.prompt_only_tokens) std::cerr << ' ' << tok.id_to_token(id);
            std::cerr << std::endl;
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

}  // namespace helios
