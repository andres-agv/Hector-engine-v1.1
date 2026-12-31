// src/gemma4/gemma4_split.cpp
#include "gemma4_split.hpp"
#include "kv_format.hpp"
#include "qsa_state.hpp"
#include "vram_budget.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace helios {

namespace {

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("Gemma 4 split ") + where + ": " +
                                 cudaGetErrorString(error));
    }
}

constexpr uint32_t PRIMARY_INPUT_GRAPH = 0, PRIMARY_HEAD_GRAPH = 1, SECONDARY_GRAPH = 0;

// Lo que no son pesos ni KV: scratch, cuBLAS, buffers de prefill y el escritorio.
constexpr uint64_t VRAM_RESERVE = 1400ull << 20;

// HELIOS_VRAM_RESERVA_MB sustituye la reserva por tarjeta, para medir cuánto hace falta de
// verdad con un modelo que entra justo.
uint64_t vram_reserve() {
    const char* custom = getenv("HELIOS_VRAM_RESERVA_MB");
    return custom && *custom ? uint64_t(std::strtoull(custom, nullptr, 10)) << 20 : VRAM_RESERVE;
}

uint64_t usable_vram(int device) {
    check(cudaSetDevice(device), "elegir GPU");
    size_t free_bytes = 0, total = 0;
    check(cudaMemGetInfo(&free_bytes, &total), "leer memoria libre");
    // Lo libre de verdad, como en la ventana automática (inference_model.cpp): en Windows
    // cudaMemGetInfo no siempre ve lo que ocupan otros programas, y un plan hecho con VRAM
    // que no hay no falla, deja que WDDM pase a la RAM lo que no cabe y todo va mucho más
    // lento. Este plan es el de cualquier contexto fijado a mano y el de todo modelo con
    // caché de expertos o repartido. En Linux es lo mismo que cudaMemGetInfo.
    free_bytes = std::min<size_t>(free_bytes, size_t(free_vram_bytes()));
    const uint64_t reserve = vram_reserve();
    return free_bytes > reserve ? free_bytes - reserve : 0;
}

int layer_index(const std::string& name) {
    const size_t mark = name.find(".layer");
    return mark == std::string::npos ? -1 : std::atoi(name.c_str() + mark + 6);
}

}  // namespace

std::optional<Gemma4SplitPlan> plan_gemma4_split(
    const std::vector<uint64_t>& layer_bytes, uint64_t common_bytes,
    uint64_t primary_free, uint64_t secondary_free) {
    if (layer_bytes.empty() || common_bytes > primary_free) return std::nullopt;

    uint64_t total = 0;
    for (uint64_t bytes : layer_bytes) total += bytes;

    // Entre los cortes que caben, el que deja más margen en la tarjeta que menos tiene.
    // Antes se llenaba la principal hasta el tope y la secundaria se quedaba con lo que
    // sobrara: con el 26B en una 4070 Ti y una 2080 Ti, la principal acababa con unos
    // 600 MiB libres y la otra con más de 3 GB. Lo que el plan no cuenta (scratch del
    // prefill, la sesión auxiliar, el escritorio, que vive en la principal) sale de ese
    // margen, y un prefill algo largo dejaba el turno sin memoria (2026-11-13).
    // A igualdad de margen gana el corte con más capas en la principal, que es la rápida.
    std::optional<Gemma4SplitPlan> best;
    uint64_t best_margin = 0;
    uint64_t primary = common_bytes;
    for (size_t boundary = 0; boundary <= layer_bytes.size(); ++boundary) {
        if (boundary > 0) primary += layer_bytes[boundary - 1];
        if (primary > primary_free) break;                    // de aquí en adelante ya no cabe
        const uint64_t secondary = total - (primary - common_bytes);
        if (secondary > secondary_free) continue;
        const uint64_t margin = std::min(primary_free - primary, secondary_free - secondary);
        if (!best || margin >= best_margin) {
            best_margin = margin;
            best = Gemma4SplitPlan{static_cast<uint32_t>(boundary), primary, secondary};
        }
    }
    return best;
}

Gemma4Placement plan_gemma4_placement(
    const std::vector<uint64_t>& layer_bytes, uint64_t common_bytes, uint64_t vision_bytes,
    uint64_t primary_free, uint64_t secondary_free, bool split_text) {
    Gemma4Placement out;
    uint64_t text = common_bytes;
    for (uint64_t b : layer_bytes) text += b;
    const size_t layers = layer_bytes.size();
    const auto split = [&](uint64_t secondary_budget) -> std::optional<Gemma4SplitPlan> {
        if (!split_text) return std::nullopt;
        auto plan = plan_gemma4_split(layer_bytes, common_bytes, primary_free, secondary_budget);
        if (plan && !plan->split(layers)) return std::nullopt;
        return plan;
    };
    const auto take = [&](const Gemma4SplitPlan& plan, Gemma4VisionPlace vision) {
        out.fit = Gemma4Fit::Split;
        out.boundary = plan.boundary;
        out.vision = vision;
        out.primary_bytes = plan.primary_bytes;
        out.secondary_bytes = plan.secondary_bytes + (vision == Gemma4VisionPlace::Secondary ? vision_bytes : 0);
    };
    if (text <= primary_free && (vision_bytes == 0 || vision_bytes <= primary_free - text)) {
        out.fit = Gemma4Fit::Single;
        out.vision = vision_bytes ? Gemma4VisionPlace::Primary : Gemma4VisionPlace::None;
        out.primary_bytes = text + vision_bytes;
        return out;
    }
    // El texto cabe entero en la principal y la torre sola en la secundaria: cada cosa en su
    // tarjeta, sin mover capas (el decode no cruza de GPU).
    if (vision_bytes && text <= primary_free && vision_bytes <= secondary_free) {
        out.fit = Gemma4Fit::Single;
        out.vision = Gemma4VisionPlace::Secondary;
        out.primary_bytes = text;
        out.secondary_bytes = vision_bytes;
        return out;
    }
    if (vision_bytes && vision_bytes <= secondary_free) {
        if (const auto plan = split(secondary_free - vision_bytes)) {
            take(*plan, Gemma4VisionPlace::Secondary);
            return out;
        }
    }
    // Sin sitio para la torre: solo texto, en la principal si cabe y si no repartido.
    out.vision_dropped = vision_bytes != 0;
    if (text <= primary_free) {
        out.fit = Gemma4Fit::Single;
        out.primary_bytes = text;
        return out;
    }
    if (const auto plan = split(secondary_free)) take(*plan, Gemma4VisionPlace::None);
    return out;
}

// Con la torre en RAM (lo normal) la VRAM solo ve su memoria de trabajo y la ventana de la
// fase en curso: la mayor fase, o dos con doble búfer (HELIOS_MMAP_DOUBLE_BUFFER=1); no los
// pesos enteros. Contar siempre dos le quitaba al 26B dos huecos de expertos por capa.
static uint64_t vision_vram_bytes(const HnfLoader& loader) {
    const uint64_t whole = loader.block_vram_bytes(BLOCK_VISION);
    if (!whole || !vision_in_ram_requested()) return whole;
    std::unordered_map<std::string, uint64_t> phases;
    uint64_t largest = 0;
    for (const TensorEntry& tensor : loader.tensors()) {
        if (tensor.name.rfind("vision.", 0) != 0) continue;
        const size_t dot = tensor.name.find('.', 7);
        uint64_t& bytes = phases[tensor.name.substr(0, dot)];
        bytes += tensor.size;
        largest = std::max(largest, bytes);
    }
    const char* twice = std::getenv("HELIOS_MMAP_DOUBLE_BUFFER");
    const uint64_t windows = (twice && twice[0] == '1') ? 2 : 1;
    return std::min(whole, loader.block_working_bytes(BLOCK_VISION) + windows * largest);
}

Gemma4Placement gemma4_placement(const HnfLoader& loader, uint32_t max_seq, uint32_t scratch_tokens) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
    Gemma4Placement single;
    single.fit = Gemma4Fit::Single;
    if (devices < 1) return single;
    if (!loader.has_gemma4_config()) {
        // Fuera de Gemma 4 solo se reparte la familia Qwen3.5, que trae el tipo de cada capa.
        const ModelConfig& config = loader.config();
        const std::string types = config.get<std::string>("layer_types", "");
        if (types.empty()) return single;                            // los demás, como siempre
        const uint32_t first_attention = uint32_t(types.find('a'));
        // HELIOS_REPARTO_FORZADO=N corta en la capa N aunque quepa en una tarjeta, o aunque
        // solo haya una (entonces los dos motores van sobre ella). Es para probar el reparto
        // sin dos GPUs: gasta el doble de memoria de trabajo y no sirve para nada más.
        if (const char* forced = getenv("HELIOS_REPARTO_FORZADO")) {
            const uint32_t boundary = uint32_t(std::atoi(forced));
            if (boundary <= first_attention || boundary >= types.size()) {
                throw std::runtime_error("HELIOS_REPARTO_FORZADO fuera de rango para este modelo");
            }
            Gemma4Placement out;
            out.fit = Gemma4Fit::Split;
            out.boundary = boundary;
            // En este modo la caché de expertos solo va si se pide a mano.
            const int slots = HnfLoader::expert_cache_request();
            const int experts = int(config.get<int64_t>("moe_experts", 0));
            if (slots > 0 && slots < experts) out.expert_cache_slots = uint32_t(slots);
            return out;
        }
        // Con los expertos en memoria gestionada (HELIOS_EXPERTOS_GESTIONADOS=N) solo se
        // cuenta el N % de lo que pesan: el resto vive en RAM y sube cuando hace falta.
        const char* managed = getenv("HELIOS_EXPERTOS_GESTIONADOS");
        const uint64_t resident = managed ? uint64_t(std::min(100, std::max(0, std::atoi(managed)))) : 100;
        // Caché solo en las capas de atención; las lineales llevan un estado de tamaño fijo.
        // Qwen4: el indexador QSA guarda en cada capa de atención la clave de cada token (FP16) y la
        // de cada grupo (FP32), qsa_state.hpp. Con HELIOS_QSA=no no se reserva, pero se cuenta igual.
        const uint64_t qsa_dim = uint64_t(config.get<int64_t>("indexer_head_dim", 0));
        const uint64_t qsa_ratio = uint64_t(std::max<int64_t>(1, config.get<int64_t>("indexer_compress_ratio", 1)));
        const uint64_t qsa = config.get<int64_t>("indexer_budget", 0) > 0
            ? uint64_t(max_seq) * QsaState::key_bytes_per_token(qsa_dim, qsa_ratio) : 0;
        const uint32_t kv_heads = config.num_key_value_heads(), head_dim = config.head_dim();
        const uint64_t cache = 2 * uint64_t(max_seq) * kv_row_bytes(kv_format_for(kv_heads, head_dim), kv_heads, head_dim) + qsa;
        const uint64_t value_heads = uint64_t(config.get<int64_t>("linear_num_value_heads", 0));
        const uint64_t key_heads = uint64_t(config.get<int64_t>("linear_num_key_heads", 0));
        const uint64_t key_dim = uint64_t(config.get<int64_t>("linear_key_head_dim", 0));
        const uint64_t value_dim = uint64_t(config.get<int64_t>("linear_value_head_dim", 0));
        const uint64_t kernel = uint64_t(config.get<int64_t>("linear_conv_kernel", 0));
        const uint64_t state = sizeof(float) * (value_heads * key_dim * value_dim +
            (2 * key_heads * key_dim + value_heads * value_dim) * (kernel ? kernel - 1 : 0));
        const uint64_t experts = uint64_t(config.get<int64_t>("moe_experts", 0));
        const uint64_t top_k = uint64_t(config.get<int64_t>("moe_top_k", 0));
        // Qwen4: la memoria de trabajo de las corrientes de las hyper-connections y de la PLE
        // (Qwen4GraphBuilder::allocate_scratch), que cada motor reserva para su tanda más
        // grande y que la reserva fija no cubre: 3 búferes de corrientes, y 3 más con PLE.
        const uint64_t streams = uint64_t(config.get<int64_t>("hc_count", 0));
        const uint64_t hc_scratch = streams > 1
            ? sizeof(uint16_t) * scratch_tokens * streams * config.hidden_size() *
              (3 + (config.get<int64_t>("ple_layer", -1) >= 0 ? 3 : 0))
            : 0;
        const auto less = [](uint64_t free, uint64_t used) { return free > used ? free - used : 0; };
        const uint64_t primary_free = less(usable_vram(0), hc_scratch);
        const uint64_t secondary_free = devices >= 2 ? less(usable_vram(1), hc_scratch) : 0;
        check(cudaSetDevice(0), "elegir GPU");
        // El plan con `slots` huecos de caché de expertos por capa; con todos (o sin MoE), sin
        // caché: los expertos enteros en VRAM.
        const auto plan = [&](uint64_t slots, bool report) {
            std::vector<uint64_t> layer_bytes(types.size(), 0);
            uint64_t common_bytes = 0;
            for (const TensorEntry& tensor : loader.tensors()) {
                if (tensor.block != "text_model") continue;
                const int layer = layer_index(tensor.name);
                if (layer >= int(layer_bytes.size())) return Gemma4Placement{};
                const bool expert = layer >= 0 && tensor.name.find(".moe.experts.") != std::string::npos;
                if (expert && experts && slots < experts) {
                    // La copia completa va a RAM; en VRAM, los huecos.
                    layer_bytes[size_t(layer)] += tensor.size / experts * slots;
                    continue;
                }
                if (loader.tensor_lives_in_host_ram(tensor)) continue;
                const bool part = expert && resident > 0 && resident < 100;
                (layer < 0 ? common_bytes : layer_bytes[size_t(layer)]) += part ? tensor.size / 100 * resident : tensor.size;
            }
            for (size_t i = 0; i < layer_bytes.size(); ++i) layer_bytes[i] += types[i] == 'a' ? cache : state;
            Gemma4Placement out = plan_gemma4_placement(layer_bytes, common_bytes, 0, primary_free, secondary_free, true);
            // La principal se queda al menos hasta la primera capa de atención. La detección ya
            // mira las dos tarjetas y no lo necesita, pero repartir con menos capas en la
            // principal no se ha probado: hasta entonces, este modelo no se reparte así.
            if (out.fit == Gemma4Fit::Split && out.boundary <= first_attention) out.fit = Gemma4Fit::NoFit;
            if (out.fit != Gemma4Fit::NoFit && experts && slots < experts) out.expert_cache_slots = uint32_t(slots);
            if (report) {
                uint64_t layers_total = 0;
                for (uint64_t bytes : layer_bytes) layers_total += bytes;
                std::cerr << "[modelo] plan: capas " << (layers_total >> 20) << " MiB (" << (layer_bytes.front() >> 20)
                          << " la primera), comunes " << (common_bytes >> 20) << " MiB; libre tras la reserva "
                          << (primary_free >> 20) << " + " << (secondary_free >> 20) << " MiB" << std::endl;
            }
            return out;
        };
        // Los huecos: los que diga HELIOS_EXPERTOS_CACHE; si no dice nada, todos los expertos
        // en VRAM si caben y, si no, los más huecos con los que el modelo entre. Cuáles se
        // usan depende del texto, así que cuantos más huecos, menos lecturas de RAM.
        // Se baja hasta top-k + 8, como en Gemma. Antes el suelo era la mitad de los
        // expertos y el Qwen 3.6 35B no cargaba en una tarjeta de 12 GB, aunque con 104 de
        // 256 huecos genera a 56-68 tok/s (4070 Ti, medido el 2026-12-04). Una vez
        // encontrado un tamaño que cabe se apuran los huecos sueltos: cada 8 son cientos de
        // megas de VRAM sin usar.
        const int requested = HnfLoader::expert_cache_request();
        if (!experts || requested == 0) return plan(experts, true);
        if (requested > 0) return plan(std::min<uint64_t>(uint64_t(requested), experts), true);
        if (plan(experts, false).fit != Gemma4Fit::NoFit) return plan(experts, true);
        const auto fits = [&](uint64_t slots) { return plan(slots, false).fit != Gemma4Fit::NoFit; };
        for (int64_t slots = int64_t(experts) - 8; slots >= int64_t(top_k) + 8; slots -= 8) {
            if (!fits(uint64_t(slots))) continue;
            uint64_t best = uint64_t(slots);
            while (best + 1 < experts && fits(best + 1)) ++best;
            return plan(best, true);
        }
        return plan(experts, true);
    }
    const ModelConfig& config = loader.config();
    const Gemma4Config& gemma = loader.gemma4_config();
    const uint64_t primary_free = usable_vram(0);
    const uint64_t secondary_free = devices >= 2 ? usable_vram(1) : 0;
    check(cudaSetDevice(0), "elegir GPU");
    const uint64_t experts = gemma.moe_experts, top_k = gemma.moe_top_k;
    // El plan con `slots` huecos de caché de expertos por capa, como en el camino general:
    // con todos, los expertos enteros en VRAM; con menos, la copia completa va a RAM y en
    // VRAM solo cuentan los huecos.
    const auto plan = [&](uint64_t slots, bool report) {
        std::vector<uint64_t> layer_bytes(gemma.layers.size(), 0);
        uint64_t common_bytes = 0;
        for (const TensorEntry& tensor : loader.tensors()) {
            if (tensor.block != "text_model") continue;   // vision.layerN no es la capa N
            const int layer = layer_index(tensor.name);
            if (layer >= int(layer_bytes.size())) return Gemma4Placement{};
            const bool expert = layer >= 0 && tensor.name.find(".moe.experts.") != std::string::npos;
            if (expert && experts && slots < experts) {
                layer_bytes[size_t(layer)] += tensor.size / experts * slots;
                continue;
            }
            if (loader.tensor_lives_in_host_ram(tensor)) continue;   // en RAM mapeada: no gasta VRAM
            (layer < 0 ? common_bytes : layer_bytes[size_t(layer)]) += tensor.size;
        }
        // Las capas con KV compartido no tienen KV propio: leen el de una capa anterior.
        const size_t first_shared = gemma.num_kv_shared_layers < layer_bytes.size()
            ? layer_bytes.size() - gemma.num_kv_shared_layers : layer_bytes.size();
        for (size_t i = 0; i < first_shared; ++i) {
            const Gemma4LayerConfig& layer = gemma.layers[i];
            // Las mismas ranuras que reserva la sesión (Gemma4KVCache::ranuras): el anillo de
            // una capa deslizante es ventana + la tanda más grande, sin pasar del contexto.
            // Antes aquí se contaba siempre una tanda de texto, y con la torre que mete la
            // imagen entera (6144) el plan daba por bueno un KV que luego no cabía.
            const bool whole = layer.is_global_attention() || layer.sliding_window == 0;
            const uint64_t kv_slots = whole ? max_seq
                : std::min<uint64_t>(uint64_t(layer.sliding_window) + scratch_tokens, max_seq);
            layer_bytes[i] += 2 * sizeof(uint16_t) * kv_slots * layer.kv_heads_or(config.num_key_value_heads()) * layer.head_dim;
        }
        Gemma4Placement out = plan_gemma4_placement(layer_bytes, common_bytes, vision_vram_bytes(loader),
                                                    primary_free, secondary_free, gemma.num_kv_shared_layers == 0);
        if (out.fit != Gemma4Fit::NoFit && experts && slots < experts) out.expert_cache_slots = uint32_t(slots);
        if (report && slots < experts) {
            uint64_t layers_total = 0;
            for (uint64_t bytes : layer_bytes) layers_total += bytes;
            std::cerr << "[modelo] plan: capas " << (layers_total >> 20) << " MiB (" << (layer_bytes.front() >> 20)
                      << " la primera), comunes " << (common_bytes >> 20) << " MiB; libre tras la reserva "
                      << (primary_free >> 20) << " + " << (secondary_free >> 20) << " MiB; visión "
                      << (vision_vram_bytes(loader) >> 20) << " MiB" << std::endl;
        }
        return out;
    };
    // Los huecos: los que diga HELIOS_EXPERTOS_CACHE; si no dice nada, todos si caben y, si
    // no, los más con los que el modelo entre. El 26B tiene 128 expertos por capa y en una
    // tarjeta de 8 GB caben unos 36, así que aquí se baja más que en el camino general.
    const int requested = HnfLoader::expert_cache_request();
    if (!experts || requested == 0) return plan(experts, false);
    if (requested > 0) return plan(std::min<uint64_t>(uint64_t(requested), experts), true);
    // La torre de visión se queda en RAM y en VRAM solo gasta su memoria de trabajo: no se
    // sacrifica por unos huecos más. Primero se busca el mayor número de huecos con el que
    // entra también la visión; solo si no entra con ninguno se abre el texto solo.
    const auto fits = [&](uint64_t slots, bool with_vision) {
        const Gemma4Placement p = plan(slots, false);
        return p.fit != Gemma4Fit::NoFit && !(with_vision && p.vision_dropped);
    };
    for (const bool with_vision : {true, false}) {
        if (fits(experts, with_vision)) return plan(experts, false);
        for (uint64_t slots = experts - 8; slots >= top_k + 8; slots -= 8) {
            if (!fits(slots, with_vision)) continue;
            // El paso de 8 son cientos de megas en el 26B: por quedarse corto de 174 MiB se
            // perdían 8 huecos por capa (de 24 a 16) y con ellos un tercio de la velocidad.
            // Una vez encontrado un tamaño que cabe, se apuran los huecos sueltos que queden.
            while (slots + 1 < experts && fits(slots + 1, with_vision)) ++slots;
            return plan(slots, true);
        }
    }
    return plan(experts, false);
}

bool gemma4_tensor_in_span(const TensorEntry& tensor, uint32_t first_layer, uint32_t end_layer, bool common) {
    // El reparto es de capas de texto; la visión se carga aparte y entera.
    if (tensor.block != "text_model") return true;
    const int layer = layer_index(tensor.name);
    return layer < 0 ? common : layer >= int(first_layer) && layer < int(end_layer);
}

ArchDescriptor gemma4_split_arch(uint32_t layers) {
    ArchDescriptor arch;
    arch.prefix = "text";
    arch.num_layers = layers;
    arch.embedding_name = "token_embedding.weight";
    arch.final_norm_name = "final_norm.weight";
    return arch;
}

Gemma4SplitForward::Gemma4SplitForward(Engine& primary, Engine& secondary,
                                       const std::string& hidden)
    : primary_(primary), secondary_(secondary), hidden_(hidden) {
    primary_.activate();
    capacity_ = primary_.tensors().at(hidden_).size_bytes;
    if (secondary_.tensors().at(hidden_).size_bytes != capacity_) {
        throw std::invalid_argument("Gemma 4 split: hidden differs between GPUs");
    }
    // Sin P2P entre tarjetas de generaciones distintas, cruza por RAM anclada.
    check(cudaHostAlloc(&host_, capacity_, cudaHostAllocPortable), "reservar el cruce");
}

Gemma4SplitForward::~Gemma4SplitForward() {
    if (host_) cudaFreeHost(host_);
}

void Gemma4SplitForward::update_device_cache_pos(int32_t cache_pos, int32_t seq_len) {
    secondary_.activate();
    secondary_.update_device_cache_pos(cache_pos, seq_len);
    primary_.activate();
    primary_.update_device_cache_pos(cache_pos, seq_len);
}

void Gemma4SplitForward::cross(Engine& from, Engine& to) {
    const TensorInfo& source = from.tensors().at(hidden_);
    const size_t bytes = source.numel() * sizeof(uint16_t);
    if (bytes > capacity_) throw std::logic_error("Gemma 4 split: hidden exceeds its buffer");
    check(cudaMemcpyAsync(host_, source.ptr, bytes, cudaMemcpyDeviceToHost,
                          from.config().stream), "bajar hidden");
    check(cudaStreamSynchronize(from.config().stream), "esperar a la GPU de origen");
    to.activate();
    check(cudaMemcpyAsync(to.tensors().at(hidden_).ptr, host_, bytes, cudaMemcpyHostToDevice,
                          to.config().stream), "subir hidden");
}

void Gemma4SplitForward::run(const Parts& parts) {
    primary_.activate();
    primary_.execute(parts.first);
    cross(primary_, secondary_);
    secondary_.execute(parts.rest);
    cross(secondary_, primary_);
    primary_.execute(parts.head);
}

void Gemma4SplitForward::replay(const Parts& parts) {
    primary_.activate();
    primary_.execute_graph_replay(parts.first, PRIMARY_INPUT_GRAPH);
    cross(primary_, secondary_);
    secondary_.execute_graph_replay(parts.rest, SECONDARY_GRAPH);
    cross(secondary_, primary_);
    primary_.execute_graph_replay(parts.head, PRIMARY_HEAD_GRAPH);
}

bool Gemma4SplitForward::graphs_ready() const {
    return primary_.graph_ready(PRIMARY_INPUT_GRAPH) && primary_.graph_ready(PRIMARY_HEAD_GRAPH) &&
           secondary_.graph_ready(SECONDARY_GRAPH);
}

}  // namespace helios
