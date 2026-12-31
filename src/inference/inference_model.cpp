// Model: la carga de los pesos que comparten las sesiones (inference_session.hpp), en pasos. Lo
// que cambia de un modelo a otro lo pone su familia (model_family.hpp).

#include "model_family.hpp"
#include "model_capabilities.hpp"

#include <iostream>
#include <stdexcept>

#include "kernels.hpp"

namespace helios {
namespace {

// El stream, las opciones del motor y el fichero abierto, sin cargar nada.
bool open_model(ModelState& s, const Model::Config& config, std::string* error) {
    const cudaError_t stream_status = cudaStreamCreate(&s.compute_stream.handle);
    if (stream_status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA stream: ") + cudaGetErrorString(stream_status));
    }
    s.engine_config.stream = s.compute_stream.handle;
    s.engine_config.attention = config.attention;
    s.use_cuda_graphs = config.use_cuda_graphs;
    if (!s.loader.open(config.hnf_path)) {
        *error = "no pude abrir el HNF";
        return false;
    }
    return true;
}

// Las LoRA sueltas, leídas antes de cargar los pesos para negarse pronto si no valen.
bool prepare_loras(ModelState& s, const Model::Config& config, std::string* error) {
    if (s.family->accepts_head_lora()) {
        s.loose_loras = read_peft_loras(config.lora_paths, s.loader);
        return true;
    }
    if (!config.lora_paths.empty()) {
        *error = "este modelo no admite LoRA: el motor aún no las aplica a Gemma, a Inkling 2 ni a Glimmer";
        return false;
    }
    if (s.loader.lora().size) {
        std::cerr << "[modelo] AVISO: el HNF trae una LoRA que este motor no aplica a este modelo" << std::endl;
    }
    return true;
}

// El motor de la GPU principal y, si el plan la usa, el de la segunda.
void create_engines(ModelState& s) {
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
}

// Con el modelo repartido: las capas de la segunda GPU, y el filtro para que la principal no las cargue.
bool load_second_gpu(ModelState& s, const std::string& path, std::string* error) {
    const uint32_t layers = s.loader.config().num_hidden_layers();
    if (s.split_boundary == 0) {
        std::cerr << "[modelo] todas las capas en GPU 1; embedding y cabeza en GPU 0" << std::endl;
    } else {
        std::cerr << "[modelo] capas 0-" << s.split_boundary - 1 << " en GPU 0, "
                  << s.split_boundary << "-" << layers - 1 << " en GPU 1" << std::endl;
    }
    s.secondary_engine->activate();
    if (!s.secondary_loader.open(path)) {
        *error = s.secondary_loader.last_error();
        return false;
    }
    const uint32_t boundary = s.split_boundary;
    s.secondary_loader.set_tensor_filter([=](const TensorEntry& tensor) {
        return gemma4_tensor_in_span(tensor, boundary, layers, false);
    });
    if (!s.secondary_loader.load_block(BLOCK_TEXT_MODEL, *s.secondary_engine)) {
        *error = s.secondary_loader.last_error();
        return false;
    }
    s.engine->activate();
    s.loader.set_tensor_filter([=](const TensorEntry& tensor) {
        return gemma4_tensor_in_span(tensor, 0, boundary, true);
    });
    return true;
}

// Los adaptadores de imagen y audio que vienen en un HNF aparte.
bool load_modality_file(ModelState& s, const Model::Config& config, std::string* error) {
    if (config.multimodal_hnf_path.empty()) return true;
    if (s.multimodal) {
        *error = "el HNF de texto ya trae visión; sobra --multimodal";
        return false;
    }
    if (!s.modality_loader.open(config.multimodal_hnf_path)) {
        *error = "no pude abrir el HNF multimodal: " + s.modality_loader.last_error();
        return false;
    }
    std::string adapter_error;
    s.multimodal = create_gemma4_unified_adapter(
        *s.engine, s.loader, s.modality_loader, s.gb, s.arch,
        max_prefill_tanda(s.loader, s.is_gemma4), &adapter_error);
    if (!s.multimodal) {
        *error = "no pude crear el adaptador multimodal: " + adapter_error;
        return false;
    }
    return true;
}

}  // namespace

std::unique_ptr<ModelFamily> make_model_family(const HnfLoader& loader) {
    const std::string family = loader.config().get<std::string>("text_family", "");
    if (family == "inkling2") return make_inkling2_family();
    if (family == "muse_glimmer") return make_glimmer_family();
    return loader.has_gemma4_config() ? make_gemma4_family() : make_plain_family();
}

Model::Impl::Impl() = default;
Model::Impl::~Impl() = default;
Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
const Model::Info& Model::info() const { return impl_->info; }
size_t Model::sessions_created() const { return impl_->sesiones; }

std::shared_ptr<Model> Model::load(const Config& config, std::string* error) {
    std::shared_ptr<Model> m(new Model());
    auto& s = *m->impl_;
    try {
        if (!open_model(s, config, error)) return nullptr;
        s.family = make_model_family(s.loader);
        if (!prepare_loras(s, config, error)) return nullptr;
        LoadWindow window{config.max_seq_len, config.auto_max_seq_len};
        if (!s.family->plan(s, config, window, error)) return nullptr;
        s.split_boundary = s.placement.boundary;
        // Si el modelo solo cabe con caché de expertos, los dos cargadores dejan la copia
        // completa de los expertos en RAM.
        s.loader.set_expert_cache_slots(s.placement.expert_cache_slots);
        s.secondary_loader.set_expert_cache_slots(s.placement.expert_cache_slots);
        if (!choose_host_memory(s, error)) return nullptr;

        create_engines(s);
        if (s.split_active() && !load_second_gpu(s, config.hnf_path, error)) return nullptr;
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
        s.max_seq_len = window.tokens;
        if (!s.family->finish(s, error)) return nullptr;
        choose_sampling(s, config);

        const ModelCapabilities caps = inspect_model_capabilities(s.loader);
        if (!s.family->load_vision(s, caps, error)) return nullptr;
        if (!load_modality_file(s, config, error)) return nullptr;
        if (window.automatic && !choose_window_from_free_vram(s, config, error)) return nullptr;
        publish_info(s, caps);
        return m;
    } catch (const std::exception& e) {
        *error = e.what();
        return nullptr;
    }
}

}  // namespace helios
