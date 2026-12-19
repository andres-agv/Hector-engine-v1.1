#include "capa.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "../refine/comprobar.hpp"
#include "kernels.hpp"
#include "qsa_state.hpp"

namespace helios::qwen35_refine {

using refine::check;

EngineConfig engine_config() {
    check(cudaSetDevice(0), "elegir GPU");
    EngineConfig config;
    config.device = 0;
    check(cudaStreamCreate(&config.stream), "crear stream");
    return config;
}

namespace {

int layer_of(const std::string& name) {
    const size_t at = name.find(".layer");
    if (at == std::string::npos) return -1;
    return std::atoi(name.c_str() + at + 6);
}

// Las posiciones de RoPE de tres ejes (iguales en los tres, solo texto) de `n` tokens desde `first`.
// Las deja la sesión en _s.rope3 antes de cada pasada; sin ellas la atención giraría todo a la
// posición 0.
void set_positions(Engine& engine, const ArchDescriptor& arch, uint32_t first, uint32_t n) {
    if (!arch.rope_axes3) return;
    std::vector<int32_t> rows(size_t(n) * 3);
    for (uint32_t i = 0; i < n; ++i) rows[i * 3] = rows[i * 3 + 1] = rows[i * 3 + 2] = int32_t(first + i);
    check(cudaMemcpy(engine.tensors().at("_s.rope3").ptr, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice),
          "posiciones");
}

}  // namespace

// Lo que hay que tener cargado para detectar la arquitectura: las dos capas en las que mira el
// detector (la 0 y la primera de atención) enteras, y de las demás los vectores y el enrutador,
// que bastan para contarlas.
ArchDescriptor probe_architecture(const std::string& path, std::string& layer_types) {
    Engine engine(engine_config());
    kernels::register_all_kernels(engine);
    HnfLoader loader;
    if (!loader.open(path)) throw std::runtime_error(loader.last_error());
    layer_types = loader.config().get<std::string>("layer_types", "");
    if (layer_types.find('l') == std::string::npos) throw std::runtime_error("no es un HNF de la familia Qwen3.5");
    const int attention = int(layer_types.find('a'));
    // El Qwen4 mira además la capa de la PLE (la forma de su tabla, que va mapeada del fichero).
    const int ple = int(loader.config().get<int64_t>("ple_layer", -1));
    loader.set_tensor_filter([=](const TensorEntry& tensor) {
        if (tensor.block != "text_model") return false;
        const int layer = layer_of(tensor.name);
        if (layer < 0) return tensor.shape.size() < 2;
        // Lo que el detector mira en cada capa: el enrutador (cuenta las capas MoE) y, en el Qwen4,
        // el indexador QSA de las de atención. Los dos son pequeños.
        for (const char* part : {".moe.router.weight", ".attn.indexer.qk.weight"})
            if (tensor.name.size() > std::strlen(part) &&
                tensor.name.compare(tensor.name.size() - std::strlen(part), std::string::npos, part) == 0)
                return true;
        return layer == 0 || layer == attention || layer == ple || tensor.shape.size() < 2;
    });
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());
    ArchDescriptor arch = GraphBuilder().detect_architecture(engine, "text", loader.config());
    // El detector busca el embedding y la cabeza entre los tensores; aquí no están.
    if (arch.embedding_name.empty()) arch.embedding_name = "token_embedding.weight";
    return arch;
}

Calibration read_calibration(const HTFTokenizer& tokenizer, const fs::path& dir, size_t token_limit) {
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".txt") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    std::vector<std::vector<int32_t>> ids;
    for (const auto& p : files) ids.push_back(tokenizer.encode(refine::read_text(p), false, false));
    Calibration calibration;
    for (size_t part = 0; calibration.tokens < token_limit; ++part) {
        bool any = false;
        for (const auto& all : ids) {
            if (part * MAX_DOC >= all.size() || calibration.tokens >= token_limit) continue;
            const size_t first = part * MAX_DOC;
            const size_t n = std::min({size_t(MAX_DOC), all.size() - first, token_limit - calibration.tokens});
            if (n < 16) continue;
            calibration.ids.emplace_back(all.begin() + long(first), all.begin() + long(first + n));
            calibration.tokens += n;
            any = true;
        }
        if (!any) break;
    }
    if (calibration.ids.empty()) throw std::runtime_error("no hay .txt con texto en " + dir.string());
    return calibration;
}

std::vector<half> embed_calibration(const std::string& path, const ArchDescriptor& arch, const Calibration& calibration) {
    LayerDevice device(path, 0, true, arch);
    Engine& engine = device.engine;
    const size_t H = device.loader.config().hidden_size();
    std::vector<half> hidden(calibration.tokens * H);
    const CommandBuffer embed = device.builder.build_embedding_only(arch, "ids");
    size_t row = 0;
    for (const auto& document : calibration.ids)
        for (int32_t id : document) {
            check(cudaMemcpy(engine.tensors().at("ids").ptr, &id, 4, cudaMemcpyHostToDevice), "token");
            engine.execute(embed);
            engine.sync();
            check(cudaMemcpy(hidden.data() + row++ * H, engine.tensors().at("_s.hidden").ptr, H * 2, cudaMemcpyDeviceToHost), "embedding");
        }
    return hidden;
}

LayerDevice::LayerDevice(const std::string& path, uint32_t layer, bool input, const ArchDescriptor& arch,
                         uint32_t max_doc_)
    : engine(engine_config()), max_doc(max_doc_) {
    kernels::register_all_kernels(engine);
    if (!loader.open(path)) throw std::runtime_error(loader.last_error());
    loader.set_tensor_filter([=](const TensorEntry& tensor) {
        if (tensor.block != "text_model") return false;
        const int at = layer_of(tensor.name);
        if (input) return at < 0 && tensor.name.find("token_embedding") != std::string::npos;
        return at == int(layer);
    });
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());
    const ModelConfig& config = loader.config();
    builder.allocate_scratch(engine, config, arch, 1, max_doc);
    // El embedding va token a token; la PLE del Qwen4 lee los ids del documento entero.
    engine.tensors().allocate_and_register("ids", {1, input ? 1u : max_doc}, dtype::INT32());
    if (input) return;
    builder.build_embedding_only(arch, "ids");      // solo para que la PLE sepa dónde están los ids
    const auto zeroed = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        engine.tensors().allocate_and_register(name, shape, type);
        state.push_back(engine.tensors().get(name));
    };
    if (arch.is_linear(layer)) {
        zeroed(GraphBuilder::linear_state_name(STATE_PREFIX, layer),
               {arch.lin_value_heads, arch.lin_key_dim, arch.lin_value_dim}, dtype::FP32());
        zeroed(GraphBuilder::linear_conv_name(STATE_PREFIX, layer), {arch.lin_channels(), arch.lin_kernel - 1}, dtype::FP32());
        if (arch.has_ple() && int32_t(layer) == arch.ple_layer) {
            // Como linear_state.hpp: a cero al empezar cada documento, igual que en una sesión.
            zeroed(Qwen4GraphBuilder::ple_conv_name(STATE_PREFIX, layer), {arch.hc_count * arch.hc_width, arch.ple_conv_len()}, dtype::FP32());
            zeroed(Qwen4GraphBuilder::ple_history_name(STATE_PREFIX, layer), {arch.ple_ngram - 1}, dtype::FP32());
        }
    } else {
        const std::string base = std::string(STATE_PREFIX) + ".layer" + std::to_string(layer);
        zeroed(base + ".k", {1, max_doc, config.num_key_value_heads(), config.head_dim()}, dtype::FP16());
        zeroed(base + ".v", {1, max_doc, config.num_key_value_heads(), config.head_dim()}, dtype::FP16());
        // El indexador QSA del Qwen4: sus claves van con la caché, a cero en cada documento.
        if (arch.has_qsa()) {
            QsaState qsa;
            qsa.allocate(engine, STATE_PREFIX, arch, max_doc, max_doc, layer, layer + 1);
            for (const std::string& name : {QsaState::key_name(STATE_PREFIX, layer), QsaState::group_name(STATE_PREFIX, layer),
                                            QsaState::positions_name(STATE_PREFIX), QsaState::mask_name(STATE_PREFIX),
                                            QsaState::scores_name(STATE_PREFIX)})
                state.push_back(engine.tensors().get(name));
        }
    }
}

void LayerDevice::set_rows(uint32_t rows) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_s.", 0) != 0 || name == "_s.logits") continue;
        TensorInfo* t = engine.tensors().get(name);
        if (t && t->shape.size() == 3) t->shape[1] = rows;
    }
}

void run_layer(LayerDevice& device, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer,
               const Calibration& calibration, const std::vector<half>& hidden, std::vector<half>& out,
               Captured* capture) {
    Engine& engine = device.engine;
    const KVCacheParams cache{STATE_PREFIX, 0, device.max_doc};
    const size_t T = calibration.tokens, H = config.hidden_size(), K = arch.moe_top_k;
    const bool streams = arch.has_hc();
    const size_t in_width = streams && layer > 0 ? size_t(arch.hc_count) * H : H;
    const size_t out_width = streams ? size_t(arch.hc_count) * H : H;
    const char* const in_name = streams && layer > 0 ? "_s.hc" : "_s.hidden";
    const char* const out_name = streams ? "_s.hc" : "_s.hidden";
    out.resize(T * out_width);
    if (capture) {
        capture->mlp_input.resize(T * H);
        if (arch.moe_experts) capture->routes.resize(T * K);
    }
    const bool attention = capture && capture->attention;
    if (attention && streams) throw std::runtime_error("el refinado de la atención no lleva hyper-connections");
    // La entrada de la atención sale con la misma norma que usa el grafo, en un búfer aparte;
    // lo que entra a la proyección de salida queda en su scratch al acabar la capa.
    const char* const attn_out_name = arch.is_linear(layer) ? "_s.lin_out" : "_s.attn_out";
    half* d_attn_input = nullptr;
    const half* norm_weight = nullptr;
    if (attention) {
        capture->attn_width = engine.tensors().at(attn_out_name).shape.back();
        capture->attn_input.resize(T * H);
        capture->attn_output.resize(T * capture->attn_width);
        check(cudaMalloc(&d_attn_input, size_t(device.max_doc) * H * 2), "entrada de la atención");
        norm_weight = static_cast<const half*>(
            engine.tensors().at(arch.prefix + ".layer" + std::to_string(layer) + "." + arch.pre_attn_norm + ".weight").ptr);
    }
    size_t row = 0;
    for (const auto& document : calibration.ids) {
        const uint32_t n = uint32_t(document.size());
        for (TensorInfo* t : device.state) check(cudaMemset(t->ptr, 0, t->size_bytes), "estado a cero");
        device.set_rows(n);
        check(cudaMemcpy(engine.tensors().at(in_name).ptr, hidden.data() + row * in_width, size_t(n) * in_width * 2,
                         cudaMemcpyHostToDevice), "subir estados");
        if (arch.has_ple())
            check(cudaMemcpy(engine.tensors().at("ids").ptr, document.data(), size_t(n) * 4, cudaMemcpyHostToDevice), "subir ids");
        if (attention) {
            kernels::launch_rmsnorm_fp16(static_cast<const half*>(engine.tensors().at(in_name).ptr), norm_weight,
                                         d_attn_input, int(n), int(H), config.rms_norm_eps());
            check(cudaMemcpy(capture->attn_input.data() + row * H, d_attn_input, size_t(n) * H * 2,
                             cudaMemcpyDeviceToHost), "bajar entrada de la atención");
        }
        engine.update_device_cache_pos(0, n);
        set_positions(engine, arch, 0, n);
        CommandBuffer commands = device.builder.build_layer_only(config, arch, layer, 1, n, cache);
        engine.execute(commands);
        engine.sync();
        check(cudaMemcpy(out.data() + row * out_width, engine.tensors().at(out_name).ptr, size_t(n) * out_width * 2,
                         cudaMemcpyDeviceToHost), "bajar estados");
        if (capture) {
            check(cudaMemcpy(capture->mlp_input.data() + row * H, engine.tensors().at("_s.normed").ptr, size_t(n) * H * 2,
                             cudaMemcpyDeviceToHost), "bajar entrada de la MLP");
            if (arch.moe_experts)
                check(cudaMemcpy(capture->routes.data() + row * K, engine.tensors().at("_s.moe_indices").ptr, size_t(n) * K * 4,
                                 cudaMemcpyDeviceToHost), "bajar enrutado");
            if (attention)
                check(cudaMemcpy(capture->attn_output.data() + row * capture->attn_width, engine.tensors().at(attn_out_name).ptr,
                                 size_t(n) * capture->attn_width * 2, cudaMemcpyDeviceToHost), "bajar salida de la atención");
        }
        row += n;
    }
    cudaFree(d_attn_input);
}

void run_layer_stepwise(LayerDevice& device, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer,
                        const Calibration& calibration, const std::vector<half>& hidden, std::vector<half>& out) {
    Engine& engine = device.engine;
    const size_t T = calibration.tokens, H = config.hidden_size();
    const bool streams = arch.has_hc();
    const size_t in_width = streams && layer > 0 ? size_t(arch.hc_count) * H : H;
    const size_t out_width = streams ? size_t(arch.hc_count) * H : H;
    const char* const in_name = streams && layer > 0 ? "_s.hc" : "_s.hidden";
    const char* const out_name = streams ? "_s.hc" : "_s.hidden";
    out.resize(T * out_width);
    device.set_rows(1);
    size_t row = 0;
    for (const auto& document : calibration.ids) {
        for (TensorInfo* t : device.state) check(cudaMemset(t->ptr, 0, t->size_bytes), "estado a cero");
        for (uint32_t p = 0; p < uint32_t(document.size()); ++p, ++row) {
            check(cudaMemcpy(engine.tensors().at(in_name).ptr, hidden.data() + row * in_width, in_width * 2,
                             cudaMemcpyHostToDevice), "subir estado");
            if (arch.has_ple())
                check(cudaMemcpy(engine.tensors().at("ids").ptr, &document[p], 4, cudaMemcpyHostToDevice), "subir id");
            engine.update_device_cache_pos(int32_t(p), 1);
            set_positions(engine, arch, p, 1);
            const KVCacheParams cache{STATE_PREFIX, p, device.max_doc};
            engine.execute(device.builder.build_layer_only(config, arch, layer, 1, 1, cache));
            check(cudaMemcpy(out.data() + row * out_width, engine.tensors().at(out_name).ptr, out_width * 2,
                             cudaMemcpyDeviceToHost), "bajar estado");
        }
    }
}

}  // namespace helios::qwen35_refine
