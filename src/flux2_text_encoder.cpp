#include "flux2_text_encoder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr const char* kIds = "_f2t.ids";
constexpr const char* kCache = "_f2t";

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("codificador FLUX.2: ") + where + ": " + cudaGetErrorString(error));
}

std::vector<uint32_t> parse_layers(const std::string& text) {
    std::vector<uint32_t> layers;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) layers.push_back(uint32_t(std::stoul(item)));
    return layers;
}

}  // namespace

void Flux2TextEncoder::prepare(Engine& engine, const ModelConfig& config) {
    if (config.get<std::string>("image_family", "") != "flux2") throw std::runtime_error("el HNF no es de FLUX.2");
    layers_ = parse_layers(config.get<std::string>("text_hidden_layers", ""));
    tokens_ = uint32_t(config.get<int64_t>("text_max_tokens", 0));
    pad_ = int32_t(config.get<int64_t>("text_pad_token_id", -1));
    if (layers_.empty() || tokens_ == 0 || pad_ < 0) throw std::runtime_error("faltan text_hidden_layers, text_max_tokens o text_pad_token_id");

    arch_ = graph_.detect_architecture(engine, "text", config);
    if (arch_.has_linear() || arch_.has_moe()) throw std::runtime_error("el codificador de FLUX.2 es un Qwen3 denso");
    const uint32_t deepest = *std::max_element(layers_.begin(), layers_.end());
    if (deepest == 0 || deepest > arch_.num_layers) throw std::runtime_error("text_hidden_layers pide más capas de las que trae el HNF");
    hidden_ = uint32_t(config.hidden_size());

    graph_.allocate_scratch(engine, config, arch_, 1, tokens_);
    const uint32_t kv_heads = config.num_key_value_heads(), head_dim = config.head_dim();
    for (uint32_t l = 0; l < deepest; ++l) {
        const std::string base = std::string(kCache) + ".layer" + std::to_string(l);
        engine.tensors().allocate_and_register(base + ".k", {1, tokens_, kv_heads, head_dim}, dtype::FP16());
        engine.tensors().allocate_and_register(base + ".v", {1, tokens_, kv_heads, head_dim}, dtype::FP16());
    }
    engine.tensors().allocate_and_register(kIds, {1, tokens_}, dtype::INT32());
    engine.tensors().allocate_and_register(kOutput, {tokens_, width()}, dtype::FP16());
}

uint32_t Flux2TextEncoder::encode(Engine& engine, const ModelConfig& config, const std::vector<int32_t>& ids) {
    if (tokens_ == 0) throw std::runtime_error("el codificador de FLUX.2 no está preparado");
    const uint32_t real = uint32_t(std::min<size_t>(ids.size(), tokens_));
    if (real == 0) throw std::runtime_error("prompt vacío");
    std::vector<int32_t> padded(tokens_, pad_);
    std::copy(ids.begin(), ids.begin() + real, padded.begin());
    need(cudaMemcpy(engine.tensors().get(kIds)->ptr, padded.data(), padded.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    engine.update_device_cache_pos(0, int32_t(tokens_));

    // Todo el relleno en el mismo prefill: los reales, causales; los de relleno, solo el prompt.
    KVCacheParams cache{kCache, 0, tokens_};
    cache.key_limit = real;
    const uint32_t deepest = *std::max_element(layers_.begin(), layers_.end());
    CommandBuffer embedding = graph_.build_embedding_only(arch_, kIds);
    engine.execute(embedding);
    char* out = static_cast<char*>(engine.tensors().get(kOutput)->ptr);
    const size_t row = size_t(hidden_) * 2;
    for (uint32_t l = 0; l < deepest; ++l) {
        CommandBuffer layer = graph_.build_layer_only(config, arch_, l, 1, tokens_, cache);
        engine.execute(layer);
        for (size_t k = 0; k < layers_.size(); ++k) {
            if (layers_[k] != l + 1) continue;
            engine.sync();
            need(cudaMemcpy2D(out + k * row, layers_.size() * row, engine.tensors().get("_s.hidden")->ptr, row, row, tokens_,
                              cudaMemcpyDeviceToDevice), "copiar capa");
        }
    }
    engine.sync();
    return real;
}

}  // namespace helios
