#include "qimage21_text_encoder.hpp"

#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>

namespace helios {
namespace {

constexpr const char* kIds = "_q21t.ids";
constexpr const char* kCache = "_q21t";

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("codificador Qwen-Image: ") + where + ": " + cudaGetErrorString(error));
}

}  // namespace

void QImage21TextEncoder::prepare(Engine& engine, const ModelConfig& config, uint32_t capacity) {
    const std::string family = config.get<std::string>("image_family", "");
    if (family != "qimage21" && family != "qimage2512") throw std::runtime_error("el HNF no es de Qwen-Image-2.1 ni de 2512");
    if (capacity == 0) throw std::runtime_error("codificador Qwen-Image: capacidad 0");
    arch_ = graph_.detect_architecture(engine, "text", config);
    if (arch_.has_linear() || arch_.has_moe()) throw std::runtime_error("el codificador de Qwen-Image es un modelo denso");
    final_norm_ = family == "qimage2512";
    if (final_norm_ && !engine.tensors().exists("text.final_norm.weight")) throw std::runtime_error("falta text.final_norm");
    hidden_ = uint32_t(config.hidden_size());
    capacity_ = capacity;
    graph_.allocate_scratch(engine, config, arch_, 1, capacity_);
    const uint32_t kv_heads = config.num_key_value_heads(), head_dim = config.head_dim();
    for (uint32_t l = 0; l < arch_.num_layers; ++l) {
        const std::string base = std::string(kCache) + ".layer" + std::to_string(l);
        engine.tensors().allocate_and_register(base + ".k", {1, capacity_, kv_heads, head_dim}, dtype::FP16());
        engine.tensors().allocate_and_register(base + ".v", {1, capacity_, kv_heads, head_dim}, dtype::FP16());
    }
    engine.tensors().allocate_and_register(kIds, {1, capacity_}, dtype::INT32());
    engine.tensors().allocate_and_register(kOutput, {capacity_, hidden_}, dtype::FP16());
}

std::vector<std::string> QImage21TextEncoder::layer_prefixes() const {
    std::vector<std::string> out;
    for (uint32_t l = 0; l < arch_.num_layers; ++l) out.push_back(arch_.prefix + ".layer" + std::to_string(l) + ".");
    return out;
}

void QImage21TextEncoder::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_q21t.", 0) == 0 || name == kOutput) engine.tensors().remove(name);
    }
    graph_.free_scratch(engine);
    capacity_ = 0;
}

uint32_t QImage21TextEncoder::encode(Engine& engine, const ModelConfig& config, const std::vector<int32_t>& ids, uint32_t drop,
                                     const std::vector<uint32_t>& capture, std::vector<std::vector<float>>* captured,
                                     const std::vector<QImage21PromptImage>& images) {
    if (capacity_ == 0) throw std::runtime_error("el codificador de Qwen-Image no está preparado");
    const uint32_t n = uint32_t(ids.size());
    if (n > capacity_) throw std::runtime_error("prompt más largo que la capacidad del codificador");
    if (n <= drop) throw std::runtime_error("prompt vacío");
    need(cudaMemcpy(engine.tensors().get(kIds)->ptr, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), "ids");
    engine.update_device_cache_pos(0, int32_t(n));

    // Posiciones en tres ejes (tiempo, fila, columna), como get_rope_index de Qwen3-VL.
    if (arch_.rope_axes3) {
        std::vector<int32_t> rows(size_t(n) * 3);
        int32_t position = 0;
        uint32_t i = 0;
        for (size_t k = 0; k <= images.size(); ++k) {
            const uint32_t until = k < images.size() ? images[k].start : n;
            if (until < i || until > n) throw std::runtime_error("imagen fuera del prompt");
            for (; i < until; ++i, ++position) rows[3 * i] = rows[3 * i + 1] = rows[3 * i + 2] = position;
            if (k == images.size()) break;
            const QImage21PromptImage& image = images[k];
            if (i + image.rows * image.columns > n) throw std::runtime_error("imagen fuera del prompt");
            for (uint32_t r = 0; r < image.rows; ++r)
                for (uint32_t c = 0; c < image.columns; ++c, ++i) {
                    rows[3 * i] = position;
                    rows[3 * i + 1] = position + int32_t(r);
                    rows[3 * i + 2] = position + int32_t(c);
                }
            position += int32_t(std::max(image.rows, image.columns));
        }
        need(cudaMemcpy(engine.tensors().get("_s.rope3")->ptr, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
             "posiciones");
    } else if (!images.empty()) {
        throw std::runtime_error("el codificador no tiene RoPE 3D y el prompt trae imágenes");
    }

    // Prefill causal de todo el prompt; la salida es el residuo tras la última capa (sin norma final
    // en 2.1, con ella en 2512).
    const KVCacheParams cache{kCache, 0, capacity_};
    CommandBuffer embedding = graph_.build_embedding_only(arch_, kIds);
    engine.execute(embedding);
    half* hidden = static_cast<half*>(engine.tensors().get("_s.hidden")->ptr);
    const cudaStream_t stream = engine.config().stream;
    for (const QImage21PromptImage& image : images) {
        engine.sync();
        need(cudaMemcpy(hidden + size_t(image.start) * hidden_, image.embeds, size_t(image.rows) * image.columns * hidden_ * 2,
                        cudaMemcpyDeviceToDevice), "poner la imagen");
    }
    for (uint32_t l = 0; l < arch_.num_layers; ++l) {
        CommandBuffer layer = graph_.build_layer_only(config, arch_, l, 1, n, cache);
        if (streamer_) streamer_->run(l, layer);
        else engine.execute(layer);
        for (const QImage21PromptImage& image : images) {
            if (l >= image.deepstack.size()) continue;
            engine.sync();
            half* rows = hidden + size_t(image.start) * hidden_;
            kernels::launch_add_fp16(rows, image.deepstack[l], rows, size_t(image.rows) * image.columns * hidden_, stream);
        }
        if (captured && std::find(capture.begin(), capture.end(), l) != capture.end()) {
            engine.sync();
            std::vector<half> raw(size_t(n) * hidden_);
            need(cudaMemcpy(raw.data(), engine.tensors().get("_s.hidden")->ptr, raw.size() * 2, cudaMemcpyDeviceToHost), "capturar");
            captured->emplace_back(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) captured->back()[i] = __half2float(raw[i]);
        }
    }
    // 2512: la salida es la de después de la norma final (hidden_states[-1] de Qwen2.5-VL).
    const char* last = "_s.hidden";
    if (final_norm_) {
        CommandBuffer norm;
        norm.add_rmsnorm("_s.normed", "_s.hidden", "text.final_norm.weight", config.rms_norm_eps());
        engine.execute(norm);
        last = "_s.normed";
    }
    engine.sync();
    const size_t row = size_t(hidden_) * 2;
    need(cudaMemcpy(engine.tensors().get(kOutput)->ptr, static_cast<char*>(engine.tensors().get(last)->ptr) + drop * row,
                    (n - drop) * row, cudaMemcpyDeviceToDevice), "copiar salida");
    return n - drop;
}

}  // namespace helios
