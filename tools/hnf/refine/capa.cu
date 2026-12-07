#include "capa.hpp"

#include <iostream>
#include <stdexcept>

#include "gemma4_split.hpp"
#include "kernels.hpp"

namespace helios::refine {

void check(cudaError_t error, const std::string& what) {
    if (error != cudaSuccess) throw std::runtime_error(what + ": " + cudaGetErrorString(error));
}
void check(cublasStatus_t status, const std::string& what) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(what + ": cuBLAS " + std::to_string(int(status)));
}
double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

EngineConfig engine_config() {
    check(cudaSetDevice(0), "elegir GPU");
    EngineConfig config;
    config.device = 0;
    check(cudaStreamCreate(&config.stream), "crear stream");
    config.use_split_attention = true;
    config.use_coalesced_prefill = true;
    config.use_flash_decode = true;
    config.flash_decode_min_seq = 1024;
    config.use_gemm_prefill = true;
    config.use_flash_prefill = true;
    return config;
}

LayerDevice::LayerDevice(const std::string& path, uint32_t layer, bool input, const ArchDescriptor& arch)
    : engine(engine_config()) {
    kernels::register_all_kernels(engine);
    if (!loader.open(path)) throw std::runtime_error(loader.last_error());
    const uint32_t first = layer, end = input ? layer : layer + 1;
    loader.set_tensor_filter([=](const TensorEntry& tensor) { return gemma4_tensor_in_span(tensor, first, end, input); });
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());
    builder.allocate_gemma4_scratch(engine, loader.config(), loader.gemma4_config(), arch, 1, PREFILL_CHUNK);
    if (!input) {
        if (!cache.allocate(loader.gemma4_config(), loader.config().num_key_value_heads(), 1, MAX_SEQ, PREFILL_CHUNK,
                            nullptr, first, end)) {
            throw std::runtime_error("no pude reservar la caché KV");
        }
        cache.register_tensors(engine, "_kv");
    }
}

std::vector<half> embed_calibration(const std::string& model_path, const ArchDescriptor& arch,
                                    const ModelConfig& config, const Gemma4Config& gemma,
                                    const Calibration& calibration,
                                    std::chrono::steady_clock::time_point start) {
    const uint32_t H = config.hidden_size();
    LayerDevice device(model_path, 0, true, arch);
    Engine& engine = device.engine;
    int32_t* tokens = static_cast<int32_t*>(engine.tensors().allocate_and_register("ids", {1, PREFILL_CHUNK}, dtype::INT32(), true));
    engine.tensors().at("ids").shape = {1, 1};
    const CommandBuffer embed = device.builder.build_gemma4_input(engine, config, gemma, arch, "ids", 1, 1);
    std::vector<half> hidden(calibration.tokens * H);
    size_t row = 0;
    for (const auto& document : calibration.ids)
        for (int32_t id : document) {
            check(cudaMemcpy(tokens, &id, 4, cudaMemcpyHostToDevice), "token");
            engine.execute(embed);
            engine.sync();
            check(cudaMemcpy(hidden.data() + row++ * H, engine.tensors().at(HIDDEN).ptr, H * 2, cudaMemcpyDeviceToHost), "embedding");
        }
    std::cerr << "embedding de la calibración en " << seconds_since(start) << " s" << std::endl;
    return hidden;
}

LayerPass::LayerPass(const std::string& model_path, uint32_t layer, const ArchDescriptor& arch,
                     const ModelConfig& config, const Gemma4Config& gemma, const Calibration& calib,
                     uint32_t down_physical, bool capture_down)
    : device(model_path, layer, false, arch),
      commands(device.builder.build_gemma4_layer_cached(device.engine, config, gemma, arch, layer, 1, 1, cache)),
      calibration(calib), K(gemma.moe_top_k), H(config.hidden_size()), P(down_physical),
      T(calib.tokens) {
    Engine& engine = device.engine;
    d_hidden = static_cast<half*>(engine.tensors().at(HIDDEN).ptr);
    d_normed = static_cast<const half*>(engine.tensors().at("_s.normed").ptr);
    d_indices = static_cast<const int32_t*>(engine.tensors().at("_s.g4.moe_indices").ptr);
    d_slot_hidden = static_cast<const half*>(engine.tensors().at("_s.g4.moe_hidden").ptr);
    stream = engine.config().stream;
    check(cudaMalloc(&d_states_in, T * H * 2), "estados de entrada");
    check(cudaMalloc(&d_states_out, T * H * 2), "estados de salida");
    check(cudaMalloc(&d_moe_input, T * H * 2), "entradas MoE");
    check(cudaMalloc(&d_routes, T * K * 4), "enrutados");
    if (capture_down) check(cudaMalloc(&d_down_input, T * K * P * 2), "entradas de down");
    // Posición y longitud de cada token, ya en la GPU: copiarlas de dispositivo a
    // dispositivo no sincroniza el stream, a diferencia de update_device_cache_pos.
    {
        std::vector<int32_t> positions(2 * T);
        size_t row = 0;
        for (const auto& document : calibration.ids)
            for (uint32_t position = 0; position < document.size(); ++position, ++row) {
                positions[2 * row] = int32_t(position);
                positions[2 * row + 1] = int32_t(position) + 1;
            }
        check(cudaMalloc(&d_positions, positions.size() * 4), "posiciones");
        check(cudaMemcpy(d_positions, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice), "subir posiciones");
    }
    engine.alloc_device_cache_pos();
    d_cache_pos = engine.device_cache_pos();
    d_total_seq = engine.device_total_seq();
}

void LayerPass::run(const std::vector<half>& hidden, bool capture, std::vector<half>* out) {
    Engine& engine = device.engine;
    check(cudaMemcpy(d_states_in, hidden.data(), T * H * 2, cudaMemcpyHostToDevice), "subir estados");
    size_t row = 0;
    for (const auto& document : calibration.ids) {
        for (uint32_t position = 0; position < document.size(); ++position, ++row) {
            check(cudaMemcpyAsync(d_hidden, d_states_in + row * H, H * 2, cudaMemcpyDeviceToDevice, stream), "estado");
            check(cudaMemcpyAsync(d_cache_pos, d_positions + 2 * row, 4, cudaMemcpyDeviceToDevice, stream), "posición");
            check(cudaMemcpyAsync(d_total_seq, d_positions + 2 * row + 1, 4, cudaMemcpyDeviceToDevice, stream), "longitud");
            engine.execute_graph_replay(commands);
            if (capture) {
                check(cudaMemcpyAsync(d_moe_input + row * H, d_normed, H * 2, cudaMemcpyDeviceToDevice, stream), "entrada MoE");
                check(cudaMemcpyAsync(d_routes + row * K, d_indices, K * 4, cudaMemcpyDeviceToDevice, stream), "enrutado");
                if (d_down_input)
                    check(cudaMemcpyAsync(d_down_input + row * K * P, d_slot_hidden, K * P * 2, cudaMemcpyDeviceToDevice, stream), "entrada de down");
            }
            if (out) check(cudaMemcpyAsync(d_states_out + row * H, d_hidden, H * 2, cudaMemcpyDeviceToDevice, stream), "salida");
        }
    }
    check(cudaStreamSynchronize(stream), "pasada");
    if (capture) {
        moe_input.resize(T * H); routes.resize(T * K);
        check(cudaMemcpy(moe_input.data(), d_moe_input, T * H * 2, cudaMemcpyDeviceToHost), "bajar entradas MoE");
        check(cudaMemcpy(routes.data(), d_routes, T * K * 4, cudaMemcpyDeviceToHost), "bajar enrutados");
    }
    if (out) {
        out->resize(T * H);
        check(cudaMemcpy(out->data(), d_states_out, T * H * 2, cudaMemcpyDeviceToHost), "bajar estados");
    }
}

}  // namespace helios::refine
