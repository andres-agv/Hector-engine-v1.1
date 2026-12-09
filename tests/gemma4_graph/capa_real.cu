// Capas reales de Gemma 4 contra la CPU: las locales hasta la primera global y la cola
// MLP/PLE de la primera capa con el MLP ancho (las capas salen del GM4X del modelo).
#include "referencia_cpu.hpp"

namespace gemma4_graph_test {

namespace {

// La capa lee su trozo del PLE directamente del PLE empaquetado (sin copiarlo
// a un tensor aparte): su gelu_mul tiene que leer _s.g4.ple con su índice.
void require_ple_slice(const helios::CommandBuffer& commands, uint32_t layer,
                       uint32_t layers, const std::string& label) {
    // El MLP tiene otro gelu_mul: se busca el que lee el PLE.
    for (const auto& command : commands.commands()) {
        if (command.op != helios::op::GELU_MUL_ROUNDED() || command.input(1) != "_s.g4.ple") continue;
        require(command.get<uint32_t>("layer", ~0u) == layer &&
                    command.get<uint32_t>("layers", 0) == layers,
                label + " graph consumed the wrong PLE segment");
        return;
    }
    require(false, label + " graph does not read the packed PLE");
}

}  // namespace

void test_real_first_local_layer(helios::Engine& engine,
                                 const std::string& path) {
    constexpr uint32_t token_id = 42;
    helios::HnfLoader loader;
    require(loader.load_metadata(path), "cannot load real Gemma 4 metadata");
    require(loader.config().arch() == "gemma4" && loader.has_gemma4_config(),
            "real graph test requires Gemma 4 GM4X");
    const auto& config = loader.config();
    const auto& gemma = loader.gemma4_config();
    const uint32_t hidden = config.hidden_size();
    const uint32_t ple_width = config.num_hidden_layers() * gemma.ple_hidden_size;
    // Las capas que se prueban salen del GM4X del modelo, no de un E4B concreto:
    // la cadena llega hasta la primera capa global (otro head_dim) y la cola
    // ancha es la primera capa con un MLP más ancho que la capa 0.
    uint32_t global_layer = 0;
    uint32_t wide_layer = 0;
    for (uint32_t i = 1; i < gemma.layers.size(); ++i) {
        if (!global_layer && gemma.layers[i].head_dim != gemma.layers[0].head_dim) global_layer = i;
        if (!wide_layer && gemma.layers[i].intermediate_size > gemma.layers[0].intermediate_size)
            wide_layer = i;
    }
    require(global_layer >= 2 && global_layer <= 8,
            "real graph test expects a global layer among layers 2-8");
    const uint32_t wide_intermediate = gemma.layers[wide_layer].intermediate_size;

    const auto& main = tensor_named(loader, "text.token_embedding.weight");
    const auto& ple = tensor_named(loader, "text.ple.token_embedding.weight");
    // Solo la fila del token: el tamaño de una fila sale del tensor entero, así
    // vale para cualquier formato de los embeddings.
    const size_t main_row_bytes = main.size / main.shape.at(0);
    const size_t ple_row_bytes = ple.size / ple.shape.at(0);
    upload_bytes(engine, main.name, {1, hidden}, dtype_id(main.dtype),
                 read_bytes(path, main.offset + uint64_t(token_id) * main_row_bytes,
                            main_row_bytes));
    upload_bytes(engine, ple.name, {1, ple_width}, dtype_id(ple.dtype),
                 read_bytes(path, ple.offset + uint64_t(token_id) * ple_row_bytes,
                            ple_row_bytes));
    upload_tensor(engine, loader, path, "text.ple.model_projection.weight");
    upload_tensor(engine, loader, path, "text.ple.projection_norm.weight");

    const std::vector<std::string> layer_weights{
        "attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight",
        "attn.o_proj.weight", "attn.q_norm.weight", "attn.k_norm.weight",
        "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight",
        "ln_attn_in.weight", "ln_attn_post.weight", "ln_mlp_in.weight",
        "ln_mlp_post.weight", "ln_ple_post.weight", "ple.input_gate.weight",
        "ple.projection.weight", "layer_scalar"
    };
    for (uint32_t layer = 0; layer <= global_layer; ++layer) {
        for (const std::string& suffix : layer_weights) {
            // Las capas k_eq_v sacan V de k_proj y no traen v_proj.
            if (suffix == "attn.v_proj.weight" && gemma.layers[layer].k_eq_v()) continue;
            upload_tensor(engine, loader, path,
                          "text.layer" + std::to_string(layer) + '.' + suffix);
        }
    }
    const std::vector<std::string> tail_weights{
        "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight",
        "ln_mlp_in.weight", "ln_mlp_post.weight", "ln_ple_post.weight",
        "ple.input_gate.weight", "ple.projection.weight", "layer_scalar"
    };
    for (const std::string& suffix : tail_weights) {
        if (wide_layer == 0) break;
        upload_tensor(engine, loader, path,
                      "text.layer" + std::to_string(wide_layer) + '.' + suffix);
    }

    helios::ArchDescriptor arch;
    arch.prefix = "text";
    arch.num_layers = config.num_hidden_layers();
    arch.use_qk_norm = true;
    arch.has_gate = true;
    arch.mlp_gate_name = "gate";
    arch.mlp_up_name = "up";
    arch.mlp_down_name = "down";
    arch.pre_attn_norm = "ln_attn_in";
    arch.post_attn_norm = "ln_attn_post";
    arch.embedding_name = "token_embedding.weight";
    arch.final_norm_name = "final_norm.weight";
    arch.lm_head_name = "lm_head.weight";
    arch.activation = helios::ActivationType::GELU_NEW;
    arch.compute_dtype = helios::dtype::FP16();

    const int32_t compact_token = 0;
    void* token_ptr = engine.tensors().allocate_and_register(
        "real.input_tokens", {1, 1}, helios::dtype::INT32());
    cuda_require(cudaMemcpy(token_ptr, &compact_token, sizeof(compact_token),
                            cudaMemcpyHostToDevice), "copy real compact token");

    helios::GraphBuilder builder;
    builder.gemma4().allocate_scratch(engine, config, gemma, arch, 1, 1);
    const auto input_commands = builder.gemma4().build_input(
        engine, config, gemma, arch, "real.input_tokens", 1, 1);
    engine.execute(input_commands);
    engine.sync();

    std::vector<half> initial_hidden_half(hidden);
    std::vector<half> packed_ple(ple_width);
    cuda_require(cudaMemcpy(initial_hidden_half.data(),
                            engine.tensors().at("_s.hidden").ptr,
                            initial_hidden_half.size() * sizeof(half),
                            cudaMemcpyDeviceToHost),
                 "copy real scaled embedding");
    cuda_require(cudaMemcpy(packed_ple.data(), engine.tensors().at("_s.g4.ple").ptr,
                            packed_ple.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy packed PLE");
    std::vector<float> cpu_initial_hidden(hidden);
    for (size_t i = 0; i < hidden; ++i) {
        cpu_initial_hidden[i] = __half2float(initial_hidden_half[i]);
    }
    auto cpu_segment = [&](uint32_t layer) {
        std::vector<float> result(gemma.ple_hidden_size);
        const size_t offset = size_t(layer) * gemma.ple_hidden_size;
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = __half2float(packed_ple[offset + i]);
        }
        return result;
    };

    const auto layer_commands = builder.gemma4().build_single_layer(
        engine, config, gemma, arch, 0, 1, 1, 0);
    for (size_t i = 0; i < layer_commands.size(); ++i) {
        try {
            engine.execute_command(layer_commands[i]);
            engine.sync();
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "real layer command " + std::to_string(i) + " (" +
                helios::op_name(layer_commands[i].op) + ") failed: " + error.what());
        }
    }

    std::vector<half> output(hidden);
    cuda_require(cudaMemcpy(output.data(), engine.tensors().at("_s.hidden").ptr,
                            output.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy real first-layer output");
    float maximum = 0.0f;
    float mean = 0.0f;
    for (half encoded : output) {
        const float value = __half2float(encoded);
        require(std::isfinite(value), "real first layer produced non-finite output");
        maximum = std::max(maximum, std::fabs(value));
        mean += value;
    }
    mean /= float(output.size());
    require(maximum > 0.0f && maximum < 10000.0f,
            "real first-layer output magnitude is implausible");

    const auto cpu_output = cpu_real_layer_reference(
        loader, path, 0, cpu_initial_hidden, cpu_segment(0));
    float maximum_error = 0.0f;
    for (size_t i = 0; i < output.size(); ++i) {
        const float actual = __half2float(output[i]);
        const float absolute = std::fabs(actual - cpu_output[i]);
        maximum_error = std::max(maximum_error, absolute);
        require(absolute <= 0.20f + 0.04f * std::fabs(cpu_output[i]),
                "real Gemma 4 layer 0 differs from CPU reference at element " +
                std::to_string(i) + " (GPU " + std::to_string(actual) +
                ", CPU " + std::to_string(cpu_output[i]) + ")");
    }

    require_ple_slice(layer_commands, 0, config.num_hidden_layers(), "real layer 0");
    std::cout << "PASS: real compact token 42 through Gemma 4 layer 0"
              << " (mean=" << mean << ", max_abs=" << maximum
              << ", max_cpu_error=" << maximum_error << ")" << std::endl;

    const auto layer1_commands = builder.gemma4().build_single_layer(
        engine, config, gemma, arch, 1, 1, 1, 0);
    engine.execute(layer1_commands);
    engine.sync();
    std::vector<half> output1(hidden);
    cuda_require(cudaMemcpy(output1.data(), engine.tensors().at("_s.hidden").ptr,
                            output1.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy real second-layer output");
    const auto cpu_output1 = cpu_real_layer_reference(
        loader, path, 1, cpu_output, cpu_segment(1));
    float maximum_error1 = 0.0f;
    float maximum1 = 0.0f;
    for (size_t i = 0; i < output1.size(); ++i) {
        const float actual = __half2float(output1[i]);
        require(std::isfinite(actual), "real second layer produced non-finite output");
        const float absolute = std::fabs(actual - cpu_output1[i]);
        maximum_error1 = std::max(maximum_error1, absolute);
        maximum1 = std::max(maximum1, std::fabs(actual));
        require(absolute <= 0.30f + 0.05f * std::fabs(cpu_output1[i]),
                "real Gemma 4 layer 1 differs from CPU reference at element " +
                std::to_string(i));
    }
    require_ple_slice(layer1_commands, 1, config.num_hidden_layers(), "real layer 1");
    std::cout << "PASS: real compact token 42 through Gemma 4 layer 1"
              << " (max_abs=" << maximum1
              << ", max_cpu_error=" << maximum_error1 << ")" << std::endl;

    std::vector<float> cpu_chain = cpu_output1;
    for (uint32_t layer_index = 2; layer_index <= global_layer; ++layer_index) {
        const auto commands = builder.gemma4().build_single_layer(
            engine, config, gemma, arch, layer_index, 1, 1, 0);
        const auto& attention = command_with_op(commands, helios::op::ATTENTION());
        const uint32_t expected_head_dim = gemma.layers[layer_index].head_dim;
        require(attention.get<uint32_t>("head_dim", 0) == expected_head_dim,
                "real layer uses the wrong GM4X head_dim");
        execute_checked_fp16(
            engine, commands, "real layer " + std::to_string(layer_index));

        std::vector<half> gpu(hidden);
        cuda_require(cudaMemcpy(gpu.data(), engine.tensors().at("_s.hidden").ptr,
                                gpu.size() * sizeof(half), cudaMemcpyDeviceToHost),
                     "copy real chained layer output");
        cpu_chain = cpu_real_layer_reference(
            loader, path, layer_index, cpu_chain, cpu_segment(layer_index));
        float maximum_error_chain = 0.0f;
        float maximum_chain = 0.0f;
        for (size_t i = 0; i < gpu.size(); ++i) {
            const float actual = __half2float(gpu[i]);
            const float absolute = std::fabs(actual - cpu_chain[i]);
            maximum_error_chain = std::max(maximum_error_chain, absolute);
            maximum_chain = std::max(maximum_chain, std::fabs(actual));
            require(absolute <= 0.40f + 0.06f * std::fabs(cpu_chain[i]),
                    "real chained Gemma 4 layer differs from CPU reference at layer " +
                    std::to_string(layer_index) + ", element " + std::to_string(i));
        }
        std::cout << "PASS: real chained Gemma 4 layer " << layer_index
                  << " head_dim=" << expected_head_dim
                  << " (max_abs=" << maximum_chain
                  << ", max_cpu_error=" << maximum_error_chain << ")" << std::endl;
    }

    if (wide_layer == 0) {
        // El E4B compacto de ahora tiene todas las capas con el mismo MLP.
        std::cout << "SKIP: this model has no double-wide MLP layer" << std::endl;
        builder.free_scratch(engine);
        return;
    }
    const std::string wide_gate = "_s.g4.layer" + std::to_string(wide_layer) + ".gate";
    require(engine.tensors().at(wide_gate).shape.back() == wide_intermediate,
            "real layer " + std::to_string(wide_layer) + " must expose double-wide MLP scratch");
    const auto wide_tail = builder.gemma4().build_mlp_ple_tail(
        engine, config, gemma, arch, wide_layer, 1, 1);
    execute_checked_fp16(engine, wide_tail, "real double-wide MLP/PLE tail");
    std::vector<half> wide_gpu(hidden);
    cuda_require(cudaMemcpy(wide_gpu.data(), engine.tensors().at("_s.hidden").ptr,
                            wide_gpu.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy double-wide MLP/PLE output");
    const auto wide_cpu = cpu_real_mlp_ple_tail(
        loader, path, wide_layer, cpu_chain, cpu_segment(wide_layer));
    float maximum_wide_error = 0.0f;
    for (size_t i = 0; i < wide_gpu.size(); ++i) {
        const float actual = __half2float(wide_gpu[i]);
        const float absolute = std::fabs(actual - wide_cpu[i]);
        maximum_wide_error = std::max(maximum_wide_error, absolute);
        require(std::isfinite(actual), "double-wide MLP/PLE produced non-finite output");
        require(absolute <= 0.40f + 0.06f * std::fabs(wide_cpu[i]),
                "double-wide Gemma 4 MLP/PLE differs from CPU reference at element " +
                std::to_string(i));
    }
    std::cout << "PASS: real layer " << wide_layer << " double-wide MLP/PLE tail"
              << " (intermediate=" << wide_intermediate << ", max_cpu_error="
              << maximum_wide_error << ")" << std::endl;
    builder.free_scratch(engine);
}

}  // namespace gemma4_graph_test
