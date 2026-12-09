// Comandos y contratos del grafo de Gemma 4 con una configuración sintética.
#include "comun.hpp"

namespace gemma4_graph_test {

void test_no_weight_rmsnorm_command(helios::Engine& engine) {
    const std::vector<float> values{1, 2, 3, 4, -2, 0.5f, 1.5f, -3};
    const auto input = to_half(values);
    void* source = engine.tensors().allocate_and_register(
        "test.rms.input", {2, 4}, helios::dtype::FP16());
    engine.tensors().allocate_and_register(
        "test.rms.output", {2, 4}, helios::dtype::FP16());
    cuda_require(cudaMemcpy(source, input.data(), input.size() * sizeof(half),
                            cudaMemcpyHostToDevice), "copy RMS input");

    helios::CommandBuffer commands;
    commands.add_rmsnorm_no_weight(
        "test.rms.output", "test.rms.input", 1.0e-6f, 4);
    require(commands[0].inputs.size() == 1 &&
            commands[0].get<bool>("no_weight", false),
            "weightless RMSNorm command contract");
    engine.execute(commands);
    engine.sync();

    std::vector<half> output(values.size());
    cuda_require(cudaMemcpy(output.data(), engine.tensors().at("test.rms.output").ptr,
                            output.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy RMS output");
    for (size_t row = 0; row < 2; ++row) {
        float sum = 0.0f;
        for (size_t d = 0; d < 4; ++d) {
            const float value = values[row * 4 + d];
            sum += value * value;
        }
        const float inverse = 1.0f / std::sqrt(sum / 4.0f + 1.0e-6f);
        for (size_t d = 0; d < 4; ++d) {
            const float expected = values[row * 4 + d] * inverse;
            require(std::fabs(__half2float(output[row * 4 + d]) - expected) < 0.003f,
                    "weightless RMSNorm command numerical mismatch");
        }
    }
    std::cout << "PASS: executable weightless V RMSNorm command" << std::endl;
}

void test_multitoken_ple_slice(helios::Engine& engine) {
    constexpr uint32_t rows = 6;
    constexpr uint32_t layers = 3;
    constexpr uint32_t dim = 4;
    std::vector<float> values(rows * layers * dim);
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t layer = 0; layer < layers; ++layer) {
            for (uint32_t d = 0; d < dim; ++d) {
                values[(row * layers + layer) * dim + d] =
                    float(row * 100 + layer * 10 + d);
            }
        }
    }
    const auto packed = to_half(values);
    void* source = engine.tensors().allocate_and_register(
        "test.ple.packed", {2, 3, layers * dim}, helios::dtype::FP16());
    engine.tensors().allocate_and_register(
        "test.ple.segment", {2, 3, dim}, helios::dtype::FP16());
    cuda_require(cudaMemcpy(source, packed.data(), packed.size() * sizeof(half),
                            cudaMemcpyHostToDevice), "copy packed PLE");

    helios::CommandBuffer commands;
    commands.add_ple_slice(
        "test.ple.segment", "test.ple.packed", 1, layers, dim);
    engine.execute(commands);
    engine.sync();
    std::vector<half> output(rows * dim);
    cuda_require(cudaMemcpy(output.data(), engine.tensors().at("test.ple.segment").ptr,
                            output.size() * sizeof(half), cudaMemcpyDeviceToHost),
                 "copy PLE segment");
    for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t d = 0; d < dim; ++d) {
            require(__half2float(output[row * dim + d]) ==
                    float(row * 100 + 10 + d),
                    "multi-token PLE slice selected the wrong layer");
        }
    }
    std::cout << "PASS: token-major PLE slice for batch=2, sequence=3" << std::endl;
}

namespace {

helios::ModelConfig synthetic_model() {
    helios::ModelConfig config;
    config.set("arch", std::string("gemma4"));
    config.set("num_hidden_layers", int64_t(35));
    config.set("hidden_size", int64_t(1536));
    config.set("intermediate_size", int64_t(6144));
    config.set("vocab_size", int64_t(262144));
    config.set("num_attention_heads", int64_t(8));
    config.set("num_key_value_heads", int64_t(1));
    config.set("rms_norm_eps", 1.0e-6);
    config.set("hidden_act", std::string("gelu_pytorch_tanh"));
    return config;
}

helios::Gemma4Config synthetic_gemma() {
    helios::Gemma4Config gemma;
    gemma.version = 1;
    gemma.flags = helios::GEMMA4_EXT_FLAG_PLE |
                  helios::GEMMA4_EXT_FLAG_LAYER_SCALAR;
    gemma.ple_hidden_size = 256;
    gemma.num_kv_shared_layers = 20;
    gemma.layers.resize(35);
    for (uint32_t i = 0; i < gemma.layers.size(); ++i) {
        auto& layer = gemma.layers[i];
        layer.attention_kind = (i % 5 == 4) ? 1 : 0;
        layer.sliding_window = layer.attention_kind == 0 ? 512 : 0;
        layer.head_dim = layer.attention_kind == 1 ? 512 : 256;
        layer.intermediate_size = i >= 15 ? 12288 : 6144;
        layer.rope_type = helios::ROPE_PROPORTIONAL;
        layer.rope_theta = 1000000.0f;
        layer.partial_rotary_factor = layer.attention_kind == 1 ? 0.25f : 0.5f;
    }
    return gemma;
}

std::vector<std::string> register_detection_contract(
    helios::Engine& engine, void* dummy) {
    std::vector<std::string> names;
    auto reg = [&](const std::string& name) {
        engine.tensors().register_external(name, dummy, {1}, helios::dtype::FP16());
        names.push_back(name);
    };
    for (uint32_t i = 0; i < 35; ++i) {
        reg("text.layer" + std::to_string(i) + ".ln_attn_in.weight");
    }
    reg("text.layer0.ln_attn_post.weight");
    reg("text.layer0.attn.q_norm.weight");
    reg("text.layer0.mlp.gate.weight");
    reg("text.token_embedding.weight");
    reg("text.final_norm.weight");
    reg("text.lm_head.weight");
    return names;
}

}  // namespace

const helios::Command& command_with_op(const helios::CommandBuffer& commands,
                                       helios::OpTypeID op, size_t occurrence) {
    for (const auto& command : commands.commands()) {
        if (command.op == op) {
            if (occurrence == 0) return command;
            --occurrence;
        }
    }
    std::cerr << "FAIL: required command not found: " << helios::op_name(op) << std::endl;
    std::exit(1);
}

void test_heterogeneous_graph_contract(helios::Engine& engine) {
    void* dummy = nullptr;
    cuda_require(cudaMalloc(&dummy, 1), "allocate detection dummy");
    const auto detection_names = register_detection_contract(engine, dummy);
    const auto config = synthetic_model();
    const auto gemma = synthetic_gemma();

    helios::GraphBuilder builder;
    const auto arch = builder.detect_architecture(engine, "text", config);
    require(arch.num_layers == 35, "Gemma 4 layer detection");
    require(arch.post_attn_norm == "ln_attn_post",
            "Gemma 4 canonical post-attention norm detection");
    require(arch.activation == helios::ActivationType::GELU_NEW,
            "gelu_pytorch_tanh detection");
    builder.gemma4().allocate_scratch(engine, config, gemma, arch, 2, 3);

    require(engine.tensors().at("_s.g4.layer0.q").shape ==
            std::vector<uint32_t>({2, 3, 2048}), "local Q scratch shape");
    require(engine.tensors().at("_s.g4.layer4.q").shape ==
            std::vector<uint32_t>({2, 3, 4096}), "global Q scratch shape");
    require(engine.tensors().at("_s.g4.layer0.gate").shape ==
            std::vector<uint32_t>({2, 3, 6144}), "base MLP scratch shape");
    require(engine.tensors().at("_s.g4.layer15.gate").shape ==
            std::vector<uint32_t>({2, 3, 12288}), "wide MLP scratch shape");

    std::vector<int32_t> tokens(6, 0);
    void* token_ptr = engine.tensors().allocate_and_register(
        "graph.input_tokens", {2, 3}, helios::dtype::INT32());
    cuda_require(cudaMemcpy(token_ptr, tokens.data(), tokens.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice), "copy graph tokens");
    const auto input_commands = builder.gemma4().build_input(
        engine, config, gemma, arch, "graph.input_tokens", 2, 3);
    require(input_commands.size() == 9, "Gemma 4 input graph command count");
    require(input_commands[0].op == helios::op::EMBEDDING() &&
            input_commands[1].op == helios::op::SCALE(),
            "Gemma 4 main embedding order");

    void* mm_tokens = engine.tensors().allocate_and_register(
        "graph.mm_tokens", {1, 3}, helios::dtype::INT32());
    void* mm_ple_tokens = engine.tensors().allocate_and_register(
        "graph.mm_ple_tokens", {1, 3}, helios::dtype::INT32());
    engine.tensors().allocate_and_register(
        "graph.mm_image", {1, 1536}, helios::dtype::FP16());
    void* mm_positions = engine.tensors().allocate_and_register(
        "graph.mm_positions", {1}, helios::dtype::INT32());
    const std::vector<int32_t> mm_ids{2, 0, 7};
    const int32_t mm_position = 1;
    cuda_require(cudaMemcpy(mm_tokens, mm_ids.data(), mm_ids.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice), "copy multimodal tokens");
    cuda_require(cudaMemcpy(mm_ple_tokens, mm_ids.data(),
                            mm_ids.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice), "copy multimodal PLE tokens");
    cuda_require(cudaMemcpy(mm_positions, &mm_position, sizeof(mm_position),
                            cudaMemcpyHostToDevice), "copy multimodal position");
    const helios::Gemma4MultimodalInputNames mm_names{
        "graph.mm_tokens", "graph.mm_ple_tokens",
        "graph.mm_image", "graph.mm_positions"};
    const auto mm_commands = builder.gemma4().build_multimodal_input(
        engine, config, gemma, arch, mm_names, 1, 3);
    require(mm_commands.size() == 10 &&
            mm_commands[0].op == helios::op::EMBEDDING() &&
            mm_commands[1].op == helios::op::SCALE() &&
            mm_commands[2].op == helios::op::SCATTER_ROWS() &&
            mm_commands[3].op == helios::op::EMBEDDING(),
            "Gemma 4 multimodal embedding/scatter/PLE order");
    require(mm_commands[3].inputs[0] == "graph.mm_ple_tokens" &&
            mm_commands[5].inputs[0] == "_s.hidden",
            "Gemma 4 PLE identity/context must use separate sources");

    const auto layer = builder.gemma4().build_single_layer(
        engine, config, gemma, arch, 0, 2, 3, 7);
    // 29 before the fusions: norm+add+norm, gelu+mul twice, norm+add, ple_slice and
    // norm+add+layer_scalar now take 8 commands fewer.
    require(layer.size() == 21, "Gemma 4 explicit layer command count");
    const auto& v_norm = command_with_op(layer, helios::op::RMSNORM(), 3);
    require(v_norm.inputs.size() == 1 && v_norm.get<bool>("no_weight", false) &&
            v_norm.get<uint32_t>("dim", 0) == 256,
            "Gemma 4 V must use weightless per-head RMSNorm");
    const auto& attention = command_with_op(layer, helios::op::ATTENTION());
    require(attention.get<float>("scale", 0.0f) == 1.0f &&
            attention.get<uint32_t>("head_dim", 0) == 256,
            "Gemma 4 local attention scale and head_dim");
    const auto& first_rope = command_with_op(layer, helios::op::ROPE());
    require(first_rope.get<uint32_t>("proportional", 0) == 1 &&
            first_rope.get<uint32_t>("offset", 0) == 7,
            "Gemma 4 proportional RoPE command");
    const auto& ple_gelu = command_with_op(layer, helios::op::GELU_MUL_ROUNDED(), 1);
    require(ple_gelu.inputs.size() == 2 && ple_gelu.inputs[1] == "_s.g4.ple" &&
            ple_gelu.get<uint32_t>("layer", 99) == 0 &&
            ple_gelu.get<uint32_t>("layers", 0) == 35 &&
            ple_gelu.get<uint32_t>("dim", 0) == 256,
            "Gemma 4 packed PLE selection command");
    const auto& attn_residual = command_with_op(layer, helios::op::RMSNORM_RESIDUAL());
    require(attn_residual.get<std::string>("normed", "") == "_s.normed" &&
            attn_residual.get<std::string>("norm2_weight", "").find("ln_mlp_in") != std::string::npos,
            "Gemma 4 attention residual must leave the MLP input normalized");
    require(layer[layer.size() - 1].op == helios::op::RMSNORM_RESIDUAL() &&
            !layer[layer.size() - 1].get<std::string>("scalar", "").empty(),
            "Gemma 4 layer must finish with layer_scalar");

    bool rejected_shared = false;
    try {
        (void)builder.gemma4().build_single_layer(
            engine, config, gemma, arch, 15, 1, 1, 0);
    } catch (const std::invalid_argument&) {
        rejected_shared = true;
    }
    require(rejected_shared, "Phase 5 must reject shared-KV layers explicitly");
    builder.free_scratch(engine);
    engine.tensors().remove("graph.mm_positions");
    engine.tensors().remove("graph.mm_image");
    engine.tensors().remove("graph.mm_ple_tokens");
    engine.tensors().remove("graph.mm_tokens");
    for (const std::string& name : detection_names) engine.tensors().remove(name);
    cudaFree(dummy);
    std::cout << "PASS: heterogeneous Gemma 4 scratch and first local layer graph"
              << std::endl;
}

// With q|k|v and gate|up fused by the loader (HELIOS_FUSE_QKV) the layer makes one
// GEMV for each. Prefill copies the output into q/k/v and gate/up; decode reads
// fixed slices of it and must not emit a split, which would move view pointers.
void test_fused_projection_contract(helios::Engine& engine) {
    void* dummy = nullptr;
    cuda_require(cudaMalloc(&dummy, sizeof(half)), "fused contract dummy");
    auto names = register_detection_contract(engine, dummy);
    for (const char* fused : {"text.layer0.attn.qkv_proj.weight", "text.layer0.mlp.gate_up.weight"}) {
        engine.tensors().register_external(fused, dummy, {1}, helios::dtype::FP16());
        names.push_back(fused);
    }
    const auto config = synthetic_model();
    const auto gemma = synthetic_gemma();
    helios::GraphBuilder builder;
    const auto arch = builder.detect_architecture(engine, "text", config);
    builder.gemma4().allocate_scratch(engine, config, gemma, arch, 2, 3);

    const uint32_t q = config.num_attention_heads() * 256;
    const uint32_t kv = config.num_key_value_heads() * 256;
    const half* base = static_cast<const half*>(engine.tensors().at("_s.g4.qkv_backing").ptr);
    require(engine.tensors().at("_s.g4.layer0.q_dec").ptr == base &&
            engine.tensors().at("_s.g4.layer0.k_dec").ptr == base + q &&
            engine.tensors().at("_s.g4.layer0.v_dec").ptr == base + q + kv,
            "fused q/k/v decode views must slice the GEMV output");
    require(!engine.tensors().exists("_s.g4.layer1.q_dec"),
            "layers without fused weights get no fused views");

    const auto prefill = builder.gemma4().build_single_layer(engine, config, gemma, arch, 0, 2, 3, 7);
    const auto& qkv = command_with_op(prefill, helios::op::MATMUL());
    require(qkv.inputs[1] == "text.layer0.attn.qkv_proj.weight" && qkv.output == "_s.g4.layer0.qkv",
            "fused prefill must project q|k|v in one GEMV");
    const auto& split = command_with_op(prefill, helios::op::SPLIT_QKV());
    require(split.get<uint32_t>("q_size", 0) == q && split.get<uint32_t>("k_size", 0) == kv &&
            split.get<uint32_t>("seq_len", 0) == 6, "fused prefill must copy six rows into q/k/v");
    require(command_with_op(prefill, helios::op::SPLIT_HALF()).get<uint32_t>("split_size", 0) == 6144,
            "fused prefill must copy gate|up");

    const auto decode = builder.gemma4().build_single_layer(engine, config, gemma, arch, 0, 1, 1, 7);
    for (const auto& command : decode.commands()) {
        require(command.op != helios::op::SPLIT_QKV() && command.op != helios::op::SPLIT_HALF(),
                "fused decode must not move view pointers");
    }
    require(command_with_op(decode, helios::op::ATTENTION()).inputs[0] == "_s.g4.layer0.q_dec",
            "fused decode attention must read the q slice");
    const auto& gelu = command_with_op(decode, helios::op::GELU_MUL_ROUNDED());
    require(gelu.inputs[0] == "_s.g4.layer0.gate_dec" && gelu.inputs[1] == "_s.g4.layer0.up_dec",
            "fused decode GELU-mul must read the gate and up slices");

    builder.free_scratch(engine);
    for (const std::string& name : names) engine.tensors().remove(name);
    cudaFree(dummy);
    std::cout << "PASS: fused q/k/v and gate/up projections, prefill and decode" << std::endl;
}

}  // namespace gemma4_graph_test
