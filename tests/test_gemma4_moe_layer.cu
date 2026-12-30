// Cola MLP + MoE de una capa real contra el oraculo FP32 de
// converter/tools/gemma4_moe_layer_oracle.py. Pesos originales BF16 pasados a FP16.
//
// uso: test_gemma4_moe_layer references/ [salidas/ [payloads/]]
//
// Con un segundo argumento vuelca los 23 tensores que pide
// converter/tools/compare_moe_oracle.py en un directorio nuevo. Con un tercero
// comprueba los payloads de capa 0 del conversor y vuelca su decode en
// salidas-fp16/ y salidas-hq44/.
//
// Las ayudas están en tests/gemma4_moe_layer/: comun.hpp, volcado.cu y payloads.cu.
#include "gemma4_moe_layer/comun.hpp"

namespace gemma4_moe_layer_test {

namespace {

void test_layer(const std::string& references, const std::string& out, const std::string& payloads) {
    const std::string oracle = references + "/layer-00-oracle-fp32";
    // El stream por defecto no se puede capturar en un CUDA Graph.
    helios::EngineConfig engine_config;
    engine_config.attention = helios::AttentionOptions::reference();
    cuda_require(cudaStreamCreate(&engine_config.stream), "stream");
    helios::Engine engine(engine_config);
    helios::kernels::register_all_kernels(engine);
    test_ties(engine, oracle, out);

    helios::ModelConfig config;
    config.set("arch", std::string("gemma4"));
    config.set("num_hidden_layers", int64_t(1));
    config.set("hidden_size", int64_t(H));
    config.set("intermediate_size", int64_t(2112));
    config.set("vocab_size", int64_t(16));
    config.set("num_attention_heads", int64_t(16));
    config.set("num_key_value_heads", int64_t(8));
    config.set("rms_norm_eps", 1.0e-6);
    config.set("hidden_act", std::string("gelu_pytorch_tanh"));

    helios::Gemma4Config gemma;
    gemma.flags = helios::GEMMA4_EXT_FLAG_MOE | helios::GEMMA4_EXT_FLAG_LAYER_SCALAR;
    gemma.moe_experts = E;
    gemma.moe_top_k = K;
    gemma.moe_intermediate_size = I;
    helios::Gemma4LayerConfig layer{};
    layer.head_dim = 256;
    layer.intermediate_size = 2112;
    gemma.layers.push_back(layer);

    helios::ArchDescriptor arch;
    arch.prefix = "text";
    arch.num_layers = 1;

    struct Weight { const char* name; const char* source; std::vector<uint32_t> shape; };
    const std::vector<Weight> weights{
        {"ln_mlp_in.weight", "pre_feedforward_layernorm.weight", {H}},
        {"ln_mlp_branch_post.weight", "post_feedforward_layernorm_1.weight", {H}},
        {"ln_mlp_post.weight", "post_feedforward_layernorm.weight", {H}},
        {"ln_moe_in.weight", "pre_feedforward_layernorm_2.weight", {H}},
        {"ln_moe_branch_post.weight", "post_feedforward_layernorm_2.weight", {H}},
        {"layer_scalar", "layer_scalar", {1}},
        {"mlp.gate.weight", "mlp.gate_proj.weight", {2112, H}},
        {"mlp.up.weight", "mlp.up_proj.weight", {2112, H}},
        {"mlp.down.weight", "mlp.down_proj.weight", {H, 2112}},
        {"moe.router.input_scale", "router.scale", {H}},
        {"moe.router.weight", "router.proj.weight", {E, H}},
        {"moe.router.expert_scale", "router.per_expert_scale", {E}},
        {"moe.experts.gate_up.weight", "experts.gate_up_proj", {E, 2 * I, H}},
        {"moe.experts.down.weight", "experts.down_proj", {E, H, I}},
    };
    LayerFile source(references + "/layer-00-original/layer.safetensors");
    for (const Weight& weight : weights) {
        const auto values = source.read_fp16(std::string("model.language_model.layers.0.") + weight.source);
        void* device = engine.tensors().allocate_and_register(
            std::string("text.layer0.") + weight.name, weight.shape, FP16());
        cuda_require(cudaMemcpy(device, values.data(), values.size() * sizeof(half),
                                cudaMemcpyHostToDevice), weight.name);
    }

    helios::GraphBuilder builder;
    builder.gemma4().allocate_scratch(engine, config, gemma, arch, 1, TOKENS);
    const auto residual = to_half(read_file<float>(oracle + "/residual.f32"));
    const auto want_output = read_file<float>(oracle + "/output.f32");

    set_residual(engine, residual);
    engine.execute(builder.gemma4().build_mlp_ple_tail(engine, config, gemma, arch, 0, 1, TOKENS));

    check_error("logits", scratch_floats(engine, "_s.g4.moe_logits", size_t(TOKENS) * E),
                read_file<float>(oracle + "/router_logits.f32"), 2e-3);
    const auto want_ids = read_file<int32_t>(oracle + "/expert_ids.i32");
    std::vector<int32_t> got_ids(want_ids.size());
    std::vector<float> got_weights(want_ids.size());
    cuda_require(cudaMemcpy(got_ids.data(), engine.tensors().at("_s.g4.moe_indices").ptr,
                            got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "indices");
    cuda_require(cudaMemcpy(got_weights.data(), engine.tensors().at("_s.g4.moe_weights").ptr,
                            got_weights.size() * sizeof(float), cudaMemcpyDeviceToHost), "pesos");
    require(got_ids == want_ids, "expertos elegidos");
    std::cout << "  expertos elegidos: identicos" << std::endl;
    check_error("pesos", got_weights, read_file<float>(oracle + "/expert_weights.f32"), 2e-3);
    check_error("rama de expertos", scratch_floats(engine, "_s.g4.moe_out", size_t(TOKENS) * H),
                read_file<float>(oracle + "/expert_branch_post.f32"), 2e-3);
    check_error("norma comun", scratch_floats(engine, "_s.mlp_out", size_t(TOKENS) * H),
                read_file<float>(oracle + "/common_norm.f32"), 2e-3);
    const auto batched = scratch_floats(engine, HIDDEN, size_t(TOKENS) * H);
    check_error("salida de la capa", batched, want_output, 2e-3);

    // L > 1 y token a token deben dar lo mismo: es lo que comprueba el reparto por experto.
    std::vector<float> one_by_one;
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        engine.execute(builder.gemma4().build_mlp_ple_tail(engine, config, gemma, arch, 0, 1, 1));
        const auto row = scratch_floats(engine, HIDDEN, H);
        one_by_one.insert(one_by_one.end(), row.begin(), row.end());
    }
    check_error("token a token contra lote", one_by_one, batched, 2e-3);

    // La referencia sincroniza: pedir grafo debe caer a ejecucion normal, no capturarla.
    set_residual(engine, residual);
    const auto tail = builder.gemma4().build_mlp_ple_tail(engine, config, gemma, arch, 0, 1, TOKENS);
    engine.execute_graphed(tail);
    check_error("execute_graphed", scratch_floats(engine, HIDDEN, size_t(TOKENS) * H), batched, 1e-6);
    set_residual(engine, residual);
    engine.execute_graph_replay(tail);
    check_error("execute_graph_replay", scratch_floats(engine, HIDDEN, size_t(TOKENS) * H), batched, 1e-6);

    if (!out.empty()) {
        dump_outputs(engine, tail, residual, oracle, out);
        for (const char* name : {"tie_ids.i32", "tie_weights.f32"}) {
            std::filesystem::rename(out + ".ties/" + name, out + "/" + name);
        }
        std::filesystem::remove(out + ".ties");
        std::cout << "  salidas en " << out << std::endl;
    }

    // Un token va por el decode. Aqui los matmul FP16 van por cuBLAS y no se graban,
    // asi que el replay cae a execute; la captura se prueba con la ruta MoE sola.
    const auto count_ops = [](const helios::CommandBuffer& commands, helios::OpTypeID op) {
        return std::count_if(commands.commands().begin(), commands.commands().end(),
                             [&](const helios::Command& cmd) { return cmd.op == op; });
    };
    set_residual(engine, std::vector<half>(residual.begin(), residual.begin() + H));
    const auto decode = builder.gemma4().build_mlp_ple_tail(engine, config, gemma, arch, 0, 1, 1);
    require(count_ops(decode, helios::op::MOE_EXPERTS_DECODE()) == 1 &&
            count_ops(decode, helios::op::MOE_EXPERTS()) == 0, "un token usa el decode");
    engine.execute(decode);
    const auto direct = scratch_floats(engine, HIDDEN, H);
    check_error("decode contra lote", direct,
                std::vector<float>(one_by_one.begin(), one_by_one.begin() + H), 1e-6);
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        engine.execute_graph_replay(decode);
        const auto row = scratch_floats(engine, HIDDEN, H);
        check_error("replay del decode, token " + std::to_string(token), row,
                    std::vector<float>(one_by_one.begin() + size_t(token) * H,
                                       one_by_one.begin() + size_t(token + 1) * H), 1e-6);
    }

    helios::CommandBuffer moe;
    moe.add_moe_route("_s.g4.moe_indices", "_s.g4.moe_weights", "_s.g4.moe_logits",
                      "text.layer0.moe.router.expert_scale", K);
    moe.add_moe_experts_decode("_s.g4.moe_out", HIDDEN, "_s.g4.moe_indices", "_s.g4.moe_weights",
                               "text.layer0.moe.experts.gate_up.weight",
                               "text.layer0.moe.experts.down.weight",
                               "_s.g4.moe_gate_up", "_s.g4.moe_hidden", "_s.g4.moe_rows");
    const auto set_logits = [&](uint32_t token) {
        std::vector<float> logits(E);
        for (uint32_t e = 0; e < E; ++e) logits[e] = std::sin(float(e * (token + 3)) * 0.7f) * 4.0f;
        cuda_require(cudaMemcpy(engine.tensors().at("_s.g4.moe_logits").ptr, logits.data(),
                                E * sizeof(float), cudaMemcpyHostToDevice), "logits");
    };
    std::vector<std::vector<float>> direct_out;
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        set_logits(token);
        engine.execute(moe);
        direct_out.push_back(scratch_floats(engine, "_s.g4.moe_out", H));
    }
    engine.invalidate_graph();
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        set_logits(token);
        engine.execute_graph_replay(moe);
        require(engine.graph_ready(), "la ruta MoE de un token debe grabarse en el grafo");
        check_error("grafo MoE, token " + std::to_string(token),
                    scratch_floats(engine, "_s.g4.moe_out", H), direct_out[token], 1e-6);
    }
    engine.invalidate_graph();

    // Con padding el resultado es el mismo. Las columnas extra llevan pesos de 1:
    // si la entrada no llega a cero se nota en la salida.
    const auto pad_weight = [&](const std::string& name, uint32_t rows, uint32_t cols, uint32_t physical) {
        const helios::TensorInfo& tensor = engine.tensors().at(name);
        const size_t matrices = tensor.numel() / (size_t(rows) * cols);
        const std::vector<uint32_t> shape = tensor.shape.size() == 3
            ? std::vector<uint32_t>{tensor.shape[0], rows, physical}
            : std::vector<uint32_t>{rows, physical};
        const auto values = download<half>(static_cast<const half*>(tensor.ptr), tensor.numel());
        std::vector<half> padded(matrices * rows * physical, __float2half(1.0f));
        for (size_t row = 0; row < matrices * rows; ++row) {
            std::copy_n(values.begin() + row * cols, cols, padded.begin() + row * physical);
        }
        engine.tensors().remove(name);
        void* device = engine.tensors().allocate_and_register(name, shape, FP16());
        cuda_require(cudaMemcpy(device, padded.data(), padded.size() * sizeof(half),
                                cudaMemcpyHostToDevice), "peso con relleno");
    };
    constexpr uint32_t PI = 768, PS = 2304;
    pad_weight("text.layer0.moe.experts.down.weight", H, I, PI);
    pad_weight("text.layer0.mlp.down.weight", H, 2112, PS);
    helios::Gemma4Config padded = gemma;
    padded.layers[0].moe_down.physical_cols = PI;
    padded.layers[0].moe_shared_down.physical_cols = PS;
    builder.gemma4().allocate_scratch(engine, config, padded, arch, 1, TOKENS);
    set_residual(engine, residual);
    const auto padded_batch = builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, TOKENS);
    require(count_ops(padded_batch, helios::op::PAD_COLUMNS()) == 1, "el down compartido se rellena");
    engine.execute(padded_batch);
    check_error("lote con padding", scratch_floats(engine, HIDDEN, size_t(TOKENS) * H), batched, 2e-3);
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        engine.execute(builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, 1));
        check_error("decode con padding, token " + std::to_string(token),
                    scratch_floats(engine, HIDDEN, H),
                    std::vector<float>(one_by_one.begin() + size_t(token) * H,
                                       one_by_one.begin() + size_t(token + 1) * H), 2e-3);
    }

    if (!payloads.empty()) {
        test_payloads(engine, builder, config, padded, arch, source, residual, oracle, out, payloads);
    }

    // Con la bandera y sin dimensiones hay que fallar, no correr con top-k 0.
    helios::Gemma4Config broken = gemma;
    broken.moe_top_k = 0;
    bool rejected = false;
    try {
        builder.gemma4().allocate_scratch(engine, config, broken, arch, 1, 1);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "bandera MoE sin dimensiones");
}

}  // namespace

}  // namespace gemma4_moe_layer_test

using namespace gemma4_moe_layer_test;

int main(int argc, char** argv) {
    require(argc >= 2 && argc <= 4, "uso: test_gemma4_moe_layer references/ [salidas/ [payloads/]]");
    test_layer(argv[1], argc >= 3 ? argv[2] : "", argc == 4 ? argv[3] : "");
    std::cout << "Gemma 4 MoE capa real OK" << std::endl;
    return 0;
}
