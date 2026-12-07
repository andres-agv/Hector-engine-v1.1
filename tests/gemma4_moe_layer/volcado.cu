// Volcado de la cola MoE comando a comando y empates del router.
#include "comun.hpp"

namespace gemma4_moe_layer_test {

// Ejecuta la cola comando a comando y guarda cada salida intermedia, así lo
// volcado es lo que produce el grafo real y no una segunda implementación.
void dump_outputs(helios::Engine& engine, const helios::CommandBuffer& tail,
                  const std::vector<half>& residual, const std::string& oracle, const std::string& out) {
    using namespace helios::kernels;
    require(std::filesystem::create_directory(out), out + " ya existe");
    const size_t tokens = TOKENS;
    const std::map<std::pair<std::string, int>, std::string> steps{
        {{"_s.normed", 1}, "shared_input"},
        {{"_s.mlp_out", 2}, "shared_branch_post"},
        {{"_s.g4.moe_router", 1}, "router_input"},
        {{"_s.g4.moe_logits", 1}, "router_logits"},
        {{"_s.normed", 2}, "expert_input"},
        {{"_s.g4.moe_out", 1}, "expert_sum"},
        {{"_s.g4.moe_out", 2}, "expert_branch_post"},
        {{"_s.mlp_out", 3}, "combined_before_common_norm"},
        {{"_s.mlp_out", 4}, "common_norm"},
        {{HIDDEN, 2}, "output"},
    };
    set_residual(engine, residual);
    std::map<std::string, int> seen;
    int saved = 0;
    for (const auto& command : tail.commands()) {
        engine.execute_command(command);
        const auto step = steps.find({command.output, ++seen[command.output]});
        if (step == steps.end()) continue;
        const uint32_t width = command.output == "_s.g4.moe_logits" ? E : H;
        write_file(out + "/" + step->second + ".f32",
                   scratch_floats(engine, command.output, tokens * width));
        ++saved;
    }
    require(saved == int(steps.size()), "la cola no tiene los pasos esperados");

    const void* logits = engine.tensors().at("_s.g4.moe_logits").ptr;
    const void* indices = engine.tensors().at("_s.g4.moe_indices").ptr;
    const auto ids = download<int32_t>(indices, tokens * K);
    const auto weights = download<float>(engine.tensors().at("_s.g4.moe_weights").ptr, tokens * K);
    write_file(out + "/expert_ids.i32", ids);
    write_file(out + "/expert_weights.f32", weights);

    float* probabilities = nullptr;
    float* normalized = nullptr;
    int32_t* route_ids = nullptr;
    half* unit_scale = nullptr;
    cuda_require(cudaMalloc(&probabilities, tokens * E * sizeof(float)), "probabilidades");
    cuda_require(cudaMalloc(&normalized, tokens * K * sizeof(float)), "normalizados");
    cuda_require(cudaMalloc(&route_ids, tokens * K * sizeof(int32_t)), "ids");
    cuda_require(cudaMalloc(&unit_scale, E * sizeof(half)), "escala");
    const std::vector<half> ones(E, __float2half(1.0f));
    cuda_require(cudaMemcpy(unit_scale, ones.data(), E * sizeof(half), cudaMemcpyHostToDevice), "escala");
    launch_moe_probabilities(static_cast<const float*>(logits), probabilities, TOKENS, E, 0);
    write_file(out + "/router_probabilities.f32", download<float>(probabilities, tokens * E));
    // Con escala 1 moe_route deja justo los pesos renormalizados.
    launch_moe_route(static_cast<const float*>(logits), unit_scale, route_ids, normalized, TOKENS, E, K, 0);
    write_file(out + "/normalized_weights.f32", download<float>(normalized, tokens * K));

    const half* input = static_cast<const half*>(engine.tensors().at("_s.normed").ptr);
    const half* gate_up = static_cast<const half*>(engine.tensors().at("text.layer0.moe.experts.gate_up.weight").ptr);
    const half* down = static_cast<const half*>(engine.tensors().at("text.layer0.moe.experts.down.weight").ptr);
    half* projected = nullptr;
    half* activated = nullptr;
    half* row = nullptr;
    cuda_require(cudaMalloc(&projected, 2 * I * sizeof(half)), "gate_up");
    cuda_require(cudaMalloc(&activated, I * sizeof(half)), "activado");
    cuda_require(cudaMalloc(&row, H * sizeof(half)), "fila");
    std::vector<float> gate, up, gelu_mul, contributions;
    for (size_t token = 0; token < tokens; ++token) {
        for (size_t slot = 0; slot < K; ++slot) {
            const size_t expert = size_t(ids[token * K + slot]);
            launch_matmul_fp16_cublas(input + token * H, gate_up + expert * 2 * I * H, projected, 1, H, 2 * I, 0);
            launch_moe_gate_up_mul(projected, activated, 1, I, I, 0);
            launch_matmul_fp16_cublas(activated, down + expert * H * I, row, 1, I, H, 0);
            const auto gate_up_row = download<half>(projected, 2 * I);
            for (size_t i = 0; i < I; ++i) gate.push_back(__half2float(gate_up_row[i]));
            for (size_t i = 0; i < I; ++i) up.push_back(__half2float(gate_up_row[I + i]));
            for (half value : download<half>(activated, I)) gelu_mul.push_back(__half2float(value));
            const float weight = weights[token * K + slot];
            for (half value : download<half>(row, H)) contributions.push_back(__half2float(value) * weight);
        }
    }
    write_file(out + "/gate.f32", gate);
    write_file(out + "/up.f32", up);
    write_file(out + "/gelu_mul.f32", gelu_mul);
    write_file(out + "/expert_contributions.f32", contributions);

    // El residual y las entradas de empate son lo que recibió el motor, sin tocar.
    for (const char* name : {"residual.f32", "tie_logits.f32", "tie_scales.f32"}) {
        write_file(out + "/" + name, read_file<char>(oracle + "/" + name));
    }
    for (void* p : {static_cast<void*>(probabilities), static_cast<void*>(normalized), static_cast<void*>(route_ids),
                    static_cast<void*>(unit_scale), static_cast<void*>(projected), static_cast<void*>(activated),
                    static_cast<void*>(row)}) {
        cudaFree(p);
    }
}

void test_ties(helios::Engine& engine, const std::string& oracle, const std::string& out) {
    const auto logits = read_file<float>(oracle + "/tie_logits.f32");
    const auto scale = to_half(read_file<float>(oracle + "/tie_scales.f32"));
    const auto want_ids = read_file<int32_t>(oracle + "/tie_ids.i32");
    const auto want_weights = read_file<float>(oracle + "/tie_weights.f32");
    auto& tensors = engine.tensors();
    cudaMemcpy(tensors.allocate_and_register("test.tie.logits", {1, E}, helios::dtype::FP32()), logits.data(),
               logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(tensors.allocate_and_register("test.tie.scale", {E}, FP16()), scale.data(),
               scale.size() * sizeof(half), cudaMemcpyHostToDevice);
    void* ids = tensors.allocate_and_register("test.tie.ids", {1, K}, helios::dtype::INT32());
    void* weights = tensors.allocate_and_register("test.tie.weights", {1, K}, helios::dtype::FP32());

    helios::CommandBuffer commands;
    commands.add_moe_route("test.tie.ids", "test.tie.weights", "test.tie.logits", "test.tie.scale", K);
    engine.execute(commands);
    engine.sync();
    std::vector<int32_t> got_ids(K);
    std::vector<float> got_weights(K);
    cuda_require(cudaMemcpy(got_ids.data(), ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost), "ids");
    cuda_require(cudaMemcpy(got_weights.data(), weights, K * sizeof(float), cudaMemcpyDeviceToHost), "pesos");
    require(got_ids == want_ids, "empate que cruza el puesto k");
    check_error("empates", got_weights, want_weights, 1e-6);
    if (!out.empty()) {
        std::filesystem::create_directories(out + ".ties");
        write_file(out + ".ties/tie_ids.i32", got_ids);
        write_file(out + ".ties/tie_weights.f32", got_weights);
    }
}

}  // namespace gemma4_moe_layer_test
