// Payloads reales del conversor: descriptor, lectura, salida de la cola y tiempos.
#include "comun.hpp"

namespace gemma4_moe_layer_test {

namespace {

constexpr uint32_t PHYSICAL_I = 768, SHARED_I = 2112, PHYSICAL_SHARED = 2304;

void check_descriptor(const std::string& path, uint32_t role, uint32_t storage, uint32_t rows,
                      uint32_t cols, uint32_t physical, uint32_t experts, size_t payload_bytes) {
    const auto bytes = read_file<char>(path);
    require(bytes.size() == sizeof(helios::Gemma4MoeMatrixBin), path + ": tamaño");
    helios::Gemma4MoeMatrixBin bin{};
    std::memcpy(&bin, bytes.data(), sizeof(bin));
    const bool hq44 = storage == helios::GEMMA4_MOE_STORAGE_HQ44;
    const uint64_t row_bytes = hq44 ? uint64_t{physical} / 256 * 152 : uint64_t{physical} * 2;
    require(bin.role == role && bin.storage == storage && bin.rows == rows && bin.logical_cols == cols &&
            bin.physical_rows == rows && bin.physical_cols == physical && bin.experts == experts &&
            bin.layout == (hq44 ? 1u : 0u) && bin.row_bytes == row_bytes &&
            bin.expert_stride == row_bytes * rows, path + ": campos");
    require(bin.expert_stride * experts == payload_bytes, path + ": el payload no cuadra con el descriptor");
}

std::vector<char> read_payload(const std::string& payloads, const std::string& base, const char* storage,
                               uint32_t role, uint32_t rows, uint32_t cols, uint32_t physical, uint32_t experts) {
    const std::string stem = payloads + "/" + base + "." + storage;
    auto bytes = read_file<char>(stem + ".bin");
    const uint32_t code = std::string(storage) == "hq44" ? helios::GEMMA4_MOE_STORAGE_HQ44
                                                         : helios::GEMMA4_MOE_STORAGE_FP16;
    check_descriptor(stem + ".descriptor.bin", role, code, rows, cols, physical, experts, bytes.size());
    return bytes;
}

void replace_weight(helios::Engine& engine, const std::string& name, const std::vector<uint32_t>& shape,
                    helios::DTypeID type, const std::vector<char>& bytes) {
    engine.tensors().remove(name);
    void* device = engine.tensors().allocate_and_register(name, shape, type);
    require(engine.tensors().at(name).size_bytes == bytes.size(), name + ": tamaño en el registro");
    cuda_require(cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), name);
}

// El payload FP16 debe ser el peso original en las columnas lógicas y cero en el relleno.
void check_fp16_payload(const std::string& label, const std::vector<char>& payload,
                        const std::vector<half>& source, size_t cols, size_t physical) {
    const half* values = reinterpret_cast<const half*>(payload.data());
    const size_t rows = source.size() / cols;
    require(payload.size() == rows * physical * sizeof(half), label + ": filas");
    size_t different = 0, nonzero = 0;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t c = 0; c < physical; ++c) {
            const uint16_t got = __half_as_ushort(values[row * physical + c]);
            if (c >= cols) nonzero += got != 0;
            else different += got != __half_as_ushort(source[row * cols + c]);
        }
    }
    std::cout << "  " << label << " FP16: " << different << " valores distintos del original, "
              << nonzero << " no nulos en el relleno" << std::endl;
    require(different == 0 && nonzero == 0, label + ": payload FP16");
}

// El motor descuantiza el HQ44 y lo compara con el original: es su lectura, no la del conversor.
void check_hq44_payload(const std::string& label, const std::vector<char>& payload, const std::vector<half>& source,
                        size_t matrices, size_t rows, size_t cols, size_t physical, double reported) {
    const size_t stride = rows * (physical / 256) * 152;
    require(payload.size() == matrices * stride, label + ": tamaño HQ44");
    uint8_t* weights = nullptr;
    half* decoded = nullptr;
    cuda_require(cudaMalloc(&weights, stride), label);
    cuda_require(cudaMalloc(&decoded, rows * physical * sizeof(half)), label);
    double error = 0.0, norm = 0.0, padding = 0.0;
    for (size_t matrix = 0; matrix < matrices; ++matrix) {
        cuda_require(cudaMemcpy(weights, payload.data() + matrix * stride, stride, cudaMemcpyHostToDevice), label);
        helios::kernels::launch_dequant_hq44(weights, decoded, int(physical), int(rows), 0);
        const auto got = download<half>(decoded, rows * physical);
        const half* want = source.data() + matrix * rows * cols;
        for (size_t row = 0; row < rows; ++row) {
            for (size_t c = 0; c < physical; ++c) {
                const double value = __half2float(got[row * physical + c]);
                if (c >= cols) {
                    padding = std::max(padding, std::fabs(value));
                    continue;
                }
                const double expected = __half2float(want[row * cols + c]);
                error += (value - expected) * (value - expected);
                norm += expected * expected;
            }
        }
    }
    cudaFree(weights);
    cudaFree(decoded);
    const double relative = std::sqrt(error / norm);
    std::cout << "  " << label << " HQ44 leido por el motor: error " << relative << " (conversor " << reported
              << "), maximo en el relleno " << padding << std::endl;
    require(std::fabs(relative - reported) < 1e-4, label + ": lectura HQ44 distinta del conversor");
    require(padding == 0.0, label + ": relleno HQ44 no nulo");
}

struct DecodeDump {
    std::vector<float> expert_input, weights;
    std::vector<int32_t> ids;
};

// Los 23 tensores del oráculo por la ruta real de decode, un token cada vez.
DecodeDump dump_decode(helios::Engine& engine, helios::GraphBuilder& builder, const helios::ModelConfig& config,
                       const helios::Gemma4Config& gemma, const helios::ArchDescriptor& arch,
                       const std::vector<half>& residual, const std::string& oracle, const std::string& base_out,
                       const std::string& out) {
    using namespace helios::kernels;
    require(std::filesystem::create_directory(out), out + " ya existe");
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
    std::map<std::string, std::vector<float>> saved;
    const auto keep = [&](const std::string& name, const std::vector<float>& values) {
        auto& all = saved[name];
        all.insert(all.end(), values.begin(), values.end());
    };
    DecodeDump dump;
    float* probabilities = nullptr;
    float* normalized = nullptr;
    int32_t* route_ids = nullptr;
    half* unit_scale = nullptr;
    cuda_require(cudaMalloc(&probabilities, E * sizeof(float)), "probabilidades");
    cuda_require(cudaMalloc(&normalized, K * sizeof(float)), "normalizados");
    cuda_require(cudaMalloc(&route_ids, K * sizeof(int32_t)), "ids");
    cuda_require(cudaMalloc(&unit_scale, E * sizeof(half)), "escala");
    const std::vector<half> ones(E, __float2half(1.0f));
    cuda_require(cudaMemcpy(unit_scale, ones.data(), E * sizeof(half), cudaMemcpyHostToDevice), "escala");

    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        const auto tail = builder.gemma4().build_mlp_ple_tail(engine, config, gemma, arch, 0, 1, 1);
        std::map<std::string, int> seen;
        int found = 0;
        for (const auto& command : tail.commands()) {
            engine.execute_command(command);
            const auto step = steps.find({command.output, ++seen[command.output]});
            if (step == steps.end()) continue;
            keep(step->second, scratch_floats(engine, command.output, command.output == "_s.g4.moe_logits" ? E : H));
            ++found;
        }
        require(found == int(steps.size()), "la cola de decode no tiene los pasos esperados");

        const auto ids = download<int32_t>(engine.tensors().at("_s.g4.moe_indices").ptr, K);
        const auto weights = download<float>(engine.tensors().at("_s.g4.moe_weights").ptr, K);
        dump.ids.insert(dump.ids.end(), ids.begin(), ids.end());
        dump.weights.insert(dump.weights.end(), weights.begin(), weights.end());

        const float* logits = static_cast<const float*>(engine.tensors().at("_s.g4.moe_logits").ptr);
        launch_moe_probabilities(logits, probabilities, 1, E, 0);
        keep("router_probabilities", download<float>(probabilities, E));
        launch_moe_route(logits, unit_scale, route_ids, normalized, 1, E, K, 0);
        keep("normalized_weights", download<float>(normalized, K));

        const auto gate_up = download<half>(engine.tensors().at("_s.g4.moe_gate_up").ptr, size_t(K) * 2 * I);
        const auto hidden = download<half>(engine.tensors().at("_s.g4.moe_hidden").ptr, size_t(K) * PHYSICAL_I);
        const auto rows = download<half>(engine.tensors().at("_s.g4.moe_rows").ptr, size_t(K) * H);
        for (uint32_t slot = 0; slot < K; ++slot) {
            for (uint32_t i = 0; i < I; ++i) {
                saved["gate"].push_back(__half2float(gate_up[size_t(slot) * 2 * I + i]));
                saved["gelu_mul"].push_back(__half2float(hidden[size_t(slot) * PHYSICAL_I + i]));
            }
            for (uint32_t i = 0; i < I; ++i) saved["up"].push_back(__half2float(gate_up[size_t(slot) * 2 * I + I + i]));
            for (uint32_t i = 0; i < H; ++i) {
                saved["expert_contributions"].push_back(__half2float(rows[size_t(slot) * H + i]) * weights[slot]);
            }
        }
    }
    dump.expert_input = saved["expert_input"];
    for (const auto& [name, values] : saved) write_file(out + "/" + name + ".f32", values);
    write_file(out + "/expert_ids.i32", dump.ids);
    write_file(out + "/expert_weights.f32", dump.weights);
    for (const char* name : {"residual.f32", "tie_logits.f32", "tie_scales.f32"}) {
        write_file(out + "/" + name, read_file<char>(oracle + "/" + name));
    }
    for (const char* name : {"tie_ids.i32", "tie_weights.f32"}) {
        write_file(out + "/" + name, read_file<char>(base_out + "/" + name));
    }
    for (void* p : {static_cast<void*>(probabilities), static_cast<void*>(normalized),
                    static_cast<void*>(route_ids), static_cast<void*>(unit_scale)}) {
        cudaFree(p);
    }
    return dump;
}

double median_ms(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

size_t unique_experts(const std::vector<int32_t>& ids) {
    std::vector<int32_t> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    return size_t(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
}

// Los expertos que eligió el router real, solos, dentro de un grafo.
void time_decode(helios::Engine& engine, const std::string& label, const DecodeDump& dump) {
    helios::CommandBuffer experts;
    experts.add_moe_experts_decode("_s.g4.moe_out", "_s.normed", "_s.g4.moe_indices", "_s.g4.moe_weights",
                                   "text.layer0.moe.experts.gate_up.weight",
                                   "text.layer0.moe.experts.down.weight",
                                   "_s.g4.moe_gate_up", "_s.g4.moe_hidden", "_s.g4.moe_rows");
    const auto input = to_half(dump.expert_input);
    engine.invalidate_graph();
    std::vector<double> runs;
    for (int run = 0; run < 400; ++run) {
        const size_t token = size_t(run) % TOKENS;
        cuda_require(cudaMemcpy(engine.tensors().at("_s.normed").ptr, input.data() + token * H, H * sizeof(half),
                                cudaMemcpyHostToDevice), "entrada");
        cuda_require(cudaMemcpy(engine.tensors().at("_s.g4.moe_indices").ptr, dump.ids.data() + token * K,
                                K * sizeof(int32_t), cudaMemcpyHostToDevice), "indices");
        cuda_require(cudaMemcpy(engine.tensors().at("_s.g4.moe_weights").ptr, dump.weights.data() + token * K,
                                K * sizeof(float), cudaMemcpyHostToDevice), "pesos");
        const auto start = std::chrono::steady_clock::now();
        engine.execute_graph_replay(experts);
        engine.sync();
        if (run >= 20) {
            runs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
    require(engine.graph_ready(), "los expertos deben grabarse en el grafo");
    engine.invalidate_graph();
    const double ms = median_ms(runs);
    std::cout << "  TIEMPO " << label << ": " << ms << " ms por capa, " << ms * 30 << " ms por 30 capas" << std::endl;
}

}  // namespace

void test_payloads(helios::Engine& engine, helios::GraphBuilder& builder, const helios::ModelConfig& config,
                   const helios::Gemma4Config& padded, const helios::ArchDescriptor& arch, LayerFile& source,
                   const std::vector<half>& residual, const std::string& oracle, const std::string& out,
                   const std::string& payloads) {
    const std::string prefix = "model.language_model.layers.0.";
    const auto source_gate_up = source.read_fp16(prefix + "experts.gate_up_proj");
    const auto source_down = source.read_fp16(prefix + "experts.down_proj");
    const auto source_shared = source.read_fp16(prefix + "mlp.down_proj.weight");
    const std::string gate_up = "text.layer0.moe.experts.gate_up.weight";
    const std::string down = "text.layer0.moe.experts.down.weight";
    const std::string shared = "text.layer0.mlp.down.weight";
    const auto read = [&](const char* storage) {
        return std::array<std::vector<char>, 3>{
            read_payload(payloads, "moe.experts.gate_up.weight", storage, helios::GEMMA4_MOE_ROLE_GATE_UP,
                         2 * I, H, H, E),
            read_payload(payloads, "moe.experts.down.weight", storage, helios::GEMMA4_MOE_ROLE_DOWN,
                         H, I, PHYSICAL_I, E),
            read_payload(payloads, "mlp.down.weight", storage, helios::GEMMA4_MOE_ROLE_SHARED_DOWN,
                         H, SHARED_I, PHYSICAL_SHARED, 1)};
    };
    const auto fp16 = read("fp16");
    const auto hq44 = read("hq44");
    std::cout << "  descriptores y tamaños: correctos en los 6 payloads" << std::endl;

    check_fp16_payload("gate_up", fp16[0], source_gate_up, H, H);
    check_fp16_payload("down", fp16[1], source_down, I, PHYSICAL_I);
    check_fp16_payload("down compartido", fp16[2], source_shared, SHARED_I, PHYSICAL_SHARED);
    check_hq44_payload("gate_up", hq44[0], source_gate_up, E, 2 * I, H, H, 0.05983316);
    check_hq44_payload("down", hq44[1], source_down, E, H, I, PHYSICAL_I, 0.05965538);
    check_hq44_payload("down compartido", hq44[2], source_shared, 1, H, SHARED_I, PHYSICAL_SHARED, 0.06373880);

    const auto load = [&](const std::array<std::vector<char>, 3>& weights, helios::DTypeID type) {
        replace_weight(engine, gate_up, {E, 2 * I, H}, type, weights[0]);
        replace_weight(engine, down, {E, H, PHYSICAL_I}, type, weights[1]);
        replace_weight(engine, shared, {H, PHYSICAL_SHARED}, type, weights[2]);
    };
    load(fp16, FP16());
    const auto fp16_dump = dump_decode(engine, builder, config, padded, arch, residual, oracle, out, out + "-fp16");
    time_decode(engine, "expertos FP16", fp16_dump);
    load(hq44, helios::dtype::HQ44());
    const auto hq44_dump = dump_decode(engine, builder, config, padded, arch, residual, oracle, out, out + "-hq44");
    time_decode(engine, "expertos HQ44", hq44_dump);
    require(fp16_dump.ids == hq44_dump.ids, "el router no depende de los expertos");

    // Prefill: los mismos tokens en lote, contra el decode token a token.
    std::vector<float> one_by_one;
    for (uint32_t token = 0; token < TOKENS; ++token) {
        set_residual(engine, std::vector<half>(residual.begin() + size_t(token) * H,
                                               residual.begin() + size_t(token + 1) * H));
        engine.execute(builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, 1));
        const auto row = scratch_floats(engine, HIDDEN, H);
        one_by_one.insert(one_by_one.end(), row.begin(), row.end());
    }
    set_residual(engine, residual);
    const auto batch = builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, TOKENS);
    engine.execute(batch);
    const auto batched = scratch_floats(engine, HIDDEN, size_t(TOKENS) * H);
    check_error("prefill HQ44 contra decode", batched, one_by_one, 2e-3);
    check_error("prefill HQ44 contra oraculo", batched, read_file<float>(oracle + "/output.f32"), 0.08);

    // Tanda larga: cada experto recibe 9 filas o más y pasa a descuantizar y GEMM.
    constexpr uint32_t REPEATS = 16, LONG = TOKENS * REPEATS;
    std::vector<half> long_residual;
    std::vector<float> long_decode;
    for (uint32_t repeat = 0; repeat < REPEATS; ++repeat) {
        long_residual.insert(long_residual.end(), residual.begin(), residual.end());
        long_decode.insert(long_decode.end(), one_by_one.begin(), one_by_one.end());
    }
    builder.gemma4().allocate_scratch(engine, config, padded, arch, 1, LONG);
    set_residual(engine, long_residual);
    const auto long_batch = builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, LONG);
    engine.execute(long_batch);
    check_error("prefill largo HQ44 contra decode", scratch_floats(engine, HIDDEN, size_t(LONG) * H),
                long_decode, 2e-3);
    // Un token elige los mismos expertos en lote y en decode: no puede depender del camino.
    const auto long_ids = download<int32_t>(engine.tensors().at("_s.g4.moe_indices").ptr, size_t(LONG) * K);
    for (size_t i = 0; i < long_ids.size(); ++i) {
        require(long_ids[i] == hq44_dump.ids[i % hq44_dump.ids.size()], "ids del prefill largo");
    }
    std::cout << "  ids del prefill largo: identicos al decode" << std::endl;
    std::vector<double> long_prefill;
    for (int run = 0; run < 12; ++run) {
        set_residual(engine, long_residual);
        const auto start = std::chrono::steady_clock::now();
        engine.execute(long_batch);
        engine.sync();
        if (run >= 2) {
            long_prefill.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
    std::cout << "  TIEMPO cola de prefill HQ44, " << LONG << " tokens: " << median_ms(long_prefill)
              << " ms por capa" << std::endl;
    builder.gemma4().allocate_scratch(engine, config, padded, arch, 1, TOKENS);

    const auto short_batch = builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, TOKENS);
    std::vector<double> prefill;
    for (int run = 0; run < 24; ++run) {
        set_residual(engine, residual);
        const auto start = std::chrono::steady_clock::now();
        engine.execute(short_batch);
        engine.sync();
        if (run >= 4) {
            prefill.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
    std::cout << "  TIEMPO cola de prefill HQ44, " << TOKENS << " tokens y " << unique_experts(hq44_dump.ids)
              << " expertos: " << median_ms(prefill) << " ms por capa" << std::endl;

    set_residual(engine, std::vector<half>(residual.begin(), residual.begin() + H));
    const auto tail = builder.gemma4().build_mlp_ple_tail(engine, config, padded, arch, 0, 1, 1);
    engine.invalidate_graph();
    std::vector<double> runs;
    for (int run = 0; run < 240; ++run) {
        const size_t token = size_t(run) % TOKENS;
        set_residual(engine, std::vector<half>(residual.begin() + token * H, residual.begin() + (token + 1) * H));
        const auto start = std::chrono::steady_clock::now();
        engine.execute_graph_replay(tail);
        engine.sync();
        if (run >= 20) {
            runs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
    require(engine.graph_ready(), "la cola debe grabarse en el grafo");
    engine.invalidate_graph();
    std::cout << "  TIEMPO cola completa HQ44 en grafo: " << median_ms(runs) << " ms por capa" << std::endl;
}

}  // namespace gemma4_moe_layer_test
