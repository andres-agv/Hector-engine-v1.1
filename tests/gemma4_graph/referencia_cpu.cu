// Referencia de CPU de una capa real de Gemma 4: matmul cuantizado, RMSNorm, cola MLP/PLE.
#include "referencia_cpu.hpp"

namespace gemma4_graph_test {

const helios::TensorEntry& tensor_named(const helios::HnfLoader& loader,
                                         const std::string& name) {
    for (const auto& tensor : loader.tensors()) {
        if (tensor.name == name) return tensor;
    }
    throw std::runtime_error("missing tensor: " + name);
}

std::vector<uint8_t> read_bytes(const std::string& path, uint64_t offset,
                                size_t size) {
    std::ifstream input(path, std::ios::binary);
    require(input.good(), "cannot open HNF: " + path);
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    require(input.good(), "cannot seek inside HNF");
    std::vector<uint8_t> result(size);
    input.read(reinterpret_cast<char*>(result.data()),
               static_cast<std::streamsize>(size));
    require(input.gcount() == static_cast<std::streamsize>(size),
            "short HNF tensor read");
    return result;
}

namespace {

float fp16(float value) {
    return __half2float(__float2half(value));
}

float read_fp16(const std::vector<uint8_t>& bytes, size_t index) {
    require((index + 1) * sizeof(half) <= bytes.size(), "FP16 read outside tensor");
    half value{};
    std::memcpy(&value, bytes.data() + index * sizeof(half), sizeof(value));
    return __half2float(value);
}

float decode_hq51(const uint8_t* block, uint32_t index) {
    half d_scale_h{}, d_min_h{}, min_base_h{};
    std::memcpy(&d_scale_h, block, 2);
    std::memcpy(&d_min_h, block + 2, 2);
    std::memcpy(&min_base_h, block + 4, 2);
    const uint32_t group = index / 8;
    const uint32_t in_group = index % 8;
    const uint8_t scale_packed = block[8 + group / 2];
    const uint8_t minimum_packed = block[24 + group / 2];
    const uint8_t q_scale = group % 2 == 0 ? scale_packed >> 4 : scale_packed & 15;
    const uint8_t q_min = group % 2 == 0 ? minimum_packed >> 4 : minimum_packed & 15;
    const float scale = __half2float(d_scale_h) * float(q_scale) / 15.0f;
    const float minimum = __half2float(min_base_h) +
                          __half2float(d_min_h) * float(q_min) / 15.0f;
    const uint8_t* payload = block + 40 + group * 5;
    const uint64_t packed = uint64_t(payload[0]) |
                            (uint64_t(payload[1]) << 8) |
                            (uint64_t(payload[2]) << 16) |
                            (uint64_t(payload[3]) << 24) |
                            (uint64_t(payload[4]) << 32);
    const uint32_t q = uint32_t((packed >> (in_group * 5)) & 31);
    return minimum + float(q) * scale / 31.0f;
}

float decode_hq41(const uint8_t* block, uint32_t index) {
    half d_scale_h{}, d_min_h{}, min_base_h{};
    std::memcpy(&d_scale_h, block, 2);
    std::memcpy(&d_min_h, block + 2, 2);
    std::memcpy(&min_base_h, block + 4, 2);
    const uint32_t group = index / 8;
    const uint32_t in_group = index % 8;
    const uint8_t scale_packed = block[8 + group / 2];
    const uint8_t minimum_packed = block[24 + group / 2];
    const uint8_t q_scale = group % 2 == 0 ? scale_packed >> 4 : scale_packed & 15;
    const uint8_t q_min = group % 2 == 0 ? minimum_packed >> 4 : minimum_packed & 15;
    const float coefficient = __half2float(d_scale_h) * float(q_scale) /
                              (15.0f * 15.0f);
    const float minimum = __half2float(min_base_h) +
                          __half2float(d_min_h) * float(q_min) / 15.0f;
    const uint8_t packed = block[40 + group * 4 + in_group / 2];
    const uint8_t q = in_group % 2 == 0 ? packed >> 4 : packed & 15;
    return minimum + float(q) * coefficient;
}

// Un tensor tal como está en el HNF: sus bytes y su formato.
struct RealTensor {
    std::vector<uint8_t> bytes;
    std::string dtype;
};

// Los formatos del HQS v4 (hq44, hq8) se pasan a FP16 con el kernel de
// descuantizar del motor, el de la ruta de cuBLAS; la capa en decode usa los
// GEMV fusionados, así que la comparación sigue siendo entre kernels distintos.
std::vector<float> gpu_dequantized(const RealTensor& tensor, uint32_t K, uint32_t N) {
    uint8_t* packed = nullptr;
    half* rows = nullptr;
    cuda_require(cudaMalloc(&packed, tensor.bytes.size()), "allocate packed weights");
    cuda_require(cudaMalloc(&rows, size_t(K) * N * sizeof(half)), "allocate dequantized weights");
    cuda_require(cudaMemcpy(packed, tensor.bytes.data(), tensor.bytes.size(),
                            cudaMemcpyHostToDevice), "upload packed weights");
    if (tensor.dtype == "hq44") helios::kernels::launch_dequant_hq44(packed, rows, int(K), int(N));
    else helios::kernels::launch_dequant_hq8(packed, rows, int(K), int(N));
    cuda_require(cudaDeviceSynchronize(), "dequantize " + tensor.dtype);
    std::vector<half> encoded(size_t(K) * N);
    cuda_require(cudaMemcpy(encoded.data(), rows, encoded.size() * sizeof(half),
                            cudaMemcpyDeviceToHost), "download dequantized weights");
    cudaFree(packed);
    cudaFree(rows);
    std::vector<float> weights(encoded.size());
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = __half2float(encoded[i]);
    return weights;
}

// Los pesos de `tensor` como N filas de K valores, sea cual sea su formato.
std::vector<float> weight_rows(const RealTensor& tensor, uint32_t K, uint32_t N) {
    if (tensor.dtype == "fp16") {
        require(tensor.bytes.size() == size_t(K) * N * sizeof(half), "FP16 weight size mismatch");
        std::vector<float> weights(size_t(K) * N);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = read_fp16(tensor.bytes, i);
        return weights;
    }
    if (tensor.dtype == "hq44" || tensor.dtype == "hq8") return gpu_dequantized(tensor, K, N);
    require(tensor.dtype == "hq41" || tensor.dtype == "hq51",
            "CPU reference has no decoder for " + tensor.dtype);
    const size_t block_bytes = tensor.dtype == "hq51" ? 200 : 168;
    const size_t blocks_per_row = (K + 255) / 256;
    require(tensor.bytes.size() == size_t(N) * blocks_per_row * block_bytes,
            "CPU quantized matmul storage mismatch");
    std::vector<float> weights(size_t(K) * N);
    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t* row = tensor.bytes.data() + size_t(n) * blocks_per_row * block_bytes;
        for (uint32_t k = 0; k < K; ++k) {
            const uint8_t* block = row + size_t(k / 256) * block_bytes;
            weights[size_t(n) * K + k] = tensor.dtype == "hq51"
                ? decode_hq51(block, k % 256)
                : decode_hq41(block, k % 256);
        }
    }
    return weights;
}

std::vector<float> cpu_quantized_matmul(
    const std::vector<float>& input,
    const RealTensor& tensor,
    uint32_t output_width) {
    const uint32_t input_width = static_cast<uint32_t>(input.size());
    const std::vector<float> weights = weight_rows(tensor, input_width, output_width);
    std::vector<float> output(output_width);
    for (uint32_t n = 0; n < output_width; ++n) {
        float sum = 0.0f;
        const float* row = weights.data() + size_t(n) * input_width;
        for (uint32_t k = 0; k < input_width; ++k) sum = std::fma(input[k], row[k], sum);
        output[n] = fp16(sum);
    }
    return output;
}

std::vector<float> cpu_rmsnorm(const std::vector<float>& input,
                               const std::vector<uint8_t>* weight,
                               float eps) {
    float sum = 0.0f;
    for (float value : input) sum += value * value;
    const float inverse = 1.0f / std::sqrt(sum / float(input.size()) + eps);
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const float scale = weight ? read_fp16(*weight, i) : 1.0f;
        output[i] = fp16(input[i] * inverse * scale);
    }
    return output;
}

RealTensor real_tensor(const helios::HnfLoader& loader,
                       const std::string& path,
                       const std::string& name) {
    const auto& entry = tensor_named(loader, name);
    return {read_bytes(path, entry.offset, entry.size), entry.dtype};
}

}  // namespace

std::vector<float> cpu_real_mlp_ple_tail(
    const helios::HnfLoader& loader,
    const std::string& path,
    uint32_t layer_index,
    std::vector<float> hidden,
    const std::vector<float>& ple_segment) {
    const float eps = loader.config().rms_norm_eps();
    const uint32_t hidden_size = loader.config().hidden_size();
    const uint32_t intermediate =
        loader.gemma4_config().layers.at(layer_index).intermediate_size;
    const std::string prefix = "text.layer" + std::to_string(layer_index) + '.';
    auto bytes = [&](const std::string& suffix) {
        return real_tensor(loader, path, prefix + suffix).bytes;
    };
    auto weight = [&](const std::string& suffix) {
        return real_tensor(loader, path, prefix + suffix);
    };

    const auto ln_mlp_in = bytes("ln_mlp_in.weight");
    const auto normed_mlp = cpu_rmsnorm(hidden, &ln_mlp_in, eps);
    const auto gate_weight = weight("mlp.gate.weight");
    const auto up_weight = weight("mlp.up.weight");
    std::vector<float> gate = cpu_quantized_matmul(
        normed_mlp, gate_weight, intermediate);
    const std::vector<float> up = cpu_quantized_matmul(
        normed_mlp, up_weight, intermediate);
    for (size_t i = 0; i < gate.size(); ++i) {
        const float x = gate[i];
        gate[i] = fp16(fp16(0.5f * x * (1.0f + std::tanh(
            0.7978845608f * (x + 0.044715f * x * x * x)))) * up[i]);
    }
    const auto down_weight = weight("mlp.down.weight");
    std::vector<float> mlp = cpu_quantized_matmul(
        gate, down_weight, hidden_size);
    const auto ln_mlp_post = bytes("ln_mlp_post.weight");
    mlp = cpu_rmsnorm(mlp, &ln_mlp_post, eps);
    for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = fp16(hidden[i] + mlp[i]);

    const auto ple_gate_weight = weight("ple.input_gate.weight");
    std::vector<float> ple_gate = cpu_quantized_matmul(
        hidden, ple_gate_weight, 256);
    for (size_t i = 0; i < ple_gate.size(); ++i) {
        const float x = ple_gate[i];
        ple_gate[i] = fp16(fp16(0.5f * x * (1.0f + std::tanh(
            0.7978845608f * (x + 0.044715f * x * x * x)))) * ple_segment[i]);
    }
    const auto ple_projection_weight = weight("ple.projection.weight");
    std::vector<float> ple_projection = cpu_quantized_matmul(
        ple_gate, ple_projection_weight, hidden_size);
    const auto ln_ple_post = bytes("ln_ple_post.weight");
    ple_projection = cpu_rmsnorm(ple_projection, &ln_ple_post, eps);
    const auto scalar = bytes("layer_scalar");
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = fp16(fp16(hidden[i] + ple_projection[i]) * read_fp16(scalar, 0));
    }
    return hidden;
}

std::vector<float> cpu_real_layer_reference(
    const helios::HnfLoader& loader,
    const std::string& path,
    uint32_t layer_index,
    std::vector<float> hidden,
    const std::vector<float>& ple_segment) {
    const float eps = loader.config().rms_norm_eps();
    const auto& layer_config = loader.gemma4_config().layers.at(layer_index);
    const uint32_t hidden_size = loader.config().hidden_size();
    const uint32_t heads = loader.config().num_attention_heads();
    const uint32_t head_dim = layer_config.head_dim;
    const std::string prefix = "text.layer" + std::to_string(layer_index) + '.';
    auto bytes = [&](const std::string& suffix) {
        return real_tensor(loader, path, prefix + suffix).bytes;
    };
    auto weight = [&](const std::string& suffix) {
        return real_tensor(loader, path, prefix + suffix);
    };

    const auto ln_attn_in = bytes("ln_attn_in.weight");
    const auto normed_attention = cpu_rmsnorm(hidden, &ln_attn_in, eps);
    // Con un solo token la atención devuelve V tal cual: cada cabeza de Q recibe
    // la V de su grupo KV. V lleva su norma sin peso, cabeza a cabeza, y en las
    // capas k_eq_v sale de k_proj (como en el grafo).
    const uint32_t kv_heads = layer_config.kv_heads_or(loader.config().num_key_value_heads());
    const auto v_weight = weight(layer_config.k_eq_v() ? "attn.k_proj.weight"
                                                        : "attn.v_proj.weight");
    const std::vector<float> value = cpu_quantized_matmul(
        normed_attention, v_weight, kv_heads * head_dim);

    std::vector<float> attention_output(heads * head_dim);
    for (uint32_t head = 0; head < heads; ++head) {
        const uint32_t kv_head = head / (heads / kv_heads);
        const std::vector<float> head_value(value.begin() + size_t(kv_head) * head_dim,
                                            value.begin() + size_t(kv_head + 1) * head_dim);
        const std::vector<float> normed = cpu_rmsnorm(head_value, nullptr, eps);
        std::copy(normed.begin(), normed.end(),
                  attention_output.begin() + size_t(head) * head_dim);
    }
    const auto o_weight = weight("attn.o_proj.weight");
    std::vector<float> attention_projection = cpu_quantized_matmul(
        attention_output, o_weight, hidden_size);
    const auto ln_attn_post = bytes("ln_attn_post.weight");
    attention_projection = cpu_rmsnorm(attention_projection, &ln_attn_post, eps);
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = fp16(hidden[i] + attention_projection[i]);
    }

    return cpu_real_mlp_ple_tail(
        loader, path, layer_index, std::move(hidden), ple_segment);
}

namespace {

}  // namespace

// El formato que nombra el HNF, del registro del motor: la prueba no se queda
// atada a los formatos del E4B con el que se escribió.
helios::DTypeID dtype_id(const std::string& dtype) {
    return helios::DTypeRegistry::instance().get_id(dtype);
}

void upload_bytes(helios::Engine& engine, const std::string& name,
                  const std::vector<uint32_t>& shape, helios::DTypeID dtype,
                  const std::vector<uint8_t>& bytes) {
    void* destination = engine.tensors().allocate_and_register(name, shape, dtype);
    require(engine.tensors().at(name).size_bytes == bytes.size(),
            "real tensor storage mismatch: " + name);
    cuda_require(cudaMemcpy(destination, bytes.data(), bytes.size(),
                            cudaMemcpyHostToDevice), "upload " + name);
}

void upload_tensor(helios::Engine& engine, const helios::HnfLoader& loader,
                   const std::string& path, const std::string& name) {
    const auto& entry = tensor_named(loader, name);
    upload_bytes(engine, entry.name, entry.shape, dtype_id(entry.dtype),
                 read_bytes(path, entry.offset, entry.size));
}

void execute_checked_fp16(helios::Engine& engine,
                          const helios::CommandBuffer& commands,
                          const std::string& label) {
    for (size_t index = 0; index < commands.size(); ++index) {
        const auto& command = commands[index];
        engine.execute_command(command);
        engine.sync();
        const helios::TensorInfo* output = engine.tensors().get(command.output);
        if (!output || output->dtype != helios::dtype::FP16()) continue;
        std::vector<half> values(output->numel());
        cuda_require(cudaMemcpy(values.data(), output->ptr,
                                values.size() * sizeof(half), cudaMemcpyDeviceToHost),
                     "inspect " + label + " command output");
        for (half encoded : values) {
            require(std::isfinite(__half2float(encoded)),
                    label + " first produced a non-finite value at command " +
                    std::to_string(index) + " (" + helios::op_name(command.op) +
                    " -> " + command.output + ")");
        }
    }
}

}  // namespace gemma4_graph_test
