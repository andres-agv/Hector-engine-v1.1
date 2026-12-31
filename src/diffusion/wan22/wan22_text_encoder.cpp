#include "wan22_text_encoder.hpp"

#include "optype.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace helios {
namespace {

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("codificador UMT5: ") + where + ": " + cudaGetErrorString(error));
}

OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }

}  // namespace

uint32_t Wan22TextEncoder::bucket(int distance, uint32_t buckets, uint32_t max_distance) {
    const uint32_t side = buckets / 2, exact = side / 2;
    const uint32_t base = distance > 0 ? side : 0, far = uint32_t(std::abs(distance));
    if (far < exact) return base + far;
    const double log_part = std::log(double(far) / exact) / std::log(double(max_distance) / exact) * (side - exact);
    return base + std::min(exact + uint32_t(log_part), side - 1);
}

void Wan22TextEncoder::prepare(Engine& engine, const ModelConfig& config, uint32_t tokens) {
    if (config.get<std::string>("video_family", "") != "wan22") throw std::runtime_error("el HNF no es de Wan 2.2");
    layers_ = config.num_hidden_layers();
    hidden_ = config.hidden_size();
    heads_ = config.num_attention_heads();
    head_dim_ = config.head_dim();
    mlp_ = config.intermediate_size();
    eps_ = config.rms_norm_eps();
    tokens_ = tokens;
    const uint32_t buckets = uint32_t(config.get<int64_t>("umt5_relative_buckets", 0));
    const uint32_t max_distance = uint32_t(config.get<int64_t>("umt5_relative_max_distance", 0));
    if (!layers_ || !hidden_ || heads_ * head_dim_ != hidden_ || !mlp_ || buckets < 4 || buckets > 256 || !max_distance)
        throw std::runtime_error("la configuración del UMT5 está incompleta");
    if (!tokens_ || tokens_ > uint32_t(config.get<int64_t>("video_prompt_max_tokens", 0))) throw std::runtime_error("el prompt está vacío o es demasiado largo");
    auto& tensors = engine.tensors();
    const auto make = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) { tensors.allocate_and_register(name, shape, type); };
    make("_wt.ids", {1, tokens_}, dtype::INT32());
    make("_wt.h", {tokens_, hidden_}, dtype::FP32());
    make("_wt.o", {tokens_, hidden_}, dtype::FP32());
    for (const char* name : {"_wt.n", "_wt.q", "_wt.k", "_wt.v"}) make(name, {tokens_, hidden_}, dtype::FP16());
    make("_wt.gate", {tokens_, mlp_}, dtype::FP32());
    make("_wt.up", {tokens_, mlp_}, dtype::FP32());
    make("_wt.act", {tokens_, mlp_}, dtype::FP16());
    make("_wt.scale", {tokens_, 1}, dtype::FP32());
    make("_wt.buckets", {tokens_, tokens_}, dtype::INT8());
    make(kOutput, {tokens_, hidden_}, dtype::FP16());
    std::vector<uint8_t> table(size_t(tokens_) * tokens_);
    for (uint32_t q = 0; q < tokens_; ++q)
        for (uint32_t k = 0; k < tokens_; ++k) table[size_t(q) * tokens_ + k] = uint8_t(bucket(int(k) - int(q), buckets, max_distance));
    need(cudaMemcpy(tensors.get("_wt.buckets")->ptr, table.data(), table.size(), cudaMemcpyHostToDevice), "cubos de distancia");
}

void Wan22TextEncoder::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names())
        if (name.rfind("_wt.", 0) == 0) engine.tensors().remove(name);
    tokens_ = 0;
}

std::vector<std::string> Wan22TextEncoder::layer_prefixes(const ModelConfig& config) {
    std::vector<std::string> out;
    for (uint32_t l = 0; l < config.num_hidden_layers(); ++l) out.push_back("text.layer" + std::to_string(l) + ".");
    return out;
}

CommandBuffer Wan22TextEncoder::layer(uint32_t index) const {
    const auto W = [&](const char* name) { return "text.layer" + std::to_string(index) + "." + name + ".weight"; };
    CommandBuffer cb;
    cb.add_op(op_id("wan_rmsnorm_f32"), "_wt.n").in({"_wt.h", W("ln_attn_in")}).set("eps", eps_);
    cb.add_matmul("_wt.q", "_wt.n", W("attn.q_proj"));
    cb.add_matmul("_wt.k", "_wt.n", W("attn.k_proj"));
    cb.add_matmul("_wt.v", "_wt.n", W("attn.v_proj"));
    cb.add_op(op_id("wan_text_attention"), "_wt.n").in({"_wt.q", "_wt.k", "_wt.v", "_wt.buckets", W("attn.rel_bias")})
        .set("heads", heads_).set("head_dim", head_dim_);
    // Las salidas de o y de mlp.down, en FP32: son las que llevan el residuo fuera de FP16.
    cb.add_op(op_id("flux2_matmul_f32"), "_wt.o").in({"_wt.n", W("attn.o_proj")});
    cb.add_op(op_id("wan_add"), "_wt.h").in({"_wt.o"}).set("width", hidden_);
    cb.add_op(op_id("wan_rmsnorm_f32"), "_wt.n").in({"_wt.h", W("ln_attn_out")}).set("eps", eps_);
    cb.add_op(op_id("flux2_matmul_f32"), "_wt.gate").in({"_wt.n", W("mlp.gate")});
    cb.add_op(op_id("flux2_matmul_f32"), "_wt.up").in({"_wt.n", W("mlp.up")});
    cb.add_op(op_id("wan_geglu_scale"), "_wt.act").in({"_wt.gate", "_wt.up"}).set("width", mlp_).set("scale", std::string("_wt.scale"));
    cb.add_op(op_id("flux2_matmul_f32"), "_wt.o").in({"_wt.act", W("mlp.down")});
    cb.add_op(op_id("wan_add"), "_wt.h").in({"_wt.o"}).set("width", hidden_).set("scale", std::string("_wt.scale"));
    return cb;
}

void Wan22TextEncoder::encode(Engine& engine, const std::vector<int32_t>& ids, const std::function<void(uint32_t)>& after_layer) {
    if (!tokens_ || ids.size() != tokens_) throw std::runtime_error("el codificador UMT5 se preparó para otro número de tokens");
    need(cudaMemcpy(engine.tensors().get("_wt.ids")->ptr, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    CommandBuffer in;
    in.add_embedding("_wt.n", "_wt.ids", "text.token_embedding.weight");
    in.add_op(op_id("flux2_to_f32"), "_wt.h").in({"_wt.n"});
    engine.execute(in);
    for (uint32_t l = 0; l < layers_; ++l) {
        const CommandBuffer commands = layer(l);
        if (streamer_) streamer_->run(l, commands);
        else engine.execute(commands);
        if (after_layer) after_layer(l);
    }
    CommandBuffer out;
    out.add_op(op_id("wan_rmsnorm_f32"), kOutput).in({"_wt.h", "text.final_norm.weight"}).set("eps", eps_);
    engine.execute(out);
    engine.sync();
}

}  // namespace helios
