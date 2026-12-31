#include "wan22_dit.hpp"

#include "optype.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr uint32_t kMlpRows = 4096;   // filas de la MLP de una vez

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("DiT de Wan 2.2: ") + where + ": " + cudaGetErrorString(error));
}

OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }

std::vector<std::string> listed(const std::string& text) {
    std::vector<std::string> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(item);
    return values;
}

uint32_t number(const ModelConfig& config, const char* key) { return uint32_t(config.get<int64_t>(key, 0)); }

void view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) {
    const TensorInfo* whole = engine.tensors().get(base);
    const size_t row_bytes = whole->size_bytes / whole->shape[0];
    TensorInfo piece;
    piece.ptr = static_cast<char*>(whole->ptr) + row0 * row_bytes;
    piece.shape = {rows, whole->shape[1]};
    piece.dtype = whole->dtype;
    piece.size_bytes = rows * row_bytes;
    piece.owns_memory = false;
    engine.tensors().register_tensor(name, piece);
}

}  // namespace

std::vector<std::string> Wan22Dit::expert_prefixes(const ModelConfig& config) {
    std::vector<std::string> out = listed(config.get<std::string>("video_experts", ""));
    if (out.empty()) throw std::runtime_error("el HNF no trae video_experts");
    for (std::string& name : out) name += ".";
    return out;
}

std::vector<std::string> Wan22Dit::block_prefixes(const ModelConfig& config, uint32_t expert) {
    std::vector<std::string> out;
    const std::string prefix = expert_prefixes(config).at(expert);
    for (uint32_t l = 0; l < number(config, "dit_layers"); ++l) out.push_back(prefix + "block" + std::to_string(l) + ".");
    return out;
}

std::vector<float> Wan22Dit::sigmas(const ModelConfig& config) {
    std::vector<float> out;
    for (const std::string& s : listed(config.get<std::string>("video_sigmas", ""))) out.push_back(std::stof(s));
    if (out.empty()) throw std::runtime_error("el HNF no trae video_sigmas");
    if (out.back() != 0.0f) out.push_back(0.0f);
    return out;
}

uint32_t Wan22Dit::latent_channels(const ModelConfig& config) {
    const uint32_t out = number(config, "dit_out_channels");   // los HNF de T2V de antes no lo traen
    return out ? out : number(config, "dit_in_channels");
}

uint32_t Wan22Dit::condition_channels(const ModelConfig& config) {
    const uint32_t in = number(config, "dit_in_channels"), out = latent_channels(config);
    if (in < out) throw std::runtime_error("la configuración del DiT de Wan 2.2 está incompleta");
    return in - out;
}

uint64_t Wan22Dit::working_bytes(const ModelConfig& config, uint32_t frames, uint32_t height, uint32_t width) {
    const uint64_t hd = number(config, "dit_head_dim"), D = number(config, "dit_heads") * hd, F = number(config, "dit_mlp_hidden");
    const uint64_t P = number(config, "dit_patch"), C = latent_channels(config) * P * P;
    const uint64_t extra = condition_channels(config);
    const uint64_t N = uint64_t(frames) * (height / P) * (width / P), T = number(config, "video_prompt_max_tokens");
    // h FP32; n, q, k, v; la capa oculta de un trozo de la MLP; k y v del texto, su contexto y el
    // texto rellenado; RoPE; latentes y velocidad; en I2V, la entrada con todos los canales.
    return N * D * 4 + 4 * N * D * 2 + std::min<uint64_t>(N, kMlpRows) * F * 2 + 3 * T * D * 2 + T * number(config, "dit_context_dim") * 2 +
           2 * N * hd * 4 + N * C * (4 + 2 + 2) + (extra ? N * (C + extra * P * P) * 2 : 0);
}

void Wan22Dit::prepare(Engine& engine, const ModelConfig& config, uint32_t frames, uint32_t height, uint32_t width) {
    if (config.get<std::string>("video_family", "") != "wan22") throw std::runtime_error("el HNF no es de Wan 2.2");
    experts_ = expert_prefixes(config);
    steps_per_expert_ = number(config, "video_steps_per_expert");
    layers_ = number(config, "dit_layers");
    heads_ = number(config, "dit_heads");
    head_dim_ = number(config, "dit_head_dim");
    mlp_ = number(config, "dit_mlp_hidden");
    channels_ = latent_channels(config);
    condition_ = condition_channels(config);
    patch_ = number(config, "dit_patch");
    context_ = number(config, "dit_context_dim");
    text_ = number(config, "video_prompt_max_tokens");
    eps_ = float(config.get<double>("dit_norm_eps", 1e-6));
    theta_ = config.get<double>("dit_rope_theta", 10000.0);
    width_ = heads_ * head_dim_;
    axes_.clear();
    uint32_t rope_width = 0;
    for (const std::string& a : listed(config.get<std::string>("dit_rope_axes", ""))) {
        axes_.push_back(uint32_t(std::stoul(a)));
        rope_width += axes_.back();
    }
    if (!steps_per_expert_ || !layers_ || !width_ || !mlp_ || !channels_ || !patch_ || !context_ || !text_ || axes_.size() != 3 ||
        rope_width != head_dim_ || sigmas(config).size() != steps() + 1)
        throw std::runtime_error("la configuración del DiT de Wan 2.2 está incompleta");
    if (!frames || !height || !width || height % patch_ || width % patch_) throw std::runtime_error("tamaño de vídeo no válido para Wan 2.2");
    frames_ = frames;
    grid_h_ = height / patch_;
    grid_w_ = width / patch_;
    tokens_ = frames_ * grid_h_ * grid_w_;

    auto& tensors = engine.tensors();
    const auto make = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) { tensors.allocate_and_register(name, shape, type); };
    const uint32_t N = tokens_, D = width_, C = channels_ * patch_ * patch_;
    make(kResidual, {N, D}, dtype::FP32());
    for (const char* name : {"_wan.n", "_wan.q", "_wan.k", "_wan.v"}) make(name, {N, D}, dtype::FP16());
    make("_wan.up", {std::min(N, kMlpRows), mlp_}, dtype::FP16());
    for (uint32_t at = 0; at < N; at += kMlpRows) {
        const std::string part = "." + std::to_string(at / kMlpRows);
        const uint32_t rows = std::min(kMlpRows, N - at);
        view(engine, "_wan.n" + part, "_wan.n", at, rows);
        view(engine, "_wan.q" + part, "_wan.q", at, rows);
        view(engine, "_wan.up" + part, "_wan.up", 0, rows);
    }
    if (loras_ && !loras_->empty()) make("_wan.lora", {std::max(N, text_), loras_->max_rank()}, dtype::FP16());
    make("_wan.prompt", {text_, context_}, dtype::FP16());
    for (const char* name : {"_wan.ctx", "_wan.ck", "_wan.cv"}) make(name, {text_, D}, dtype::FP16());
    make("_wan.lat32", {N, C}, dtype::FP32());
    make("_wan.lat16", {N, C}, dtype::FP16());
    if (condition_) make("_wan.in", {N, C + condition_ * patch_ * patch_}, dtype::FP16());
    make("_wan.velocity", {N, C}, dtype::FP16());
    rope_table(engine);
}

// Cos y sin [puesto, head_dim]: por eje de `dim` canales, frecuencias θ^(−2j/dim), y cada ángulo
// repetido en el par (2j, 2j+1). Las posiciones empiezan en 0 en los tres ejes.
void Wan22Dit::rope_table(Engine& engine) const {
    std::vector<float> co(size_t(tokens_) * head_dim_), si(co.size());
    size_t row = 0;
    for (uint32_t f = 0; f < frames_; ++f)
        for (uint32_t y = 0; y < grid_h_; ++y)
            for (uint32_t x = 0; x < grid_w_; ++x, ++row) {
                const uint32_t position[3] = {f, y, x};
                size_t at = row * head_dim_;
                for (uint32_t a = 0; a < 3; ++a)
                    for (uint32_t j = 0; j < axes_[a]; j += 2, at += 2) {
                        const double angle = position[a] / std::pow(theta_, double(j) / axes_[a]);
                        co[at] = co[at + 1] = float(std::cos(angle));
                        si[at] = si[at + 1] = float(std::sin(angle));
                    }
            }
    auto& tensors = engine.tensors();
    tensors.allocate_and_register("_wan.rope_cos", {tokens_, head_dim_}, dtype::FP32());
    tensors.allocate_and_register("_wan.rope_sin", {tokens_, head_dim_}, dtype::FP32());
    need(cudaMemcpy(tensors.get("_wan.rope_cos")->ptr, co.data(), co.size() * 4, cudaMemcpyHostToDevice), "rope");
    need(cudaMemcpy(tensors.get("_wan.rope_sin")->ptr, si.data(), si.size() * 4, cudaMemcpyHostToDevice), "rope");
}

void Wan22Dit::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names())
        if (name.rfind("_wan.", 0) == 0 && name != "_wan.prompt_embeds") engine.tensors().remove(name);
    tokens_ = 0;
}

void Wan22Dit::set_prompt(Engine& engine, const std::string& prompt_embeds, uint32_t expert) {
    const TensorInfo* prompt = engine.tensors().get(prompt_embeds);
    TensorInfo* padded = engine.tensors().get("_wan.prompt");
    if (!prompt || !padded || prompt->dtype != dtype::FP16() || prompt->shape.size() != 2 || prompt->shape[0] > text_ || prompt->shape[1] != context_)
        throw std::runtime_error("el texto no tiene la forma que espera el DiT de Wan 2.2");
    need(cudaMemset(padded->ptr, 0, padded->size_bytes), "texto");
    need(cudaMemcpy(padded->ptr, prompt->ptr, prompt->size_bytes, cudaMemcpyDeviceToDevice), "texto");
    const std::string& p = experts_.at(expert);
    CommandBuffer cb;
    // ck hace de búfer intermedio: aún no lo usa ningún bloque.
    cb.add_matmul("_wan.ck", "_wan.prompt", p + "text_in1.weight");
    cb.add_op(op_id("wan_gelu_bias"), "_wan.ck").in({p + "text_in1.bias"});
    cb.add_matmul("_wan.ctx", "_wan.ck", p + "text_in2.weight");
    cb.add_bias("_wan.ctx", "_wan.ctx", p + "text_in2.bias");
    engine.execute(cb);
}

// Entrada de patch_in: columna canal·P² + py·P + px. Salida de proj_out: (py·P + px)·canales + canal.
template <typename F> void Wan22Dit::each_value(size_t channels, size_t first, size_t row_channels, bool velocity, F&& f) const {
    const size_t H = size_t(grid_h_) * patch_, W = size_t(grid_w_) * patch_, sub = size_t(patch_) * patch_, cols = row_channels * sub;
    for (size_t c = 0, i = 0; c < channels; ++c)
        for (size_t t = 0; t < frames_; ++t)
            for (size_t y = 0; y < H; ++y)
                for (size_t x = 0; x < W; ++x, ++i) {
                    const size_t row = (t * grid_h_ + y / patch_) * grid_w_ + x / patch_, p = (y % patch_) * patch_ + x % patch_;
                    f(i, row * cols + (velocity ? p * row_channels + c : (first + c) * sub + p));
                }
}

void Wan22Dit::set_latents(Engine& engine, const std::vector<float>& latents) {
    const TensorInfo* t = engine.tensors().get("_wan.lat32");
    if (!t || latents.size() != t->numel()) throw std::runtime_error("latentes de otro tamaño");
    std::vector<float> packed(latents.size());
    std::vector<half> low(latents.size());
    each_value(channels_, 0, channels_, false, [&](size_t i, size_t at) { packed[at] = latents[i]; low[at] = __float2half(latents[i]); });
    need(cudaMemcpy(t->ptr, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice), "latentes");
    need(cudaMemcpy(engine.tensors().get("_wan.lat16")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "latentes");
}

void Wan22Dit::set_condition(Engine& engine, const std::vector<float>& condition) {
    const TensorInfo* t = engine.tensors().get("_wan.in");
    if (!t || condition.size() != size_t(tokens_) * condition_ * patch_ * patch_) throw std::runtime_error("la foto no tiene la forma que espera el DiT");
    std::vector<half> packed(t->numel(), __float2half(0.0f));   // las primeras columnas las pone cada paso
    each_value(condition_, channels_, channels_ + condition_, false, [&](size_t i, size_t at) { packed[at] = __float2half(condition[i]); });
    need(cudaMemcpy(t->ptr, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice), "foto");
}

std::vector<float> Wan22Dit::latents(Engine& engine) const {
    const TensorInfo* t = engine.tensors().get("_wan.lat32");
    std::vector<float> packed(t->numel()), out(packed.size());
    engine.sync();
    need(cudaMemcpy(packed.data(), t->ptr, packed.size() * 4, cudaMemcpyDeviceToHost), "latentes");
    each_value(channels_, 0, channels_, false, [&](size_t i, size_t at) { out[i] = packed[at]; });
    return out;
}

std::vector<float> Wan22Dit::velocity(Engine& engine) const {
    const TensorInfo* t = engine.tensors().get("_wan.velocity");
    std::vector<half> packed(t->numel());
    std::vector<float> out(packed.size());
    engine.sync();
    need(cudaMemcpy(packed.data(), t->ptr, packed.size() * 2, cudaMemcpyDeviceToHost), "velocidad");
    each_value(channels_, 0, channels_, true, [&](size_t i, size_t at) { out[i] = __half2float(packed[at]); });
    return out;
}

CommandBuffer Wan22Dit::block(uint32_t expert, uint32_t index, uint32_t row) const {
    const std::string p = experts_[expert] + "block" + std::to_string(index) + ".", mod = p + "mod";
    const uint32_t D = width_, N = tokens_, at = 6 * row;   // la fila de la tabla, en unidades del ancho
    const float scale = 1.0f / std::sqrt(float(head_dim_));
    CommandBuffer cb;
    // out = in por el peso, más lo que sumen las LoRA.
    const auto multiply = [&](const std::string& out, const std::string& in, const std::string& name) {
        cb.add_matmul(out, in, p + name + ".weight");
        if (!loras_) return;
        for (const Wan22LoraSet::Use& lora : loras_->uses(expert, index, name))
            cb.add_op(op_id("wan_lora"), out).in({in, lora.down, lora.up}).set("mid", std::string("_wan.lora")).set("factor", lora.factor);
    };
    const auto project = [&](const std::string& out, const std::string& in, const std::string& name) {
        multiply(out, in, name);
        cb.add_bias(out, out, p + name + ".bias");
    };
    // q o k: el sesgo va con la norma.
    const auto normed = [&](const std::string& out, const std::string& in, const std::string& name, bool rope) {
        multiply(out, in, name);
        const std::string bias = p + name + ".bias", norm = p + name + "_norm.weight";
        Command& c = cb.add_op(op_id("wan_qk_norm"), out);
        if (rope) c.in({bias, norm, "_wan.rope_cos", "_wan.rope_sin"});
        else c.in({bias, norm});
        c.set("head_dim", head_dim_).set("eps", eps_);
    };
    // Los puestos del vídeo entre sí.
    cb.add_op(op_id("flux2_ln_mod"), "_wan.n").in({kResidual, mod}).set("width", D).set("shift_at", at).set("scale_at", at + 1).set("eps", eps_);
    normed("_wan.q", "_wan.n", "self.q", true);
    normed("_wan.k", "_wan.n", "self.k", true);
    project("_wan.v", "_wan.n", "self.v");
    // Las sumas de la atención en FP16: un tercio más rápida y el mismo error que en FP32 (CLAUDE.md).
    const uint32_t fp16_sums = std::getenv("HELIOS_WAN_ATENCION_FP32") == nullptr;
    cb.add_op(op_id("wan_cross_attention"), "_wan.n").in({"_wan.q", "_wan.k", "_wan.v"})
        .set("heads", heads_).set("head_dim", head_dim_).set("scale", scale).set("fp16_sums", fp16_sums);
    project("_wan.q", "_wan.n", "self.o");
    cb.add_op(op_id("flux2_gated_add"), kResidual).in({mod, "_wan.q"}).set("width", D).set("gate_at", at + 2);
    // Sobre el texto.
    cb.add_op(op_id("wan_ln_affine"), "_wan.n").in({kResidual, p + "cross_norm.weight", p + "cross_norm.bias"}).set("eps", eps_);
    normed("_wan.q", "_wan.n", "cross.q", false);
    normed("_wan.ck", "_wan.ctx", "cross.k", false);
    project("_wan.cv", "_wan.ctx", "cross.v");
    cb.add_op(op_id("wan_cross_attention"), "_wan.n").in({"_wan.q", "_wan.ck", "_wan.cv"})
        .set("heads", heads_).set("head_dim", head_dim_).set("scale", scale).set("fp16_sums", fp16_sums);
    multiply("_wan.q", "_wan.n", "cross.o");
    cb.add_op(op_id("wan_add"), kResidual).in({"_wan.q", p + "cross.o.bias"}).set("width", D);
    // MLP.
    cb.add_op(op_id("flux2_ln_mod"), "_wan.n").in({kResidual, mod}).set("width", D).set("shift_at", at + 3).set("scale_at", at + 4).set("eps", eps_);
    for (uint32_t row0 = 0; row0 < N; row0 += kMlpRows) {
        const std::string part = "." + std::to_string(row0 / kMlpRows);
        multiply("_wan.up" + part, "_wan.n" + part, "mlp_up");
        cb.add_op(op_id("wan_gelu_bias"), "_wan.up" + part).in({p + "mlp_up.bias"});
        project("_wan.q" + part, "_wan.up" + part, "mlp_down");
    }
    cb.add_op(op_id("flux2_gated_add"), kResidual).in({mod, "_wan.q"}).set("width", D).set("gate_at", at + 5);
    return cb;
}

std::vector<CommandBuffer> Wan22Dit::step(uint32_t index) const {
    if (index >= steps()) throw std::runtime_error("paso fuera de las tablas de modulación");
    const std::string& p = experts_[expert(index)];
    const uint32_t row = index % steps_per_expert_;
    std::vector<CommandBuffer> out;
    CommandBuffer in;
    if (condition_) in.add_op(op_id("wan_put_columns"), "_wan.in").in({"_wan.lat16"});
    in.add_matmul("_wan.n", condition_ ? "_wan.in" : "_wan.lat16", p + "patch_in.weight");
    in.add_bias("_wan.n", "_wan.n", p + "patch_in.bias");
    in.add_op(op_id("flux2_to_f32"), kResidual).in({"_wan.n"});
    out.push_back(std::move(in));
    for (uint32_t l = 0; l < layers_; ++l) out.push_back(block(expert(index), l, row));
    CommandBuffer tail;
    tail.add_op(op_id("flux2_ln_mod"), "_wan.n").in({kResidual, p + "norm_out.mod"})
        .set("width", width_).set("scale_at", 2 * row).set("shift_at", 2 * row + 1).set("eps", eps_);
    tail.add_matmul("_wan.velocity", "_wan.n", p + "proj_out.weight");
    tail.add_bias("_wan.velocity", "_wan.velocity", p + "proj_out.bias");
    out.push_back(std::move(tail));
    return out;
}

void Wan22Dit::run_step(Engine& engine, const std::vector<CommandBuffer>& commands, const std::function<void(uint32_t)>& after_block) {
    for (size_t i = 0; i < commands.size(); ++i) {
        // [entrada, bloque 0 … bloque L−1, salida]
        if (streamer_ && i >= 1 && i <= layers_) streamer_->run(i - 1, commands[i]);
        else engine.execute(commands[i]);
        if (after_block && i >= 1 && i <= layers_) {
            engine.sync();
            after_block(uint32_t(i));
        }
    }
}

CommandBuffer Wan22Dit::euler(float dt) const {
    CommandBuffer cb;
    cb.add_op(op_id("wan_euler"), "_wan.lat32").in({"_wan.velocity"}).set("latents16", std::string("_wan.lat16")).set("dt", dt)
        .set("channels", channels_).set("patch", patch_ * patch_);
    return cb;
}

}  // namespace helios
