#include "flux2_dit.hpp"

#include "optype.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("DiT FLUX.2: ") + where + ": " + cudaGetErrorString(error));
}

OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }

std::vector<uint32_t> listed(const std::string& text) {
    std::vector<uint32_t> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(uint32_t(std::stoul(item)));
    return values;
}

std::string W(const std::string& name) { return "dit." + name + ".weight"; }

}  // namespace

void Flux2Dit::view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const {
    TensorInfo* whole = engine.tensors().get(base);
    const size_t row_bytes = whole->size_bytes / whole->shape[0];
    TensorInfo part;
    part.ptr = static_cast<char*>(whole->ptr) + row0 * row_bytes;
    part.shape = {rows, whole->shape[1]};
    part.dtype = whole->dtype;
    part.size_bytes = rows * row_bytes;
    part.owns_memory = false;
    engine.tensors().register_tensor(name, part);
}

uint64_t Flux2Dit::working_bytes(const ModelConfig& config, uint32_t grid_h, uint32_t grid_w,
                                 const std::vector<std::pair<uint32_t, uint32_t>>& references) {
    const uint64_t D = uint64_t(config.get<int64_t>("dit_heads", 0)) * config.get<int64_t>("dit_head_dim", 0);
    const uint64_t F = uint64_t(config.get<int64_t>("dit_mlp_hidden", 0)), C = uint64_t(config.get<int64_t>("dit_in_channels", 0));
    const uint64_t hd = uint64_t(config.get<int64_t>("dit_head_dim", 0));
    uint64_t image = uint64_t(grid_h) * grid_w, stream = image;
    for (const auto& r : references) stream += uint64_t(r.first) * r.second;
    const uint64_t S = uint64_t(config.get<int64_t>("text_max_tokens", 0)) + stream;
    // h FP32; n, q, k, v, attn, o FP16; proj (y ff1) y cat (y ffa); latentes, x_emb y RoPE.
    return S * D * 4 + 6 * S * D * 2 + S * (3 * D + 2 * F) * 2 + S * (D + F) * 2 + image * C * 4 + stream * C * 2 + stream * D * 2 +
           image * C * 2 + 2 * S * hd * 4;
}

void Flux2Dit::prepare(Engine& engine, const ModelConfig& config, uint32_t grid_h, uint32_t grid_w,
                       const std::vector<std::pair<uint32_t, uint32_t>>& references) {
    if (config.get<std::string>("image_family", "") != "flux2") throw std::runtime_error("el HNF no es de FLUX.2");
    doubles_ = uint32_t(config.get<int64_t>("dit_double_layers", 0));
    singles_ = uint32_t(config.get<int64_t>("dit_single_layers", 0));
    heads_ = uint32_t(config.get<int64_t>("dit_heads", 0));
    head_dim_ = uint32_t(config.get<int64_t>("dit_head_dim", 0));
    mlp_ = uint32_t(config.get<int64_t>("dit_mlp_hidden", 0));
    channels_ = uint32_t(config.get<int64_t>("dit_in_channels", 0));
    context_ = uint32_t(config.get<int64_t>("dit_context_dim", 0));
    time_channels_ = uint32_t(config.get<int64_t>("dit_time_channels", 0));
    text_ = uint32_t(config.get<int64_t>("text_max_tokens", 0));
    eps_ = float(config.get<double>("dit_norm_eps", 1e-6));
    const std::vector<uint32_t> axes = listed(config.get<std::string>("dit_rope_axes", ""));
    const double theta = config.get<double>("dit_rope_theta", 0.0);
    width_ = heads_ * head_dim_;
    image_ = grid_h * grid_w;
    ref_ = 0;
    for (const auto& r : references) ref_ += r.first * r.second;
    uint32_t rope_width = 0;
    for (uint32_t a : axes) rope_width += a;
    if (!doubles_ || !singles_ || !width_ || !mlp_ || !channels_ || !context_ || !time_channels_ || !text_ || !image_ ||
        axes.size() != 4 || rope_width != head_dim_ || theta <= 0.0 || time_channels_ % 2 != 0) {
        throw std::runtime_error("la configuración del DiT de FLUX.2 está incompleta");
    }
    const uint32_t I = image_ + ref_, S = text_ + I, D = width_, F = mlp_;
    auto& tensors = engine.tensors();
    const auto make = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        tensors.allocate_and_register(name, shape, type);
    };
    // Un tensor que vive dentro de otro (mismas filas, otra forma), para compartir memoria.
    const auto alias = [&](const std::string& name, const std::string& base, std::vector<uint32_t> shape) {
        TensorInfo* whole = tensors.get(base);
        TensorInfo part;
        part.ptr = whole->ptr;
        part.shape = shape;
        part.dtype = whole->dtype;
        part.size_bytes = size_t(shape[0]) * shape[1] * 2;
        part.owns_memory = false;
        if (part.size_bytes > whole->size_bytes) throw std::runtime_error("DiT FLUX.2: alias mayor que su base");
        tensors.register_tensor(name, part);
    };
    make("_dit.tproj", {1, time_channels_}, dtype::FP16());
    make("_dit.temb1", {1, D}, dtype::FP16());
    make("_dit.temb1s", {1, D}, dtype::FP16());
    make("_dit.temb", {1, D}, dtype::FP16());
    make("_dit.tact", {1, D}, dtype::FP16());
    make("_dit.mod_img", {1, 6 * D}, dtype::FP16());
    make("_dit.mod_txt", {1, 6 * D}, dtype::FP16());
    make("_dit.mod_single", {1, 3 * D}, dtype::FP16());
    make("_dit.mod_out", {1, 2 * D}, dtype::FP16());
    make("_dit.ctx", {text_, D}, dtype::FP16());
    make("_dit.lat32", {image_, channels_}, dtype::FP32());
    make("_dit.lat16", {I, channels_}, dtype::FP16());
    make("_dit.x_emb", {I, D}, dtype::FP16());
    make(kVelocity, {image_, channels_}, dtype::FP16());
    make("_dit.h", {S, D}, dtype::FP32());
    for (const char* base : {"_dit.n", "_dit.q", "_dit.k", "_dit.v", "_dit.attn", "_dit.o"}) make(base, {S, D}, dtype::FP16());
    make("_dit.proj", {S, 3 * D + 2 * F}, dtype::FP16());
    make("_dit.cat", {S, D + F}, dtype::FP16());
    alias("_dit.ff1", "_dit.proj", {S, 2 * F});
    alias("_dit.ffa", "_dit.cat", {S, F});
    for (const char* base : {"_dit.h", "_dit.n", "_dit.q", "_dit.k", "_dit.v", "_dit.attn", "_dit.o", "_dit.ff1", "_dit.ffa"}) {
        view(engine, std::string(base) + "_txt", base, 0, text_);
        view(engine, std::string(base) + "_img", base, text_, I);
    }
    // La salida solo mira los tokens de la imagen (las referencias van detrás).
    view(engine, "_dit.h_out", "_dit.h", text_, image_);
    view(engine, "_dit.n_out", "_dit.n", text_, image_);

    // RoPE: cada fila tiene sus posiciones (t, h, w, l). Texto: (0, 0, 0, i); imagen: (0, y, x, 0);
    // referencia n: (10·(n + 1), y, x, 0). Por eje de `dim` canales, frecuencias θ^(−2j/dim) y cada
    // ángulo repetido en el par (2j, 2j+1), como get_1d_rotary_pos_embed con
    // repeat_interleave_real (en float64, como diffusers en CPU).
    std::vector<std::array<double, 4>> positions(S, std::array<double, 4>{0.0, 0.0, 0.0, 0.0});
    for (uint32_t r = 0; r < text_; ++r) positions[r][3] = double(r);
    for (uint32_t i = 0; i < image_; ++i) positions[text_ + i] = {0.0, double(i / grid_w), double(i % grid_w), 0.0};
    uint32_t row = text_ + image_;
    for (size_t n = 0; n < references.size(); ++n) {
        const uint32_t rh = references[n].first, rw = references[n].second;
        for (uint32_t i = 0; i < rh * rw; ++i) positions[row++] = {10.0 * double(n + 1), double(i / rw), double(i % rw), 0.0};
    }
    std::vector<float> cos_table(size_t(S) * head_dim_), sin_table(size_t(S) * head_dim_);
    for (uint32_t r = 0; r < S; ++r) {
        const std::array<double, 4>& pos = positions[r];
        uint32_t at = 0;
        for (uint32_t a = 0; a < 4; ++a) {
            for (uint32_t j = 0; j < axes[a] / 2; ++j) {
                const double freq = 1.0 / std::pow(theta, double(2 * j) / double(axes[a]));
                const double angle = pos[a] * freq;
                for (uint32_t k = 0; k < 2; ++k) {
                    cos_table[size_t(r) * head_dim_ + at + 2 * j + k] = float(std::cos(angle));
                    sin_table[size_t(r) * head_dim_ + at + 2 * j + k] = float(std::sin(angle));
                }
            }
            at += axes[a];
        }
    }
    make("_dit.rope_cos", {S, head_dim_}, dtype::FP32());
    make("_dit.rope_sin", {S, head_dim_}, dtype::FP32());
    need(cudaMemcpy(tensors.get("_dit.rope_cos")->ptr, cos_table.data(), cos_table.size() * 4, cudaMemcpyHostToDevice), "rope");
    need(cudaMemcpy(tensors.get("_dit.rope_sin")->ptr, sin_table.data(), sin_table.size() * 4, cudaMemcpyHostToDevice), "rope");
}

void Flux2Dit::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_dit.", 0) == 0) engine.tensors().remove(name);
    }
    image_ = 0;
}

void Flux2Dit::set_prompt(Engine& engine, const std::string& prompt_embeds) {
    TensorInfo* prompt = engine.tensors().get(prompt_embeds);
    if (!prompt || prompt->shape.size() != 2 || prompt->shape[0] != text_ || prompt->shape[1] != context_)
        throw std::runtime_error("el contexto del prompt no tiene la forma que espera el DiT");
    CommandBuffer cb;
    cb.add_matmul("_dit.ctx", prompt_embeds, W("context_embedder"));
    engine.execute(cb);
    engine.sync();
}

void Flux2Dit::set_latents(Engine& engine, const std::vector<float>& latents) {
    if (latents.size() != size_t(image_) * channels_) throw std::runtime_error("latentes de otro tamaño");
    std::vector<half> low(latents.size());
    for (size_t i = 0; i < latents.size(); ++i) low[i] = __float2half(latents[i]);
    need(cudaMemcpy(engine.tensors().get("_dit.lat32")->ptr, latents.data(), latents.size() * 4, cudaMemcpyHostToDevice), "latentes");
    need(cudaMemcpy(engine.tensors().get("_dit.lat16")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "latentes");
}

void Flux2Dit::set_references(Engine& engine, const std::vector<float>& latents) {
    if (latents.size() != size_t(ref_) * channels_) throw std::runtime_error("latentes de referencia de otro tamaño");
    std::vector<half> low(latents.size());
    for (size_t i = 0; i < latents.size(); ++i) low[i] = __float2half(latents[i]);
    char* lat16 = static_cast<char*>(engine.tensors().get("_dit.lat16")->ptr) + size_t(image_) * channels_ * 2;
    need(cudaMemcpy(lat16, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "referencias");
}

std::vector<float> Flux2Dit::latents(Engine& engine) const {
    std::vector<float> out(size_t(image_) * channels_);
    engine.sync();
    need(cudaMemcpy(out.data(), engine.tensors().get("_dit.lat32")->ptr, out.size() * 4, cudaMemcpyDeviceToHost), "latentes");
    return out;
}

std::vector<CommandBuffer> Flux2Dit::step(Engine& engine, float sigma) {
    // El DiT recibe t = sigma y lo multiplica por 1000 (num_train_timesteps); el embedding es el de
    // diffusers con flip_sin_to_cos: [cos(t·f_j), sin(t·f_j)], f_j = 10000^(−j/half).
    const uint32_t half_width = time_channels_ / 2;
    const double t = double(sigma) * 1000.0;
    std::vector<half> proj(time_channels_);
    for (uint32_t j = 0; j < half_width; ++j) {
        const float f = float(std::exp(-std::log(10000.0) * double(j) / double(half_width)));
        const float angle = float(t) * f;
        proj[j] = __float2half(std::cos(angle));
        proj[half_width + j] = __float2half(std::sin(angle));
    }
    engine.sync();
    need(cudaMemcpy(engine.tensors().get("_dit.tproj")->ptr, proj.data(), proj.size() * 2, cudaMemcpyHostToDevice), "tiempo");

    std::vector<CommandBuffer> out;
    CommandBuffer in;
    in.add_matmul("_dit.temb1", "_dit.tproj", W("time.linear_1"));
    in.add_op(op::SILU(), "_dit.temb1s").in({"_dit.temb1"});
    in.add_matmul("_dit.temb", "_dit.temb1s", W("time.linear_2"));
    in.add_op(op::SILU(), "_dit.tact").in({"_dit.temb"});
    in.add_matmul("_dit.mod_img", "_dit.tact", W("mod_img"));
    in.add_matmul("_dit.mod_txt", "_dit.tact", W("mod_txt"));
    in.add_matmul("_dit.mod_single", "_dit.tact", W("mod_single"));
    in.add_matmul("_dit.mod_out", "_dit.tact", W("norm_out"));
    in.add_matmul("_dit.x_emb", "_dit.lat16", W("x_embedder"));
    in.add_op(op_id("flux2_to_f32"), "_dit.h_img").in({"_dit.x_emb"});
    in.add_op(op_id("flux2_to_f32"), "_dit.h_txt").in({"_dit.ctx"});
    out.push_back(std::move(in));
    for (uint32_t i = 0; i < doubles_; ++i) out.push_back(double_block(i));
    for (uint32_t i = 0; i < singles_; ++i) out.push_back(single_block(i));

    // Salida: AdaLayerNormContinuous (escala y luego desplazamiento) sobre la imagen y proj_out.
    CommandBuffer tail;
    tail.add_op(op_id("flux2_ln_mod"), "_dit.n_out").in({"_dit.h_out", "_dit.mod_out"})
        .set("width", width_).set("shift_at", uint32_t(1)).set("scale_at", uint32_t(0)).set("eps", eps_);
    tail.add_matmul(kVelocity, "_dit.n_out", W("proj_out"));
    out.push_back(std::move(tail));
    return out;
}

CommandBuffer Flux2Dit::euler(float dt) const {
    CommandBuffer cb;
    cb.add_op(op_id("flux2_euler"), "_dit.lat32").in({kVelocity}).set("latents16", std::string("_dit.lat16")).set("dt", dt);
    return cb;
}

CommandBuffer Flux2Dit::double_block(uint32_t index) const {
    const std::string B = "double" + std::to_string(index) + ".";
    const uint32_t D = width_, F = mlp_;
    CommandBuffer cb;
    const auto ln = [&](const char* stream, uint32_t shift_at, uint32_t scale_at) {
        const std::string s = stream;
        cb.add_op(op_id("flux2_ln_mod"), "_dit.n_" + s).in({"_dit.h_" + s, "_dit.mod_" + s})
            .set("width", D).set("shift_at", shift_at).set("scale_at", scale_at).set("eps", eps_);
    };
    const auto gate = [&](const char* stream, uint32_t gate_at, const std::string& y) {
        const std::string s = stream;
        cb.add_op(op_id("flux2_gated_add"), "_dit.h_" + s).in({"_dit.mod_" + s, y}).set("width", D).set("gate_at", gate_at);
    };
    // Atención conjunta: cada flujo con sus proyecciones y normas; texto en las primeras filas.
    for (const char* s : {"txt", "img"}) {
        const std::string n = std::string("_dit.n_") + s, w = B + s + ".";
        ln(s, 0, 1);
        cb.add_matmul(std::string("_dit.q_") + s, n, W(w + "q"));
        cb.add_matmul(std::string("_dit.k_") + s, n, W(w + "k"));
        cb.add_matmul(std::string("_dit.v_") + s, n, W(w + "v"));
        const bool text = std::string(s) == "txt";
        cb.add_op(op_id("flux2_qk_prep"), std::string("_dit.q_") + s)
            .in({std::string("_dit.q_") + s, std::string("_dit.k_") + s, std::string("_dit.v_") + s, W(w + "q_norm"),
                 W(w + "k_norm"), "_dit.rope_cos", "_dit.rope_sin"})
            .set("k_out", std::string("_dit.k_") + s).set("v_out", std::string("_dit.v_") + s)
            .set("in_stride", D).set("out_stride", D).set("row0", text ? uint32_t(0) : text_)
            .set("rows", text ? text_ : image_ + ref_).set("heads", heads_).set("head_dim", head_dim_).set("eps", eps_);
    }
    const uint32_t S = text_ + image_ + ref_;
    cb.add_op(op_id("attention_prefill_cached"), "_dit.attn").in({"_dit.q", "_dit.k", "_dit.v"})
        .set("num_heads", heads_).set("num_kv_heads", heads_).set("head_dim", head_dim_)
        .set("scale", 1.0f / std::sqrt(float(head_dim_))).set("seq_len", S).set("past_len", uint32_t(0))
        .set("max_seq_len", S).set("bidir_begin", uint32_t(0)).set("bidir_end", S).set("flash", uint32_t(1));
    for (const char* s : {"txt", "img"}) {
        const std::string w = B + s + ".";
        cb.add_matmul(std::string("_dit.o_") + s, std::string("_dit.attn_") + s, W(w + "o"));
        gate(s, 2, std::string("_dit.o_") + s);
        // MLP con SwiGLU de mitades.
        ln(s, 3, 4);
        cb.add_matmul(std::string("_dit.ff1_") + s, std::string("_dit.n_") + s, W(w + "ff_in"));
        cb.add_op(op_id("flux2_swiglu"), std::string("_dit.ffa_") + s).in({std::string("_dit.ff1_") + s})
            .set("in_stride", 2 * F).set("out_stride", F).set("rows", std::string(s) == "txt" ? text_ : image_ + ref_)
            .set("half_width", F);
        cb.add_matmul(std::string("_dit.o_") + s, std::string("_dit.ffa_") + s, W(w + "ff_out"));
        gate(s, 5, std::string("_dit.o_") + s);
    }
    return cb;
}

CommandBuffer Flux2Dit::single_block(uint32_t index) const {
    const std::string B = "single" + std::to_string(index) + ".";
    const uint32_t D = width_, F = mlp_, S = text_ + image_ + ref_, P = 3 * D + 2 * F;
    CommandBuffer cb;
    cb.add_op(op_id("flux2_ln_mod"), "_dit.n").in({"_dit.h", "_dit.mod_single"})
        .set("width", D).set("shift_at", uint32_t(0)).set("scale_at", uint32_t(1)).set("eps", eps_);
    cb.add_matmul("_dit.proj", "_dit.n", W(B + "qkv_mlp"));
    cb.add_op(op_id("flux2_qk_prep"), "_dit.q")
        .in({"_dit.proj", "_dit.proj", "_dit.proj", W(B + "q_norm"), W(B + "k_norm"), "_dit.rope_cos", "_dit.rope_sin"})
        .set("q_offset", uint32_t(0)).set("k_offset", D).set("v_offset", 2 * D)
        .set("k_out", std::string("_dit.k")).set("v_out", std::string("_dit.v"))
        .set("in_stride", P).set("out_stride", D).set("row0", uint32_t(0)).set("rows", S)
        .set("heads", heads_).set("head_dim", head_dim_).set("eps", eps_);
    // La MLP va directa a la segunda parte de la concatenación [atención | MLP].
    cb.add_op(op_id("flux2_swiglu"), "_dit.cat").in({"_dit.proj"})
        .set("in_offset", 3 * D).set("in_stride", P).set("out_offset", D).set("out_stride", D + F)
        .set("rows", S).set("half_width", F);
    cb.add_op(op_id("attention_prefill_cached"), "_dit.attn").in({"_dit.q", "_dit.k", "_dit.v"})
        .set("num_heads", heads_).set("num_kv_heads", heads_).set("head_dim", head_dim_)
        .set("scale", 1.0f / std::sqrt(float(head_dim_))).set("seq_len", S).set("past_len", uint32_t(0))
        .set("max_seq_len", S).set("bidir_begin", uint32_t(0)).set("bidir_end", S).set("flash", uint32_t(1));
    cb.add_op(op_id("flux2_copy_cols"), "_dit.cat").in({"_dit.attn"})
        .set("width", D).set("rows", S).set("out_stride", D + F).set("out_offset", uint32_t(0));
    cb.add_matmul("_dit.o", "_dit.cat", W(B + "out"));
    cb.add_op(op_id("flux2_gated_add"), "_dit.h").in({"_dit.mod_single", "_dit.o"}).set("width", D).set("gate_at", uint32_t(2));
    return cb;
}

std::vector<float> Flux2Dit::sigmas(uint32_t steps, uint32_t image_tokens) {
    // compute_empirical_mu de diffusers (pipeline_flux2): una recta en los tokens de imagen,
    // interpolada en el número de pasos entre las medidas a 10 y a 200 pasos.
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    double mu;
    if (image_tokens > 4300) {
        mu = a2 * image_tokens + b2;
    } else {
        const double m200 = a2 * image_tokens + b2, m10 = a1 * image_tokens + b1;
        const double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
        mu = a * steps + b;
    }
    std::vector<float> out;
    for (uint32_t i = 0; i < steps; ++i) {
        // np.linspace(1, 1/n, n) y el desplazamiento exponencial: e^mu / (e^mu + (1/s − 1)).
        const double s = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * double(i) / double(steps - 1);
        out.push_back(float(std::exp(mu) / (std::exp(mu) + (1.0 / s - 1.0))));
    }
    out.push_back(0.0f);
    return out;
}

}  // namespace helios
