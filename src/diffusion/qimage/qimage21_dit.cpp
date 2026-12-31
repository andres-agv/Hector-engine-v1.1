#include "qimage21_dit.hpp"

#include "optype.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("DiT Qwen-Image: ") + where + ": " + cudaGetErrorString(error));
}

OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }

template <typename T> std::vector<T> listed(const std::string& text) {
    std::vector<T> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(T(std::stod(item)));
    return values;
}

std::string W(const std::string& name) { return "dit." + name + ".weight"; }
std::string B(uint32_t block, const char* part) { return "dit.block" + std::to_string(block) + "." + part + ".weight"; }
std::string pk(uint32_t block) { return "_q21d.pk" + std::to_string(block); }
std::string pv(uint32_t block) { return "_q21d.pv" + std::to_string(block); }

}  // namespace

void QImage21Dit::view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const {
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

// Tabla de RoPE [filas, head_dim] (cos y sin): por eje de `dim` canales, frecuencias
// θ^(−2j/dim) y cada ángulo repetido en el par (2j, 2j+1), como rope_params de diffusers.
void QImage21Dit::rope_table(Engine& engine, const std::string& name, const std::vector<std::array<int, 3>>& positions) const {
    const size_t rows = positions.size();
    std::vector<float> cos_table(rows * head_dim_), sin_table(rows * head_dim_);
    for (size_t r = 0; r < rows; ++r) {
        uint32_t at = 0;
        for (uint32_t a = 0; a < 3; ++a) {
            for (uint32_t j = 0; j < axes_[a] / 2; ++j) {
                const double freq = 1.0 / std::pow(theta_, double(2 * j) / double(axes_[a]));
                const double angle = double(positions[r][a]) * freq;
                for (uint32_t k = 0; k < 2; ++k) {
                    cos_table[r * head_dim_ + at + 2 * j + k] = float(std::cos(angle));
                    sin_table[r * head_dim_ + at + 2 * j + k] = float(std::sin(angle));
                }
            }
            at += axes_[a];
        }
    }
    auto& tensors = engine.tensors();
    tensors.allocate_and_register(name + "_cos", {uint32_t(rows), head_dim_}, dtype::FP32());
    tensors.allocate_and_register(name + "_sin", {uint32_t(rows), head_dim_}, dtype::FP32());
    need(cudaMemcpy(tensors.get(name + "_cos")->ptr, cos_table.data(), cos_table.size() * 4, cudaMemcpyHostToDevice), "rope");
    need(cudaMemcpy(tensors.get(name + "_sin")->ptr, sin_table.data(), sin_table.size() * 4, cudaMemcpyHostToDevice), "rope");
}

uint64_t QImage21Dit::working_bytes(const ModelConfig& config, uint32_t prefix, uint32_t grid_h, uint32_t grid_w) {
    const uint64_t D = uint64_t(config.get<int64_t>("dit_heads", 0)) * config.get<int64_t>("dit_head_dim", 0);
    const uint64_t F = uint64_t(config.get<int64_t>("dit_mlp_hidden", 0)), C = uint64_t(config.get<int64_t>("dit_in_channels", 0));
    const uint64_t L = uint64_t(config.get<int64_t>("dit_layers", 0)), hd = uint64_t(config.get<int64_t>("dit_head_dim", 0));
    const uint64_t N = uint64_t(grid_h) * grid_w, P = prefix, R = std::max(N, P);
    // h FP32; n, q, k, v, attn, o FP16; puerta, arriba y activación de la MLP; K/V de trabajo y del
    // prefijo; contexto, latentes y RoPE.
    return R * D * 4 + 6 * R * D * 2 + 3 * R * F * 2 + 2 * (P + N) * D * 2 + 2 * L * P * D * 2 + 3 * P * D * 2 +
           N * C * (4 + 2 + 2) + N * D * 2 + 2 * (P + N) * hd * 4;
}

void QImage21Dit::prepare(Engine& engine, const ModelConfig& config, const std::vector<QImage21Segment>& prefix, uint32_t grid_h,
                          uint32_t grid_w) {
    if (config.get<std::string>("image_family", "") != "qimage21") throw std::runtime_error("el HNF no es de Qwen-Image-2.1");
    layers_ = uint32_t(config.get<int64_t>("dit_layers", 0));
    heads_ = uint32_t(config.get<int64_t>("dit_heads", 0));
    head_dim_ = uint32_t(config.get<int64_t>("dit_head_dim", 0));
    mlp_ = uint32_t(config.get<int64_t>("dit_mlp_hidden", 0));
    channels_ = uint32_t(config.get<int64_t>("dit_in_channels", 0));
    context_ = uint32_t(config.get<int64_t>("dit_context_dim", 0));
    time_channels_ = uint32_t(config.get<int64_t>("dit_time_channels", 0));
    eps_ = float(config.get<double>("dit_norm_eps", 1e-6));
    theta_ = config.get<double>("dit_rope_theta", 10000.0);
    axes_ = listed<uint32_t>(config.get<std::string>("dit_rope_axes", ""));
    width_ = heads_ * head_dim_;
    segments_ = prefix;
    prefix_ = encoder_rows_ = reference_rows_ = 0;
    for (const QImage21Segment& segment : segments_) {
        prefix_ += segment.dit_rows();
        encoder_rows_ += segment.encoder_rows();
        if (segment.image) {
            if (segment.grid_h % 2 || segment.grid_w % 2) throw std::runtime_error("foto de referencia con una rejilla impar");
            reference_rows_ += segment.dit_rows();
        }
    }
    image_ = grid_h * grid_w;
    uint32_t rope_width = 0;
    for (uint32_t a : axes_) rope_width += a;
    if (!layers_ || !width_ || !mlp_ || !channels_ || !context_ || !time_channels_ || !prefix_ || !image_ || axes_.size() != 3 ||
        rope_width != head_dim_ || time_channels_ % 2 != 0)
        throw std::runtime_error("la configuración del DiT de Qwen-Image-2.1 está incompleta");
    const uint32_t D = width_, F = mlp_, P = prefix_, N = image_, R = std::max(P, N);
    auto& tensors = engine.tensors();
    const auto make = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        tensors.allocate_and_register(name, shape, type);
    };
    for (const char* name : {"_q21d.temb1", "_q21d.temb1s", "_q21d.temb", "_q21d.tact", "_q21d.out_scale", "_q21d.out_scale0"})
        make(name, {1, D}, dtype::FP16());
    make("_q21d.tproj", {1, time_channels_}, dtype::FP16());
    make("_q21d.mod", {1, 4 * D}, dtype::FP16());
    make("_q21d.mod0", {1, 4 * D}, dtype::FP16());
    const uint32_t E = encoder_rows_;
    make("_q21d.ctx_n", {E, context_}, dtype::FP16());
    make("_q21d.ctx_a", {E, D}, dtype::FP16());
    make("_q21d.ctx_g", {E, D}, dtype::FP16());
    make("_q21d.ctx", {E, D}, dtype::FP16());
    make("_q21d.joint", {P, D}, dtype::FP16());
    if (reference_rows_) {
        make("_q21d.reflat", {reference_rows_, channels_}, dtype::FP16());
        make("_q21d.refx", {reference_rows_, D}, dtype::FP16());
    }
    make("_q21d.h", {R, D}, dtype::FP32());
    for (const char* base : {"_q21d.n", "_q21d.q", "_q21d.k", "_q21d.v", "_q21d.attn", "_q21d.o"}) make(base, {R, D}, dtype::FP16());
    for (const char* base : {"_q21d.gate", "_q21d.up", "_q21d.act"}) make(base, {R, F}, dtype::FP16());
    for (const char* base : {"_q21d.h", "_q21d.n", "_q21d.q", "_q21d.k", "_q21d.v", "_q21d.attn", "_q21d.o", "_q21d.gate", "_q21d.up",
                             "_q21d.act"}) {
        view(engine, std::string(base) + "_pre", base, 0, P);
        view(engine, std::string(base) + "_img", base, 0, N);
    }
    // K/V de trabajo de la imagen: el prefijo (copiado de su caché) delante y la imagen detrás.
    make("_q21d.kw", {P + N, D}, dtype::FP16());
    make("_q21d.vw", {P + N, D}, dtype::FP16());
    for (const char* base : {"_q21d.kw", "_q21d.vw"}) {
        view(engine, std::string(base) + "_pre", base, 0, P);
        view(engine, std::string(base) + "_img", base, P, N);
    }
    for (uint32_t l = 0; l < layers_; ++l) {
        make(pk(l), {P, D}, dtype::FP16());
        make(pv(l), {P, D}, dtype::FP16());
    }
    // Las filas de cada tramo en la consulta y en la salida de la atención del prefijo.
    for (uint32_t k = 0, at = 0; k < segments_.size(); at += segments_[k].dit_rows(), ++k) {
        view(engine, "_q21d.qseg" + std::to_string(k), "_q21d.q", at, segments_[k].dit_rows());
        view(engine, "_q21d.aseg" + std::to_string(k), "_q21d.attn", at, segments_[k].dit_rows());
    }
    make("_q21d.lat32", {N, channels_}, dtype::FP32());
    make("_q21d.lat16", {N, channels_}, dtype::FP16());
    make(kVelocity, {N, channels_}, dtype::FP16());

    // La norma de txt_in guarda su peso centrado en cero: escala w + 1.
    {
        TensorInfo* w = tensors.get(W("txt_norm"));
        if (!w || w->dtype != dtype::FP16()) throw std::runtime_error("falta dit.txt_norm en FP16");
        std::vector<half> host(w->numel());
        need(cudaMemcpy(host.data(), w->ptr, host.size() * 2, cudaMemcpyDeviceToHost), "txt_norm");
        for (half& x : host) x = __float2half(__half2float(x) + 1.0f);
        make("_q21d.txt_norm", {uint32_t(host.size())}, dtype::FP16());
        need(cudaMemcpy(tensors.get("_q21d.txt_norm")->ptr, host.data(), host.size() * 2, cudaMemcpyHostToDevice), "txt_norm");
    }

    // RoPE, como QwenImage21Rope: el texto avanza una posición en los tres ejes; cada imagen fija
    // el cuadro en la posición alcanzada, centra alto y ancho (de −(n − n/2) a n/2 − 1) y avanza
    // la posición en el mayor de los dos. La imagen que se genera va la última.
    std::vector<std::array<int, 3>> text, image;
    int position = 0;
    const auto block = [&](std::vector<std::array<int, 3>>& out, uint32_t gh, uint32_t gw) {
        const int h0 = -int(gh - gh / 2), w0 = -int(gw - gw / 2);
        for (uint32_t y = 0; y < gh; ++y)
            for (uint32_t x = 0; x < gw; ++x) out.push_back({position, h0 + int(y), w0 + int(x)});
        position += int(std::max(gh, gw));
    };
    for (const QImage21Segment& segment : segments_) {
        if (segment.image) {
            block(text, segment.grid_h, segment.grid_w);
        } else {
            for (uint32_t i = 0; i < segment.rows; ++i, ++position) text.push_back({position, position, position});
        }
    }
    block(image, grid_h, grid_w);
    rope_table(engine, "_q21d.rope_pre", text);
    rope_table(engine, "_q21d.rope_img", image);
}

void QImage21Dit::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_q21d.", 0) == 0) engine.tensors().remove(name);
    }
    image_ = prefix_ = 0;
}

void QImage21Dit::time_embedding(Engine& engine, float sigma, const std::string& mod, const std::string& out_scale) {
    // [cos(t·f_j), sin(t·f_j)], t = sigma · 1000, f_j = 10000^(−j/half) (QwenImage21TemporalTimesteps).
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
    need(cudaMemcpy(engine.tensors().get("_q21d.tproj")->ptr, proj.data(), proj.size() * 2, cudaMemcpyHostToDevice), "tiempo");
    CommandBuffer cb;
    cb.add_matmul("_q21d.temb1", "_q21d.tproj", W("time.linear_1"));
    cb.add_op(op::SILU(), "_q21d.temb1s").in({"_q21d.temb1"});
    cb.add_matmul("_q21d.temb", "_q21d.temb1s", W("time.linear_2"));
    cb.add_op(op::SILU(), "_q21d.tact").in({"_q21d.temb"});
    cb.add_matmul(mod, "_q21d.tact", W("modulation"));
    cb.add_matmul(out_scale, "_q21d.tact", W("norm_out"));
    engine.execute(cb);
}

void QImage21Dit::set_prompt(Engine& engine, const std::string& prompt_embeds, const std::vector<float>& references) {
    TensorInfo* prompt = engine.tensors().get(prompt_embeds);
    if (!prompt || prompt->shape.size() != 2 || prompt->shape[0] < encoder_rows_ || prompt->shape[1] != context_)
        throw std::runtime_error("el contexto del prompt no tiene la forma que espera el DiT");
    if (references.size() != size_t(reference_rows_) * channels_) throw std::runtime_error("latentes de referencia de otro tamaño");
    view(engine, "_q21d.prompt", prompt_embeds, 0, encoder_rows_);
    time_embedding(engine, 0.0f, "_q21d.mod0", "_q21d.out_scale0");
    // txt_in: RMSNorm (peso + 1), lineal, GELU tanh, lineal. Los puestos de las fotos también
    // pasan, pero luego los sustituyen sus latentes (como joint_hidden_states en diffusers).
    CommandBuffer cb;
    cb.add_op(op::RMSNORM(), "_q21d.ctx_n").in({"_q21d.prompt", "_q21d.txt_norm"}).set("eps", eps_);
    cb.add_matmul("_q21d.ctx_a", "_q21d.ctx_n", W("txt_in"));
    cb.add_op(op::GELU(), "_q21d.ctx_g").in({"_q21d.ctx_a"});
    cb.add_matmul("_q21d.ctx", "_q21d.ctx_g", W("txt_out"));
    if (reference_rows_) {
        std::vector<half> low(references.size());
        for (size_t i = 0; i < low.size(); ++i) low[i] = __float2half(references[i]);
        engine.sync();
        need(cudaMemcpy(engine.tensors().get("_q21d.reflat")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "referencias");
        cb.add_matmul("_q21d.refx", "_q21d.reflat", W("img_in"));
    }
    engine.execute(cb);
    engine.sync();
    // La secuencia del prefijo: el texto en su sitio y, donde iban los puestos de cada foto, sus latentes.
    {
        const size_t row = size_t(width_) * 2;
        char* joint = static_cast<char*>(engine.tensors().get("_q21d.joint")->ptr);
        const char* ctx = static_cast<const char*>(engine.tensors().get("_q21d.ctx")->ptr);
        const char* refx = reference_rows_ ? static_cast<const char*>(engine.tensors().get("_q21d.refx")->ptr) : nullptr;
        size_t at = 0, encoder_at = 0, reference_at = 0;
        for (const QImage21Segment& segment : segments_) {
            const size_t rows = segment.dit_rows();
            const char* from = segment.image ? refx + reference_at * row : ctx + encoder_at * row;
            need(cudaMemcpy(joint + at * row, from, rows * row, cudaMemcpyDeviceToDevice), "componer el prefijo");
            at += rows;
            encoder_at += segment.encoder_rows();
            if (segment.image) reference_at += rows;
        }
    }
    CommandBuffer to32;
    to32.add_op(op_id("flux2_to_f32"), "_q21d.h_pre").in({"_q21d.joint"});
    engine.execute(to32);
    for (uint32_t l = 0; l < layers_; ++l) {
        if (streamer_) streamer_->run(l, prefix_block(l));
        else engine.execute(prefix_block(l));
    }
    engine.sync();
    engine.tensors().remove("_q21d.prompt");
}

void QImage21Dit::set_latents(Engine& engine, const std::vector<float>& latents) {
    if (latents.size() != size_t(image_) * channels_) throw std::runtime_error("latentes de otro tamaño");
    std::vector<half> low(latents.size());
    for (size_t i = 0; i < latents.size(); ++i) low[i] = __float2half(latents[i]);
    need(cudaMemcpy(engine.tensors().get("_q21d.lat32")->ptr, latents.data(), latents.size() * 4, cudaMemcpyHostToDevice), "latentes");
    need(cudaMemcpy(engine.tensors().get("_q21d.lat16")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "latentes");
}

std::vector<float> QImage21Dit::latents(Engine& engine) const {
    std::vector<float> out(size_t(image_) * channels_);
    engine.sync();
    need(cudaMemcpy(out.data(), engine.tensors().get("_q21d.lat32")->ptr, out.size() * 4, cudaMemcpyDeviceToHost), "latentes");
    return out;
}

// Un bloque sobre el prefijo, con la modulación de t = 0: su K/V se queda en la caché del bloque.
CommandBuffer QImage21Dit::prefix_block(uint32_t index) const {
    const uint32_t D = width_, P = prefix_;
    CommandBuffer cb;
    const auto ln = [&](uint32_t scale_at) {
        cb.add_op(op_id("flux2_ln_mod"), "_q21d.n_pre").in({"_q21d.h_pre", "_q21d.mod0"})
            .set("width", D).set("scale_at", scale_at).set("no_shift", uint32_t(1)).set("eps", eps_);
    };
    const auto gate = [&](uint32_t gate_at, const char* y) {
        cb.add_op(op_id("flux2_gated_add"), "_q21d.h_pre").in({"_q21d.mod0", y}).set("width", D).set("gate_at", gate_at)
            .set("tanh", uint32_t(1));
    };
    ln(0);
    cb.add_matmul("_q21d.q_pre", "_q21d.n_pre", B(index, "q"));
    cb.add_matmul("_q21d.k_pre", "_q21d.n_pre", B(index, "k"));
    cb.add_matmul("_q21d.v_pre", "_q21d.n_pre", B(index, "v"));
    cb.add_op(op_id("flux2_qk_prep"), "_q21d.q_pre")
        .in({"_q21d.q_pre", "_q21d.k_pre", "_q21d.v_pre", B(index, "q_norm"), B(index, "k_norm"), "_q21d.rope_pre_cos",
             "_q21d.rope_pre_sin"})
        .set("k_out", pk(index)).set("v_out", pv(index)).set("in_stride", D).set("out_stride", D).set("row0", uint32_t(0))
        .set("rows", P).set("heads", heads_).set("head_dim", head_dim_).set("eps", eps_);
    // Tramo a tramo: cada uno ve lo anterior y, el texto causal y la foto entera, lo suyo.
    for (uint32_t k = 0, at = 0; k < segments_.size(); at += segments_[k].dit_rows(), ++k) {
        const uint32_t rows = segments_[k].dit_rows();
        Command& attention = cb.add_op(op_id("attention_prefill_cached"), "_q21d.aseg" + std::to_string(k))
            .in({"_q21d.qseg" + std::to_string(k), pk(index), pv(index)})
            .set("num_heads", heads_).set("num_kv_heads", heads_).set("head_dim", head_dim_)
            .set("scale", 1.0f / std::sqrt(float(head_dim_))).set("seq_len", rows).set("past_len", at).set("max_seq_len", P);
        if (segments_[k].image) attention.set("bidir_begin", at).set("bidir_end", at + rows).set("flash", uint32_t(1));
    }
    cb.add_matmul("_q21d.o_pre", "_q21d.attn_pre", B(index, "o"));
    gate(1, "_q21d.o_pre");
    ln(2);
    cb.add_matmul("_q21d.gate_pre", "_q21d.n_pre", B(index, "mlp_gate"));
    cb.add_matmul("_q21d.up_pre", "_q21d.n_pre", B(index, "mlp_up"));
    cb.add_op(op::SILU_MUL(), "_q21d.act_pre").in({"_q21d.gate_pre", "_q21d.up_pre"});
    cb.add_matmul("_q21d.o_pre", "_q21d.act_pre", B(index, "mlp_down"));
    gate(3, "_q21d.o_pre");
    return cb;
}

// Un bloque sobre la imagen: atiende al prefijo (su caché) y a sí misma, sin máscara.
CommandBuffer QImage21Dit::image_block(uint32_t index) const {
    const uint32_t D = width_, P = prefix_, N = image_;
    CommandBuffer cb;
    const auto ln = [&](uint32_t scale_at) {
        cb.add_op(op_id("flux2_ln_mod"), "_q21d.n_img").in({"_q21d.h_img", "_q21d.mod"})
            .set("width", D).set("scale_at", scale_at).set("no_shift", uint32_t(1)).set("eps", eps_);
    };
    const auto gate = [&](uint32_t gate_at, const char* y) {
        cb.add_op(op_id("flux2_gated_add"), "_q21d.h_img").in({"_q21d.mod", y}).set("width", D).set("gate_at", gate_at)
            .set("tanh", uint32_t(1));
    };
    ln(0);
    cb.add_matmul("_q21d.q_img", "_q21d.n_img", B(index, "q"));
    cb.add_matmul("_q21d.k_img", "_q21d.n_img", B(index, "k"));
    cb.add_matmul("_q21d.v_img", "_q21d.n_img", B(index, "v"));
    cb.add_op(op_id("flux2_qk_prep"), "_q21d.q_img")
        .in({"_q21d.q_img", "_q21d.k_img", "_q21d.v_img", B(index, "q_norm"), B(index, "k_norm"), "_q21d.rope_img_cos",
             "_q21d.rope_img_sin"})
        .set("k_out", std::string("_q21d.kw_img")).set("v_out", std::string("_q21d.vw_img")).set("in_stride", D)
        .set("out_stride", D).set("row0", uint32_t(0)).set("rows", N).set("heads", heads_).set("head_dim", head_dim_).set("eps", eps_);
    cb.add_op(op_id("flux2_copy_cols"), "_q21d.kw_pre").in({pk(index)}).set("width", D).set("rows", P).set("out_stride", D)
        .set("out_offset", uint32_t(0));
    cb.add_op(op_id("flux2_copy_cols"), "_q21d.vw_pre").in({pv(index)}).set("width", D).set("rows", P).set("out_stride", D)
        .set("out_offset", uint32_t(0));
    cb.add_op(op_id("attention_prefill_cached"), "_q21d.attn_img").in({"_q21d.q_img", "_q21d.kw", "_q21d.vw"})
        .set("num_heads", heads_).set("num_kv_heads", heads_).set("head_dim", head_dim_)
        .set("scale", 1.0f / std::sqrt(float(head_dim_))).set("seq_len", N).set("past_len", P).set("max_seq_len", P + N)
        .set("bidir_begin", P).set("bidir_end", P + N).set("flash", uint32_t(1));
    cb.add_matmul("_q21d.o_img", "_q21d.attn_img", B(index, "o"));
    gate(1, "_q21d.o_img");
    ln(2);
    cb.add_matmul("_q21d.gate_img", "_q21d.n_img", B(index, "mlp_gate"));
    cb.add_matmul("_q21d.up_img", "_q21d.n_img", B(index, "mlp_up"));
    cb.add_op(op::SILU_MUL(), "_q21d.act_img").in({"_q21d.gate_img", "_q21d.up_img"});
    cb.add_matmul("_q21d.o_img", "_q21d.act_img", B(index, "mlp_down"));
    gate(3, "_q21d.o_img");
    return cb;
}

std::vector<CommandBuffer> QImage21Dit::step(Engine& engine, float sigma) {
    time_embedding(engine, sigma, "_q21d.mod", "_q21d.out_scale");
    std::vector<CommandBuffer> out;
    CommandBuffer in;
    in.add_matmul("_q21d.n_img", "_q21d.lat16", W("img_in"));
    in.add_op(op_id("flux2_to_f32"), "_q21d.h_img").in({"_q21d.n_img"});
    out.push_back(std::move(in));
    for (uint32_t l = 0; l < layers_; ++l) out.push_back(image_block(l));
    // Salida: LayerNorm · (1 + escala) y proj_out.
    CommandBuffer tail;
    tail.add_op(op_id("flux2_ln_mod"), "_q21d.n_img").in({"_q21d.h_img", "_q21d.out_scale"})
        .set("width", width_).set("scale_at", uint32_t(0)).set("no_shift", uint32_t(1)).set("eps", eps_);
    tail.add_matmul(kVelocity, "_q21d.n_img", W("proj_out"));
    out.push_back(std::move(tail));
    return out;
}

void QImage21Dit::run_step(Engine& engine, const std::vector<CommandBuffer>& commands) {
    for (size_t i = 0; i < commands.size(); ++i) {
        // [entrada, bloque 0 … bloque L−1, salida]
        if (streamer_ && i >= 1 && i <= layers_) streamer_->run(i - 1, commands[i]);
        else engine.execute(commands[i]);
    }
}

std::vector<std::string> QImage21Dit::block_prefixes(const ModelConfig& config) {
    std::vector<std::string> out;
    for (int64_t l = 0; l < config.get<int64_t>("dit_layers", 0); ++l) out.push_back("dit.block" + std::to_string(l) + ".");
    return out;
}

CommandBuffer QImage21Dit::euler(float dt) const {
    CommandBuffer cb;
    cb.add_op(op_id("flux2_euler"), "_q21d.lat32").in({kVelocity}).set("latents16", std::string("_q21d.lat16")).set("dt", dt);
    return cb;
}

std::vector<float> QImage21Dit::sigmas(const ModelConfig& config) {
    std::vector<float> out = listed<float>(config.get<std::string>("image_sample_sigmas", ""));
    if (out.empty()) throw std::runtime_error("el HNF no trae image_sample_sigmas");
    out.push_back(0.0f);
    return out;
}

}  // namespace helios
