#include "qimage2512_dit.hpp"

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
    if (error != cudaSuccess) throw std::runtime_error(std::string("DiT Qwen-Image-2512: ") + where + ": " + cudaGetErrorString(error));
}

OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }

template <typename T> std::vector<T> listed(const std::string& text) {
    std::vector<T> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(T(std::stod(item)));
    return values;
}

std::string W(const std::string& name) { return "dit." + name + ".weight"; }
std::string Bias(const std::string& name) { return "dit." + name + ".bias"; }
// "dit.block<l>.<corriente>.<parte>"
std::string part(uint32_t block, const char* stream, const char* name) {
    return "block" + std::to_string(block) + "." + stream + "." + name;
}

// Las corrientes: el texto delante en la secuencia conjunta, como joint_query en diffusers.
constexpr const char* kStreams[2] = {"txt", "img"};

}  // namespace

void QImage2512Dit::view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const {
    TensorInfo* whole = engine.tensors().get(base);
    const size_t row_bytes = whole->size_bytes / whole->shape[0];
    TensorInfo piece;
    piece.ptr = static_cast<char*>(whole->ptr) + row0 * row_bytes;
    piece.shape = {rows, whole->shape[1]};
    piece.dtype = whole->dtype;
    piece.size_bytes = rows * row_bytes;
    piece.owns_memory = false;
    engine.tensors().register_tensor(name, piece);
}

// Tabla de RoPE [filas, head_dim] (cos y sin) de la secuencia conjunta: por eje de `dim` canales,
// frecuencias θ^(−2j/dim) y cada ángulo repetido en el par (2j, 2j+1), como rope_params de diffusers.
void QImage2512Dit::rope_table(Engine& engine, const std::vector<std::array<int, 3>>& positions) const {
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
    tensors.allocate_and_register("_q25d.rope_cos", {uint32_t(rows), head_dim_}, dtype::FP32());
    tensors.allocate_and_register("_q25d.rope_sin", {uint32_t(rows), head_dim_}, dtype::FP32());
    need(cudaMemcpy(tensors.get("_q25d.rope_cos")->ptr, cos_table.data(), cos_table.size() * 4, cudaMemcpyHostToDevice), "rope");
    need(cudaMemcpy(tensors.get("_q25d.rope_sin")->ptr, sin_table.data(), sin_table.size() * 4, cudaMemcpyHostToDevice), "rope");
}

uint64_t QImage2512Dit::working_bytes(const ModelConfig& config, uint32_t text, uint32_t grid_h, uint32_t grid_w) {
    const uint64_t hd = uint64_t(config.get<int64_t>("dit_head_dim", 0));
    const uint64_t D = uint64_t(config.get<int64_t>("dit_heads", 0)) * hd;
    const uint64_t F = uint64_t(config.get<int64_t>("dit_mlp_hidden", 0)), C = uint64_t(config.get<int64_t>("dit_in_channels", 0));
    const uint64_t X = uint64_t(config.get<int64_t>("dit_context_dim", 0));
    const uint64_t N = uint64_t(grid_h) * grid_w, T = text, M = T + N;
    // h y o FP32; n, q, k, v, attn FP16; la capa oculta de la MLP en FP32 y en FP16, con su escala
    // por fila; el contexto normalizado y tras txt_in; latentes y velocidad; RoPE.
    return 2 * M * D * 4 + 5 * M * D * 2 + M * F * (4 + 2) + M * 4 + T * X * 2 + T * D * 2 + N * C * (4 + 2 + 2) + 2 * M * hd * 4;
}

void QImage2512Dit::prepare(Engine& engine, const ModelConfig& config, uint32_t text, uint32_t grid_h, uint32_t grid_w) {
    if (config.get<std::string>("image_family", "") != "qimage2512") throw std::runtime_error("el HNF no es de Qwen-Image-2512");
    layers_ = uint32_t(config.get<int64_t>("dit_layers", 0));
    heads_ = uint32_t(config.get<int64_t>("dit_heads", 0));
    head_dim_ = uint32_t(config.get<int64_t>("dit_head_dim", 0));
    mlp_ = uint32_t(config.get<int64_t>("dit_mlp_hidden", 0));
    channels_ = uint32_t(config.get<int64_t>("dit_in_channels", 0));
    const uint32_t patch = uint32_t(config.get<int64_t>("dit_patch", 0));
    out_ = patch * patch * uint32_t(config.get<int64_t>("dit_out_channels", 0));
    context_ = uint32_t(config.get<int64_t>("dit_context_dim", 0));
    eps_ = float(config.get<double>("dit_norm_eps", 1e-6));
    theta_ = config.get<double>("dit_rope_theta", 10000.0);
    axes_ = listed<uint32_t>(config.get<std::string>("dit_rope_axes", ""));
    width_ = heads_ * head_dim_;
    text_ = text;
    image_ = grid_h * grid_w;
    steps_ = uint32_t(sigmas(config).size() - 1);
    uint32_t rope_width = 0;
    for (uint32_t a : axes_) rope_width += a;
    if (!layers_ || !width_ || !mlp_ || !channels_ || out_ != channels_ || !context_ || !text_ || !image_ || axes_.size() != 3 ||
        rope_width != head_dim_)
        throw std::runtime_error("la configuración del DiT de Qwen-Image-2512 está incompleta");
    auto& tensors = engine.tensors();
    // Las tablas pueden venir con o sin «.weight» en el nombre.
    table_suffix_ = tensors.exists(W(part(0, "img", "mod"))) ? ".weight" : "";
    // Las tablas de modulación tienen una fila por paso; los sesgos van en FP16 (ADD_BIAS).
    for (const std::string& name : {table(part(0, "img", "mod")), table(part(0, "txt", "mod")), table("norm_out.mod")}) {
        TensorInfo* t = tensors.get(name);
        if (!t || t->dtype != dtype::FP16() || t->shape.size() != 2 || t->shape[0] < steps_)
            throw std::runtime_error("falta " + name + " en FP16 con una fila por paso");
    }
    for (const std::string& name : {Bias("img_in"), Bias(part(0, "img", "q")), Bias("proj_out")}) {
        TensorInfo* t = tensors.get(name);
        if (!t || t->dtype != dtype::FP16()) throw std::runtime_error("falta " + name + " en FP16");
    }
    const uint32_t D = width_, F = mlp_, T = text_, N = image_, M = T + N;
    const auto make = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        tensors.allocate_and_register(name, shape, type);
    };
    make("_q25d.h", {M, D}, dtype::FP32());
    for (const char* base : {"_q25d.n", "_q25d.q", "_q25d.k", "_q25d.v", "_q25d.attn"}) make(base, {M, D}, dtype::FP16());
    // La salida de o y de mlp_down, en FP32: pasa del rango de FP16 (llega a 1e8 antes de la puerta).
    make("_q25d.o", {M, D}, dtype::FP32());
    make("_q25d.up", {M, F}, dtype::FP16());
    // La capa oculta de la MLP pasa de FP16 (5e4 y más en la corriente de texto): sale de mlp_up en
    // FP32 y vuelve a FP16 bajada por fila con una potencia de 2 (uscale), que mlp_down deshace. v,
    // con una sola escala para las dos corrientes (vscale), porque la atención las mezcla.
    make("_q25d.up32", {M, F}, dtype::FP32());
    make("_q25d.uscale", {M, 1}, dtype::FP32());
    make("_q25d.vscale", {1, 1}, dtype::FP32());
    for (const char* base : {"_q25d.h", "_q25d.n", "_q25d.q", "_q25d.k", "_q25d.v", "_q25d.attn", "_q25d.o", "_q25d.up", "_q25d.up32",
                             "_q25d.uscale"}) {
        view(engine, std::string(base) + "_txt", base, 0, T);
        view(engine, std::string(base) + "_img", base, T, N);
    }
    make("_q25d.ctx_n", {T, context_}, dtype::FP16());
    make("_q25d.ctx", {T, D}, dtype::FP16());
    make("_q25d.lat32", {N, channels_}, dtype::FP32());
    make("_q25d.lat16", {N, channels_}, dtype::FP16());
    make(kVelocity, {N, channels_}, dtype::FP16());

    std::vector<std::array<int, 3>> positions;
    const int start = int(std::max(grid_h / 2, grid_w / 2));
    for (uint32_t i = 0; i < T; ++i) positions.push_back({start + int(i), start + int(i), start + int(i)});
    const int h0 = -int(grid_h - grid_h / 2), w0 = -int(grid_w - grid_w / 2);
    for (uint32_t y = 0; y < grid_h; ++y)
        for (uint32_t x = 0; x < grid_w; ++x) positions.push_back({0, h0 + int(y), w0 + int(x)});
    rope_table(engine, positions);
}

void QImage2512Dit::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_q25d.", 0) == 0) engine.tensors().remove(name);
    }
    image_ = text_ = 0;
}

void QImage2512Dit::set_prompt(Engine& engine, const std::string& prompt_embeds) {
    TensorInfo* prompt = engine.tensors().get(prompt_embeds);
    if (!prompt || prompt->shape.size() != 2 || prompt->shape[0] < text_ || prompt->shape[1] != context_)
        throw std::runtime_error("el contexto del prompt no tiene la forma que espera el DiT");
    view(engine, "_q25d.prompt", prompt_embeds, 0, text_);
    // txt_in: RMSNorm (peso tal cual) y lineal con sesgo.
    CommandBuffer cb;
    cb.add_op(op::RMSNORM(), "_q25d.ctx_n").in({"_q25d.prompt", W("txt_norm")}).set("eps", eps_);
    cb.add_matmul("_q25d.ctx", "_q25d.ctx_n", W("txt_in"));
    cb.add_bias("_q25d.ctx", "_q25d.ctx", Bias("txt_in"));
    engine.execute(cb);
    engine.sync();
    engine.tensors().remove("_q25d.prompt");
}

void QImage2512Dit::set_latents(Engine& engine, const std::vector<float>& latents) {
    if (latents.size() != size_t(image_) * channels_) throw std::runtime_error("latentes de otro tamaño");
    std::vector<half> low(latents.size());
    for (size_t i = 0; i < latents.size(); ++i) low[i] = __float2half(latents[i]);
    need(cudaMemcpy(engine.tensors().get("_q25d.lat32")->ptr, latents.data(), latents.size() * 4, cudaMemcpyHostToDevice), "latentes");
    need(cudaMemcpy(engine.tensors().get("_q25d.lat16")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice), "latentes");
}

std::vector<float> QImage2512Dit::latents(Engine& engine) const {
    std::vector<float> out(size_t(image_) * channels_);
    engine.sync();
    need(cudaMemcpy(out.data(), engine.tensors().get("_q25d.lat32")->ptr, out.size() * 4, cudaMemcpyDeviceToHost), "latentes");
    return out;
}

CommandBuffer QImage2512Dit::block(uint32_t index, uint32_t step) const {
    const uint32_t D = width_, T = text_, N = image_, M = T + N;
    const bool last = index + 1 == layers_;
    // Las columnas de la fila `step` de la tabla, en unidades del ancho.
    const uint32_t at = 6 * step;
    CommandBuffer cb;
    for (uint32_t s = 0; s < 2; ++s) {
        const std::string x = std::string("_") + kStreams[s];   // "_txt" / "_img"
        const std::string mod = table(part(index, kStreams[s], "mod"));
        cb.add_op(op_id("flux2_ln_mod"), "_q25d.n" + x).in({"_q25d.h" + x, mod})
            .set("width", D).set("shift_at", at).set("scale_at", at + 1).set("eps", eps_);
        // q, k y v salen de la GEMM en FP32 (k llega a infinito en FP16 en algún bloque) por el búfer
        // de o, libre hasta la atención; el sesgo, la RMSNorm por cabeza y el RoPE de q y k se hacen
        // en FP32 y solo entonces pasan a FP16. v se queda en o hasta saber su escala.
        for (const char* name : {"q", "k", "v"}) {
            const std::string p = part(index, kStreams[s], name);
            cb.add_op(op_id("flux2_matmul_f32"), "_q25d.o" + x).in({"_q25d.n" + x, W(p)});
            if (name[0] == 'v') continue;
            cb.add_op(op_id("flux2_head_prep_f32"), "_q25d." + std::string(name) + x)
                .in({"_q25d.o" + x, Bias(p), W(p + "_norm"), "_q25d.rope_cos", "_q25d.rope_sin"})
                .set("heads", heads_).set("head_dim", head_dim_).set("row0", s == 0 ? uint32_t(0) : T).set("eps", eps_);
        }
    }
    // v llega a 4e4 en algún bloque: una escala para las dos corrientes (la atención las mezcla), que
    // la suma de o deshace (la atención y o son lineales en v).
    for (uint32_t s = 0; s < 2; ++s) {
        const std::string x = std::string("_") + kStreams[s];
        cb.add_op(op_id("flux2_abs_max_scale"), "_q25d.vscale").in({"_q25d.o" + x, Bias(part(index, kStreams[s], "v"))})
            .set("reset", uint32_t(s == 0)).set("finalize", uint32_t(s == 1));
    }
    for (uint32_t s = 0; s < 2; ++s) {
        const std::string x = std::string("_") + kStreams[s];
        cb.add_op(op_id("flux2_head_prep_f32"), "_q25d.v" + x).in({"_q25d.o" + x, Bias(part(index, kStreams[s], "v"))})
            .set("heads", heads_).set("head_dim", head_dim_).set("eps", eps_).set("scale", std::string("_q25d.vscale"));
    }
    cb.add_op(op_id("attention_prefill_cached"), "_q25d.attn").in({"_q25d.q", "_q25d.k", "_q25d.v"})
        .set("num_heads", heads_).set("num_kv_heads", heads_).set("head_dim", head_dim_)
        .set("scale", 1.0f / std::sqrt(float(head_dim_))).set("seq_len", M).set("past_len", uint32_t(0)).set("max_seq_len", M)
        .set("bidir_begin", uint32_t(0)).set("bidir_end", M).set("flash", uint32_t(1));
    for (uint32_t s = last ? 1 : 0; s < 2; ++s) {
        const std::string x = std::string("_") + kStreams[s];
        const std::string mod = table(part(index, kStreams[s], "mod"));
        // Proyección con salida FP32 y, en la suma con puerta, su sesgo y la escala con que se bajó
        // su entrada (stride 0: una para todo; 1: una por fila).
        const auto project = [&](const std::string& in, const char* name, uint32_t gate_at, const std::string& scale, uint32_t stride) {
            const std::string p = part(index, kStreams[s], name);
            cb.add_op(op_id("flux2_matmul_f32"), "_q25d.o" + x).in({in, W(p)});
            cb.add_op(op_id("flux2_gated_add_bias"), "_q25d.h" + x).in({mod, "_q25d.o" + x, Bias(p)}).set("width", D)
                .set("gate_at", gate_at).set("scale", scale).set("scale_stride", stride);
        };
        project("_q25d.attn" + x, "o", at + 2, "_q25d.vscale", 0);
        cb.add_op(op_id("flux2_ln_mod"), "_q25d.n" + x).in({"_q25d.h" + x, mod})
            .set("width", D).set("shift_at", at + 3).set("scale_at", at + 4).set("eps", eps_);
        const std::string up = part(index, kStreams[s], "mlp_up");
        cb.add_op(op_id("flux2_matmul_f32"), "_q25d.up32" + x).in({"_q25d.n" + x, W(up)});
        cb.add_op(op_id("flux2_gelu_scale_f32"), "_q25d.up" + x).in({"_q25d.up32" + x, Bias(up)})
            .set("scale", "_q25d.uscale" + x);
        project("_q25d.up" + x, "mlp_down", at + 5, "_q25d.uscale" + x, 1);
    }
    return cb;
}

std::vector<CommandBuffer> QImage2512Dit::step(uint32_t index) const {
    if (index >= steps_) throw std::runtime_error("paso fuera de las tablas de modulación");
    std::vector<CommandBuffer> out;
    CommandBuffer in;
    in.add_matmul("_q25d.n_img", "_q25d.lat16", W("img_in"));
    in.add_bias("_q25d.n_img", "_q25d.n_img", Bias("img_in"));
    in.add_op(op_id("flux2_to_f32"), "_q25d.h_img").in({"_q25d.n_img"});
    in.add_op(op_id("flux2_to_f32"), "_q25d.h_txt").in({"_q25d.ctx"});
    out.push_back(std::move(in));
    for (uint32_t l = 0; l < layers_; ++l) out.push_back(block(l, index));
    // Salida: LayerNorm · (1 + escala) + desplazamiento con la tabla de norm_out, y proj_out.
    CommandBuffer tail;
    tail.add_op(op_id("flux2_ln_mod"), "_q25d.n_img").in({"_q25d.h_img", table("norm_out.mod")})
        .set("width", width_).set("scale_at", 2 * index).set("shift_at", 2 * index + 1).set("eps", eps_);
    tail.add_matmul(kVelocity, "_q25d.n_img", W("proj_out"));
    tail.add_bias(kVelocity, kVelocity, Bias("proj_out"));
    out.push_back(std::move(tail));
    return out;
}

void QImage2512Dit::run_step(Engine& engine, const std::vector<CommandBuffer>& commands) {
    for (size_t i = 0; i < commands.size(); ++i) {
        // [entrada, bloque 0 … bloque L−1, salida]
        if (streamer_ && i >= 1 && i <= layers_) streamer_->run(i - 1, commands[i]);
        else engine.execute(commands[i]);
    }
}

std::vector<std::string> QImage2512Dit::block_prefixes(const ModelConfig& config) {
    std::vector<std::string> out;
    for (int64_t l = 0; l < config.get<int64_t>("dit_layers", 0); ++l) out.push_back("dit.block" + std::to_string(l) + ".");
    return out;
}

CommandBuffer QImage2512Dit::euler(float dt) const {
    CommandBuffer cb;
    cb.add_op(op_id("flux2_euler"), "_q25d.lat32").in({kVelocity}).set("latents16", std::string("_q25d.lat16")).set("dt", dt);
    return cb;
}

std::vector<float> QImage2512Dit::sigmas(const ModelConfig& config) {
    std::vector<float> out = listed<float>(config.get<std::string>("image_sigmas", ""));
    if (out.empty()) throw std::runtime_error("el HNF no trae image_sigmas");
    out.push_back(0.0f);
    return out;
}

}  // namespace helios
