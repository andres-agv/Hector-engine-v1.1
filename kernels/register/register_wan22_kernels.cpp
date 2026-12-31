// kernels/register/register_wan22_kernels.cpp
// Registro de las ops de Wan 2.2 (transformer de difusión y codificador UMT5).

#include "register_common.hpp"
#include "kernels_wan22.hpp"
#include "optype.hpp"
#include <stdexcept>

namespace helios {
namespace kernels {

// Las filas salen del tamaño de los tensores (vistas de los búferes); el ancho, del peso.
void register_wan22_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };
    const auto f32 = [](TensorInfo* t) { return static_cast<float*>(t->ptr); };
    const auto need = [](std::initializer_list<const TensorInfo*> ts, const char* what) {
        for (const TensorInfo* t : ts) if (!t) throw std::runtime_error(std::string(what) + ": falta un tensor");
    };
    const auto typed = [](const TensorInfo* t, DTypeID type, const char* what) {
        if (t->dtype != type) throw std::runtime_error(std::string(what) + ": tipo inesperado: " + dtype_name(t->dtype));
    };
    engine.register_kernel(id("wan_rmsnorm_f32"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        need({x, w, out}, "WAN_RMSNORM_F32");
        typed(x, dtype::FP32(), "WAN_RMSNORM_F32"); typed(w, dtype::FP16(), "WAN_RMSNORM_F32");
        const int width = int(w->numel());
        launch_wan_rmsnorm_f32(f32(x), as_fp16_const(w), as_fp16(out), int(x->numel() / width), width, cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("wan_qk_norm"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* bias = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* cos = ctx.in(2); TensorInfo* sin = ctx.in(3); TensorInfo* x = ctx.output;
        need({x, bias, w}, "WAN_QK_NORM");
        typed(bias, dtype::FP16(), "WAN_QK_NORM"); typed(w, dtype::FP16(), "WAN_QK_NORM");
        if (cos) need({sin}, "WAN_QK_NORM");
        const int width = int(w->numel());
        launch_wan_qk_norm(as_fp16(x), as_fp16_const(bias), as_fp16_const(w), cos ? f32(cos) : nullptr, cos ? f32(sin) : nullptr,
                           int(x->numel() / width), width, int(cmd.get<uint32_t>("head_dim", 0)), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("wan_ln_affine"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* bias = ctx.in(2); TensorInfo* out = ctx.output;
        need({x, w, bias, out}, "WAN_LN_AFFINE");
        typed(x, dtype::FP32(), "WAN_LN_AFFINE"); typed(w, dtype::FP16(), "WAN_LN_AFFINE");
        const int width = int(w->numel());
        launch_wan_ln_affine(f32(x), as_fp16_const(w), as_fp16_const(bias), as_fp16(out), int(x->numel() / width), width,
                             cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("wan_gelu_bias"), [=](ExecContext& ctx, const Command&) {
        TensorInfo* bias = ctx.in(0); TensorInfo* x = ctx.output;
        need({x, bias}, "WAN_GELU_BIAS");
        typed(x, dtype::FP16(), "WAN_GELU_BIAS"); typed(bias, dtype::FP16(), "WAN_GELU_BIAS");
        launch_wan_gelu_bias(as_fp16(x), as_fp16_const(bias), x->numel(), int(bias->numel()), ctx.stream);
    });
    // Entradas: y y, opcional, el sesgo. "scale": el tensor con la escala de cada fila.
    engine.register_kernel(id("wan_add"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* y = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* h = ctx.output;
        need({y, h}, "WAN_ADD");
        typed(h, dtype::FP32(), "WAN_ADD");
        TensorInfo* scale = cmd.has("scale") ? ctx.registry->get(cmd.get<std::string>("scale", "")) : nullptr;
        if (cmd.has("scale")) need({scale}, "WAN_ADD");
        const bool wide = y->dtype == dtype::FP32();
        if (y->numel() != h->numel()) throw std::runtime_error("WAN_ADD: tamaños distintos");
        launch_wan_add(f32(h), wide ? nullptr : as_fp16_const(y), wide ? f32(y) : nullptr, scale ? f32(scale) : nullptr,
                       bias ? as_fp16_const(bias) : nullptr, h->numel(), int(cmd.get<uint32_t>("width", 0)), ctx.stream);
    });
    engine.register_kernel(id("wan_geglu_scale"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* gate = ctx.in(0); TensorInfo* up = ctx.in(1); TensorInfo* out = ctx.output;
        TensorInfo* scale = ctx.registry->get(cmd.get<std::string>("scale", ""));
        need({gate, up, out, scale}, "WAN_GEGLU_SCALE");
        const int width = int(cmd.get<uint32_t>("width", 0));
        launch_wan_geglu_scale(f32(gate), f32(up), as_fp16(out), f32(scale), int(gate->numel() / width), width, ctx.stream);
    });
    engine.register_kernel(id("wan_text_attention"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2); TensorInfo* buckets = ctx.in(3); TensorInfo* bias = ctx.in(4);
        need({q, k, v, buckets, bias, ctx.output}, "WAN_TEXT_ATTENTION");
        typed(bias, dtype::FP16(), "WAN_TEXT_ATTENTION");
        const int heads = int(cmd.get<uint32_t>("heads", 0)), head_dim = int(cmd.get<uint32_t>("head_dim", 0));
        launch_wan_text_attention(as_fp16_const(q), as_fp16_const(k), as_fp16_const(v), static_cast<const uint8_t*>(buckets->ptr),
                                  as_fp16_const(bias), as_fp16(ctx.output), int(q->numel() / (size_t(heads) * head_dim)), heads, head_dim, ctx.stream);
    });
    engine.register_kernel(id("wan_cross_attention"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2);
        need({q, k, v, ctx.output}, "WAN_CROSS_ATTENTION");
        const int heads = int(cmd.get<uint32_t>("heads", 0)), head_dim = int(cmd.get<uint32_t>("head_dim", 0));
        const size_t width = size_t(heads) * head_dim;
        if (!launch_attention_cross_flash_fp16(as_fp16_const(q), as_fp16_const(k), as_fp16_const(v), as_fp16(ctx.output), int(q->numel() / width),
                                               int(k->numel() / width), heads, head_dim, cmd.get<float>("scale", 1.0f), ctx.stream, cmd.get<uint32_t>("fp16_sums", 0) != 0))
            throw std::runtime_error("WAN_CROSS_ATTENTION: esta GPU no puede");
    });
    // y += factor · up·(down·x), con down [rango, K] y up [N, rango] (wan22_lora.hpp).
    engine.register_kernel(id("wan_lora"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* down = ctx.in(1); TensorInfo* up = ctx.in(2); TensorInfo* y = ctx.output;
        TensorInfo* mid = ctx.registry->get(cmd.get<std::string>("mid", ""));
        need({x, down, up, y, mid}, "WAN_LORA");
        for (const TensorInfo* t : {x, down, up, y, mid}) typed(t, dtype::FP16(), "WAN_LORA");
        const size_t rank = down->shape[0], K = down->shape[1], N = up->shape[0], M = x->numel() / K;
        if (up->shape[1] != rank || y->numel() != M * N || mid->numel() < M * rank) throw std::runtime_error("WAN_LORA: las formas no cuadran");
        launch_matmul_fp16_cublas_scaled(as_fp16_const(x), as_fp16_const(down), as_fp16(mid), int(M), int(K), int(rank), 1.0f, ctx.stream);
        launch_matmul_fp16_cublas_scaled(as_fp16_const(mid), as_fp16_const(up), as_fp16(y), int(M), int(rank), int(N),
                                         cmd.get<float>("factor", 0.0f), ctx.stream, true);
    });
    // Imagen a vídeo: los latentes, en las primeras columnas de la entrada; las demás no cambian en todo el vídeo.
    engine.register_kernel(id("wan_put_columns"), [=](ExecContext& ctx, const Command&) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        need({x, out}, "WAN_PUT_COLUMNS");
        if (x->dtype != out->dtype || x->shape.size() != 2 || out->shape.size() != 2 || x->shape[0] != out->shape[0] || x->shape[1] > out->shape[1])
            throw std::runtime_error("WAN_PUT_COLUMNS: las formas no cuadran");
        const size_t from = x->size_bytes / x->shape[0], to = out->size_bytes / out->shape[0];
        if (cudaMemcpy2DAsync(out->ptr, to, x->ptr, from, from, x->shape[0], cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess)
            throw std::runtime_error("WAN_PUT_COLUMNS: falla la copia");
    });
    engine.register_kernel(id("wan_euler"), [=](ExecContext& ctx, const Command& cmd) {
        TensorInfo* velocity = ctx.in(0); TensorInfo* latents = ctx.output;
        TensorInfo* latents16 = ctx.registry->get(cmd.get<std::string>("latents16", ""));
        need({velocity, latents, latents16}, "WAN_EULER");
        launch_wan_euler(f32(latents), as_fp16(latents16), as_fp16_const(velocity), cmd.get<float>("dt", 0.0f), latents->numel(),
                         int(cmd.get<uint32_t>("channels", 0)), int(cmd.get<uint32_t>("patch", 0)), ctx.stream);
    });
}

}  // namespace kernels
}  // namespace helios
