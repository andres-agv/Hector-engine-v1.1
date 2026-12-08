// kernels/register_flux2_kernels.cpp
// Registro de las ops del transformer de difusión de FLUX.2.

#include "register_common.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

namespace helios {
namespace kernels {

// FLUX.2 [klein]: las piezas del transformer de difusión (src/flux2_dit.cpp). Las filas salen de
// los tensores (vistas de los búferes del DiT); los anchos y desplazamientos, de los parámetros.
void register_flux2_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };
    const auto f32 = [](TensorInfo* t) { return static_cast<float*>(t->ptr); };
    const auto need = [](std::initializer_list<const TensorInfo*> ts, const char* what) {
        for (const TensorInfo* t : ts) if (!t) throw std::runtime_error(std::string(what) + ": missing tensors");
    };
    // Lineal con salida FP32: el peso se descuantiza a FP16 (o se usa tal cual) y cuBLAS acumula y
    // escribe en FP32.
    engine.register_kernel(id("flux2_matmul_f32"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        need({x, w, out}, "FLUX2_MATMUL_F32");
        if (out->dtype != dtype::FP32() || w->shape.size() != 2) throw std::runtime_error("FLUX2_MATMUL_F32: salida FP32 y peso [N, K]");
        const int N = int(w->shape[0]), K = int(w->shape[1]), M = int(x->numel() / K);
        const half* weight = nullptr;
        if (w->dtype == dtype::FP16()) {
            weight = as_fp16_const(w);
        } else {
            half* scratch = dit_weight_scratch(size_t(N) * K);
            const uint8_t* q = as_u8_const(w);
            if (w->dtype == dtype::HQ31G16()) launch_dequant_hq31_g16(q, scratch, K, N, ctx.stream);
            else if (w->dtype == dtype::HQ31()) launch_dequant_hq31(q, scratch, K, N, ctx.stream);
            else if (w->dtype == dtype::HQ44()) launch_dequant_hq44(q, scratch, K, N, ctx.stream);
            else if (w->dtype == dtype::HQ52()) launch_dequant_hq52(q, scratch, K, N, ctx.stream);
            else if (w->dtype == dtype::HQ8()) launch_dequant_hq8(q, scratch, K, N, ctx.stream);
            else if (const auto* format = dtype::hqs_v3(w->dtype)) launch_dequant_hqs_v3(q, scratch, K, N, format->bits, format->group, ctx.stream);
            else throw std::runtime_error(std::string("FLUX2_MATMUL_F32: formato sin descuantizar: ") + dtype_name(w->dtype));
            weight = scratch;
        }
        launch_dit_matmul_f32(as_fp16_const(x), weight, f32(out), M, K, N, ctx.stream);
    });
    engine.register_kernel(id("flux2_gated_add_bias"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* h = ctx.output; TensorInfo* mod = ctx.in(0); TensorInfo* y = ctx.in(1); TensorInfo* bias = ctx.in(2);
        need({h, mod, y, bias}, "FLUX2_GATED_ADD_BIAS");
        const int width = int(cmd.get<uint32_t>("width", 0));
        if (y->dtype != dtype::FP32() || y->numel() != h->numel()) throw std::runtime_error("FLUX2_GATED_ADD_BIAS: y FP32 del tamaño del residuo");
        // "scale": la escala con que se bajó lo que entró en la GEMM (por fila o una sola, "scale_stride").
        TensorInfo* scale = cmd.has("scale") ? ctx.registry->get(cmd.get<std::string>("scale", "")) : nullptr;
        if (cmd.has("scale") && (!scale || scale->dtype != dtype::FP32())) throw std::runtime_error("FLUX2_GATED_ADD_BIAS: falta la escala FP32");
        launch_flux2_gated_add_f32(f32(h), as_fp16_const(mod) + size_t(cmd.get<uint32_t>("gate_at", 0)) * width, f32(y),
                                   as_fp16_const(bias), scale ? f32(scale) : nullptr, int(cmd.get<uint32_t>("scale_stride", 0)),
                                   int(h->numel() / width), width, ctx.stream);
    });
    engine.register_kernel(id("flux2_gelu_scale_f32"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* out = ctx.output;
        TensorInfo* scale = ctx.registry->get(cmd.get<std::string>("scale", ""));
        need({in, bias, out, scale}, "FLUX2_GELU_SCALE_F32");
        const int width = int(bias->numel());
        if (in->dtype != dtype::FP32() || in->numel() != out->numel() || scale->numel() * width != in->numel())
            throw std::runtime_error("FLUX2_GELU_SCALE_F32: entrada FP32 [filas, ancho], salida igual y una escala por fila");
        launch_dit_gelu_scale_f32(f32(in), as_fp16_const(bias), as_fp16(out), f32(scale), int(in->numel() / width), width, ctx.stream);
    });
    engine.register_kernel(id("flux2_abs_max_scale"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* scale = ctx.output;
        need({x, bias, scale}, "FLUX2_ABS_MAX_SCALE");
        if (x->dtype != dtype::FP32() || scale->dtype != dtype::FP32()) throw std::runtime_error("FLUX2_ABS_MAX_SCALE: FP32");
        launch_dit_abs_max_scale(f32(x), as_fp16_const(bias), f32(scale), x->numel(), int(bias->numel()), cmd.get<uint32_t>("reset", 0) != 0,
                                 cmd.get<uint32_t>("finalize", 0) != 0, ctx.stream);
    });
    engine.register_kernel(id("flux2_head_prep_f32"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* out = ctx.output;
        need({in, bias, out}, "FLUX2_HEAD_PREP_F32");
        TensorInfo* norm = ctx.in(2); TensorInfo* cos = ctx.in(3); TensorInfo* sin = ctx.in(4);
        if (norm) need({cos, sin}, "FLUX2_HEAD_PREP_F32");
        const int heads = int(cmd.get<uint32_t>("heads", 0)), head_dim = int(cmd.get<uint32_t>("head_dim", 0));
        if (in->dtype != dtype::FP32() || in->numel() != out->numel() || bias->numel() != size_t(heads) * head_dim)
            throw std::runtime_error("FLUX2_HEAD_PREP_F32: entrada FP32 del tamaño de la salida y sesgo de heads·head_dim");
        // "scale": un float en la GPU que divide la salida (v).
        TensorInfo* scale = cmd.has("scale") ? ctx.registry->get(cmd.get<std::string>("scale", "")) : nullptr;
        if (cmd.has("scale") && (!scale || scale->dtype != dtype::FP32())) throw std::runtime_error("FLUX2_HEAD_PREP_F32: falta la escala FP32");
        launch_dit_head_prep_f32(f32(in), as_fp16_const(bias), as_fp16(out), norm ? as_fp16_const(norm) : nullptr,
                                 norm ? f32(cos) : nullptr, norm ? f32(sin) : nullptr, scale ? f32(scale) : nullptr,
                                 int(cmd.get<uint32_t>("row0", 0)),
                                 int(in->numel() / (size_t(heads) * head_dim)), heads, head_dim, cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("flux2_ln_mod"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* mod = ctx.in(1); TensorInfo* out = ctx.output;
        need({x, mod, out}, "FLUX2_LN_MOD");
        const int width = int(cmd.get<uint32_t>("width", 0));
        const half* m = as_fp16_const(mod);
        // "no_shift": solo escala (la norma de Qwen-Image-2.1).
        launch_flux2_ln_mod(f32(x), cmd.get<uint32_t>("no_shift", 0) ? nullptr : m + size_t(cmd.get<uint32_t>("shift_at", 0)) * width,
                            m + size_t(cmd.get<uint32_t>("scale_at", 0)) * width, as_fp16(out), int(x->numel() / width), width,
                            cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("flux2_gated_add"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* mod = ctx.in(0); TensorInfo* y = ctx.in(1); TensorInfo* h = ctx.output;
        need({mod, y, h}, "FLUX2_GATED_ADD");
        const int width = int(cmd.get<uint32_t>("width", 0));
        launch_flux2_gated_add(f32(h), as_fp16_const(mod) + size_t(cmd.get<uint32_t>("gate_at", 0)) * width, as_fp16_const(y),
                               int(h->numel() / width), width, ctx.stream, cmd.get<uint32_t>("tanh", 0) != 0);
    });
    engine.register_kernel(id("flux2_to_f32"), [f32, need](ExecContext& ctx, const Command&) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_TO_F32");
        launch_flux2_to_f32(as_fp16_const(in), f32(out), in->numel(), ctx.stream);
    });
    engine.register_kernel(id("flux2_swiglu"), [need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_SWIGLU");
        launch_flux2_swiglu(as_fp16_const(in) + cmd.get<uint32_t>("in_offset", 0), int(cmd.get<uint32_t>("in_stride", 0)),
                            as_fp16(out) + cmd.get<uint32_t>("out_offset", 0), int(cmd.get<uint32_t>("out_stride", 0)),
                            int(cmd.get<uint32_t>("rows", 0)), int(cmd.get<uint32_t>("half_width", 0)), ctx.stream);
    });
    engine.register_kernel(id("flux2_qk_prep"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2);
        TensorInfo* qn = ctx.in(3); TensorInfo* kn = ctx.in(4); TensorInfo* cos = ctx.in(5); TensorInfo* sin = ctx.in(6);
        TensorInfo* q_out = ctx.output;
        TensorInfo* k_out = ctx.registry->get(cmd.get<std::string>("k_out", ""));
        TensorInfo* v_out = ctx.registry->get(cmd.get<std::string>("v_out", ""));
        need({q, k, v, qn, kn, cos, sin, q_out, k_out, v_out}, "FLUX2_QK_PREP");
        launch_flux2_qk_prep(as_fp16_const(q) + cmd.get<uint32_t>("q_offset", 0), as_fp16_const(k) + cmd.get<uint32_t>("k_offset", 0),
                             as_fp16_const(v) + cmd.get<uint32_t>("v_offset", 0), int(cmd.get<uint32_t>("in_stride", 0)),
                             as_fp16(q_out), as_fp16(k_out), as_fp16(v_out), int(cmd.get<uint32_t>("out_stride", 0)),
                             as_fp16_const(qn), as_fp16_const(kn), f32(cos), f32(sin), int(cmd.get<uint32_t>("row0", 0)),
                             int(cmd.get<uint32_t>("rows", 0)), int(cmd.get<uint32_t>("heads", 0)),
                             int(cmd.get<uint32_t>("head_dim", 0)), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("flux2_copy_cols"), [need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in = ctx.in(0); TensorInfo* out = ctx.output;
        need({in, out}, "FLUX2_COPY_COLS");
        const size_t width = cmd.get<uint32_t>("width", 0), rows = cmd.get<uint32_t>("rows", 0);
        if (cudaMemcpy2DAsync(as_fp16(out) + cmd.get<uint32_t>("out_offset", 0), size_t(cmd.get<uint32_t>("out_stride", 0)) * 2,
                              as_fp16_const(in), width * 2, width * 2, rows, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess)
            throw std::runtime_error("FLUX2_COPY_COLS: cudaMemcpy2DAsync");
    });
    engine.register_kernel(id("flux2_euler"), [f32, need](ExecContext& ctx, const Command& cmd) {
        TensorInfo* velocity = ctx.in(0); TensorInfo* latents = ctx.output;
        TensorInfo* latents16 = ctx.registry->get(cmd.get<std::string>("latents16", ""));
        need({velocity, latents, latents16}, "FLUX2_EULER");
        launch_flux2_euler(f32(latents), as_fp16(latents16), as_fp16_const(velocity), cmd.get<float>("dt", 0.0f),
                           latents->numel(), ctx.stream);
    });
}

} // namespace kernels
} // namespace helios
