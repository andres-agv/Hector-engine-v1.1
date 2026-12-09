// kernels/register_inkling2_kernels.cpp
// Registro de las ops de Inkling 2 (kernels/inkling2.cu, src/inkling2_model.cpp). Las filas
// (`rows`) las dice el comando: los búferes van dimensionados para el paso más largo.

#include "register_common.hpp"
#include "kernels_inkling2.hpp"
#include "optype.hpp"

#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

bool is_half(const TensorInfo* t, const char* what) {
    if (t->dtype == dtype::FP16()) return true;
    if (t->dtype == dtype::FP32()) return false;
    throw std::runtime_error(std::string(what) + ": se espera FP16 o FP32");
}

float* as_f32(TensorInfo* t, const char* what) {
    if (!t || t->dtype != dtype::FP32()) throw std::runtime_error(std::string(what) + ": se espera FP32");
    return static_cast<float*>(t->ptr);
}

int rows_of(const Command& cmd) { return static_cast<int>(cmd.get<uint32_t>("rows", 0)); }

}  // namespace

void register_inkling2_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };

    // x [, peso] → salida; eps.
    engine.register_kernel(id("ink_rmsnorm"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        if (!x || !out) throw std::runtime_error("INK_RMSNORM: faltan tensores");
        const int width = static_cast<int>(x->shape.back());
        launch_inkling_rmsnorm(x->ptr, is_half(x, "INK_RMSNORM"), w ? as_fp16_const(w) : nullptr, out->ptr,
                               is_half(out, "INK_RMSNORM"), rows_of(cmd), width, cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    // consultas, actual, estados... → salida; `query_row` elige la fila de las consultas.
    engine.register_kernel(id("ink_block_res"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* query = ctx.in(0); TensorInfo* current = ctx.in(1); TensorInfo* out = ctx.output;
        if (!query || !current || !out) throw std::runtime_error("INK_BLOCK_RES: faltan tensores");
        const int width = static_cast<int>(current->shape.back());
        // `first_row`: las filas de entrada empiezan ahí (la cabeza solo mira el último token).
        const size_t first = size_t(cmd.get<uint32_t>("first_row", 0)) * width;
        InklingStates states;
        for (size_t i = 2; i < ctx.num_inputs(); ++i) {
            if (states.count == kInklingMaxStates) throw std::runtime_error("INK_BLOCK_RES: demasiados estados");
            states.ptr[states.count++] = as_f32(ctx.in(i), "INK_BLOCK_RES") + first;
        }
        const float* q = as_f32(query, "INK_BLOCK_RES") + size_t(cmd.get<uint32_t>("query_row", 0)) * width;
        launch_inkling_block_res(states, as_f32(current, "INK_BLOCK_RES") + first, q, as_f32(out, "INK_BLOCK_RES"), rows_of(cmd),
                                 width, cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    // x, pesos, estado [, tomas del token] → salida.
    engine.register_kernel(id("ink_conv"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* state = ctx.in(2); TensorInfo* dyn = ctx.in(3);
        TensorInfo* out = ctx.output;
        if (!x || !w || !state || !out) throw std::runtime_error("INK_CONV: faltan tensores");
        const int channels = static_cast<int>(x->shape.back());
        launch_inkling_conv(as_fp16_const(x), as_fp16_const(w), dyn ? as_fp16_const(dyn) : nullptr, as_f32(state, "INK_CONV"),
                            out->ptr, is_half(out, "INK_CONV"), rows_of(cmd), channels,
                            static_cast<int>(cmd.get<uint32_t>("kernel", 4)), static_cast<int>(cmd.get<uint32_t>("heads", 1)),
                            ctx.stream);
    });
    // x [, escala] → salida, desde la fila `out_row` de la salida (la caché K/V).
    engine.register_kernel(id("ink_head_norm"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* scale = ctx.in(1); TensorInfo* out = ctx.output;
        if (!x || !out) throw std::runtime_error("INK_HEAD_NORM: faltan tensores");
        const int heads = static_cast<int>(cmd.get<uint32_t>("heads", 0)), dim = static_cast<int>(cmd.get<uint32_t>("dim", 0));
        const bool out_half = is_half(out, "INK_HEAD_NORM");
        const size_t offset = size_t(cmd.get<uint32_t>("out_row", 0)) * heads * dim * (out_half ? 2 : 4);
        if ((size_t(cmd.get<uint32_t>("out_row", 0)) + rows_of(cmd)) * heads * dim > out->numel()) {
            throw std::runtime_error("INK_HEAD_NORM: la salida no cabe");
        }
        launch_inkling_head_norm(x->ptr, is_half(x, "INK_HEAD_NORM"), scale ? as_fp16_const(scale) : nullptr,
                                 static_cast<char*>(out->ptr) + offset, out_half, rows_of(cmd), heads, dim,
                                 static_cast<int>(cmd.get<uint32_t>("mode", 0)), cmd.get<float>("clip", 0.0f),
                                 cmd.get<float>("eps", 1e-6f), static_cast<int>(cmd.get<uint32_t>("position", 0)),
                                 cmd.get<float>("floor", 1.0f), cmd.get<float>("alpha", 0.0f), ctx.stream);
    });
    // q, k, v, rel, tabla, sumidero → salida.
    engine.register_kernel(id("ink_attention"), [](ExecContext& ctx, const Command& cmd) {
        for (size_t i = 0; i < 6; ++i) if (!ctx.in(i)) throw std::runtime_error("INK_ATTENTION: faltan tensores");
        TensorInfo* table = ctx.in(4);
        launch_inkling_attention(as_fp16_const(ctx.in(0)), as_fp16_const(ctx.in(1)), as_fp16_const(ctx.in(2)),
                                 as_f32(ctx.in(3), "INK_ATTENTION"), as_fp16_const(table), as_fp16_const(ctx.in(5)),
                                 as_fp16(ctx.output), rows_of(cmd), static_cast<int>(cmd.get<uint32_t>("heads", 0)),
                                 static_cast<int>(cmd.get<uint32_t>("kv_heads", 0)), static_cast<int>(cmd.get<uint32_t>("dim", 0)),
                                 static_cast<int>(table->shape[0]), static_cast<int>(table->shape[1]),
                                 static_cast<int>(cmd.get<uint32_t>("position", 0)), static_cast<int>(cmd.get<uint32_t>("window", 0)),
                                 ctx.stream);
    });
    engine.register_kernel(id("ink_gate_input"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* h = ctx.in(0); TensorInfo* m = ctx.in(1);
        if (!h || !m || !ctx.output) throw std::runtime_error("INK_GATE_INPUT: faltan tensores");
        launch_inkling_gate_input(as_f32(h, "INK_GATE_INPUT"), as_f32(m, "INK_GATE_INPUT"), as_fp16(ctx.output), rows_of(cmd),
                                  static_cast<int>(h->shape.back()), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("ink_gate_mix"), [](ExecContext& ctx, const Command& cmd) {
        for (size_t i = 0; i < 4; ++i) if (!ctx.in(i)) throw std::runtime_error("INK_GATE_MIX: faltan tensores");
        const size_t count = size_t(rows_of(cmd)) * ctx.in(0)->shape.back();
        launch_inkling_gate_mix(as_f32(ctx.in(0), "INK_GATE_MIX"), as_f32(ctx.in(1), "INK_GATE_MIX"), as_fp16_const(ctx.in(2)),
                                as_fp16_const(ctx.in(3)), as_f32(ctx.output, "INK_GATE_MIX"), count, ctx.stream);
    });
    // logits, sesgo, pesos (se escriben) → índices.
    engine.register_kernel(id("ink_route"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* logits = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* weights = ctx.in(2);
        if (!logits || !bias || !weights || !ctx.output) throw std::runtime_error("INK_ROUTE: faltan tensores");
        launch_inkling_route(as_f32(logits, "INK_ROUTE"), as_f32(bias, "INK_ROUTE"), as_i32(ctx.output), as_f32(weights, "INK_ROUTE"),
                             rows_of(cmd), static_cast<int>(logits->shape.back()), static_cast<int>(cmd.get<uint32_t>("top_k", 0)),
                             cmd.get<float>("scale", 1.0f), ctx.stream);
    });
    // Copia de las filas del paso (los estados FP32; COPY es solo FP16).
    engine.register_kernel(id("ink_copy"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* src = ctx.in(0); TensorInfo* dst = ctx.output;
        if (!src || !dst || src->dtype != dst->dtype) throw std::runtime_error("INK_COPY: tensores que no cuadran");
        const size_t bytes = dtype_size(src->dtype, size_t(rows_of(cmd)) * src->shape.back());
        if (bytes > src->size_bytes || bytes > dst->size_bytes) throw std::runtime_error("INK_COPY: más filas que el tensor");
        if (cudaMemcpyAsync(dst->ptr, src->ptr, bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            throw std::runtime_error("INK_COPY: cudaMemcpyAsync");
        }
    });
    // filas FP16 [n, H] → salida FP32 a partir de `first_row` (una imagen sobre los embebidos).
    engine.register_kernel(id("ink_put_rows"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* src = ctx.in(0); TensorInfo* dst = ctx.output;
        if (!src || !dst || src->dtype != dtype::FP16() || dst->dtype != dtype::FP32() || src->shape.back() != dst->shape.back()) {
            throw std::runtime_error("INK_PUT_ROWS: tensores que no cuadran");
        }
        const size_t width = dst->shape.back(), rows = rows_of(cmd), first = cmd.get<uint32_t>("first_row", 0);
        if (rows * width > src->numel() || (first + rows) * width > dst->numel()) {
            throw std::runtime_error("INK_PUT_ROWS: más filas que el tensor");
        }
        launch_inkling_put_rows(as_fp16_const(src), static_cast<float*>(dst->ptr) + first * width, rows * width, ctx.stream);
    });
    engine.register_kernel(id("ink_add"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* a = ctx.in(0); TensorInfo* b = ctx.in(1);
        if (!a || !b || !ctx.output) throw std::runtime_error("INK_ADD: faltan tensores");
        const size_t count = size_t(rows_of(cmd)) * a->shape.back();
        launch_inkling_add(as_f32(a, "INK_ADD"), b->ptr, is_half(b, "INK_ADD"), as_f32(ctx.output, "INK_ADD"), count, ctx.stream);
    });
}

}  // namespace kernels
}  // namespace helios
