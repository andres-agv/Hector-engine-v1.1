// kernels/register/register_glimmer_kernels.cpp
// Registro de las ops de Muse Glimmer 1.5 (kernels/models/glimmer.cu, kernels/matmul/matmul_fq4.cu). Las filas salen
// de la forma: los búferes se ven con las del paso.

#include "register_common.hpp"
#include "kernels_glimmer.hpp"
#include "optype.hpp"
#include "kernels_attention.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string(what) + ": tensores que faltan o no cuadran");
}

}  // namespace

void register_glimmer_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };

    // x FP16 [filas, K] → la entrada INT8 de todas las matmul_fq4 que la comparten.
    engine.register_kernel(id("fq4_input"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        need(x && out && x->shape.size() == 2, "FQ4_INPUT");
        // `first_row`: solo las filas desde ahí (la cabeza mira las últimas).
        const uint32_t first = cmd.get<uint32_t>("first_row", 0);
        need(first < x->shape[0], "FQ4_INPUT");
        const int M = int(x->shape[0] - first), K = int(x->shape[1]);
        need(K % 256 == 0 && out->size_bytes >= fq4_input_bytes(M, K), "FQ4_INPUT");
        launch_quantize_fq4_input(as_fp16_const(x) + size_t(first) * K, out->ptr, M, K, ctx.stream);
    });
    // entrada de fq4_input, peso [N, K] → salida FP16 [filas, N].
    engine.register_kernel(id("matmul_fq4"), [](ExecContext& ctx, const Command&) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        need(x && w && out && w->dtype == dtype::FQ4G256() && w->shape.size() == 2 && out->shape.size() == 2, "MATMUL_FQ4");
        const int M = int(out->shape[0]), N = int(w->shape[0]), K = int(w->shape[1]);
        need(int(out->shape[1]) == N && x->size_bytes >= fq4_input_bytes(M, K), "MATMUL_FQ4");
        launch_matmul_fq4(x->ptr, as_u8_const(w), as_fp16(out), M, K, N, ctx.stream);
    });
    for (const bool add : {false, true}) {
        engine.register_kernel(id(add ? "glim_add_norm" : "glim_norm"), [add](ExecContext& ctx, const Command& cmd) {
            const char* what = add ? "GLIM_ADD_NORM" : "GLIM_NORM";
            TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
            // La norma de entrada vale también por trozos de la fila (q y k del borrador, por cabeza).
            need(x && w && out && x->shape == out->shape && (add ? w->numel() == x->shape.back() : x->shape.back() % w->numel() == 0), what);
            const TensorInfo* residual = add ? out : x;
            need(residual->dtype == dtype::FP32() || (!add && x->dtype == dtype::FP16()), what);
            const int width = int(w->numel()), rows = int(x->numel() / size_t(width));
            const float eps = cmd.get<float>("eps", 1e-5f), offset = cmd.get<float>("offset", 1.0f);
            if (add) launch_glimmer_add_norm(as_fp16_const(x), as_fp16_const(w), static_cast<float*>(out->ptr), rows, width, eps, offset, ctx.stream);
            else if (x->dtype == dtype::FP16()) launch_glimmer_norm(as_fp16_const(x), as_fp16_const(w), as_fp16(out), rows, width, eps, offset, ctx.stream);
            else launch_glimmer_norm(static_cast<const float*>(x->ptr), as_fp16_const(w), as_fp16(out), rows, width, eps, offset, ctx.stream);
        });
    }

    // {q [filas, cabezas·dim], K, V [1, puestos, cabezas_kv, dim], memoria de trabajo}: glimmer_attention.cu.
    engine.register_kernel(id("glim_attention"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2); TensorInfo* work = ctx.in(3); TensorInfo* out = ctx.output;
        need(q && k && v && work && out && k->shape.size() == 4 && k->dtype == v->dtype && q->shape == out->shape, "GLIM_ATTENTION");
        const int rows = int(q->shape[0]), slots = int(k->shape[1]), kv_heads = int(k->shape[2]), dim = int(k->shape[3]), heads = int(q->shape[1]) / dim;
        need(glimmer_few_rows_fits(rows, heads, kv_heads, dim) && work->size_bytes >= glimmer_few_rows_workspace_bytes(heads), "GLIM_ATTENTION");
        const auto run = [&](const auto* keys, const auto* values) {
            return launch_glimmer_few_rows(as_fp16_const(q), keys, values, as_fp16(out), work->ptr, rows, int(cmd.get<uint32_t>("past_len", 0)), heads, kv_heads,
                                           cmd.get<float>("scale", 1.0f), int(cmd.get<uint32_t>("window", 0)), slots, cmd.get<uint32_t>("full", 0) != 0, ctx.stream);
        };
        if (!(k->dtype == dtype::FP16() ? run(as_fp16_const(k), as_fp16_const(v)) : run(static_cast<const uint8_t*>(k->ptr), static_cast<const uint8_t*>(v->ptr))))
            throw std::runtime_error("GLIM_ATTENTION: esta GPU no puede");
    });

    // El borrador (src/glimmer/glimmer_draft.hpp).
    // residuo FP32 [filas, H] → columnas [slot·H, (slot+1)·H) de las capas capturadas [filas, n·H] FP16.
    engine.register_kernel(id("glim_capture"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        need(x && out && x->dtype == dtype::FP32() && out->dtype == dtype::FP16() && x->shape[0] == out->shape[0], "GLIM_CAPTURE");
        const uint32_t width = x->shape[1], slot = cmd.get<uint32_t>("slot", 0);
        need((slot + 1) * width <= out->shape[1], "GLIM_CAPTURE");
        launch_glimmer_capture(static_cast<const float*>(x->ptr), as_fp16(out) + size_t(slot) * width, int(x->shape[0]), int(width), int(out->shape[1]), ctx.stream);
    });
    engine.register_kernel(id("draft_widen"), [](ExecContext& ctx, const Command&) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        need(x && out && x->shape == out->shape && out->dtype == dtype::FP32(), "DRAFT_WIDEN");
        launch_draft_widen(as_fp16_const(x), static_cast<float*>(out->ptr), int(x->shape[0]), int(x->shape[1]), ctx.stream);
    });
    // x [T, H], coeficientes [T, 2·tomas·grupos] y base [2, tomas, H]; `side` 0 a la entrada y 1 a la salida. Con la salida
    // en FP32 se suma al residuo.
    engine.register_kernel(id("draft_conv"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* delta = ctx.in(1); TensorInfo* base = ctx.in(2); TensorInfo* out = ctx.output;
        need(x && delta && base && out && x->shape == out->shape && base->shape.size() == 3 && base->shape[0] == 2 && base->shape[2] == x->shape[1], "DRAFT_CONV");
        const uint32_t H = x->shape[1], taps = base->shape[1], group = cmd.get<uint32_t>("group", 16), side = cmd.get<uint32_t>("side", 0);
        need(side < 2 && H % group == 0 && delta->shape[1] == 2 * taps * (H / group) && x->ptr != out->ptr, "DRAFT_CONV");
        const bool add = out->dtype == dtype::FP32();
        launch_draft_conv(as_fp16_const(x), as_fp16_const(delta) + size_t(side) * taps * (H / group), as_fp16_const(base) + size_t(side) * taps * H,
                          add ? nullptr : as_fp16(out), add ? static_cast<float*>(out->ptr) : nullptr, int(x->shape[0]), int(H), int(taps),
                          int(group), int(delta->shape[1]), ctx.stream);
    });
    // Atención del bloque sin máscara: q ve las `keys` primeras posiciones de la K/V (el contexto y el propio bloque).
    engine.register_kernel(id("draft_attention"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* k = ctx.in(1); TensorInfo* v = ctx.in(2); TensorInfo* out = ctx.output;
        need(q && k && v && out && k->shape.size() == 4, "DRAFT_ATTENTION");
        const int rows = int(q->shape[0]), keys = int(cmd.get<uint32_t>("keys", 0)), slots = int(k->shape[1]), dim = int(k->shape[3]);
        need(keys >= rows && keys <= slots, "DRAFT_ATTENTION");
        if (!launch_attention_prefill_flash_fp16(as_fp16_const(q), as_fp16_const(k), as_fp16_const(v), as_fp16(out), rows, keys - rows,
                                                 int(q->shape[1]) / dim, int(k->shape[2]), dim, slots, 1.0f / sqrtf(float(dim)), 0, ctx.stream, slots, 0, keys))
            throw std::runtime_error("DRAFT_ATTENTION: esta GPU no puede");
    });
    // logits [filas, V] → ids [filas, k], con los valores en el tensor `values`.
    engine.register_kernel(id("draft_topk"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* ids = ctx.output; TensorInfo* values = ctx.registry->get(cmd.get<std::string>("values", ""));
        need(x && ids && values && ids->shape == values->shape && ids->shape[0] == x->shape[0], "DRAFT_TOPK");
        launch_draft_topk(as_fp16_const(x), static_cast<int32_t*>(ids->ptr), static_cast<float*>(values->ptr), int(x->shape[0]), int(x->shape[1]),
                          int(ids->shape[1]), ctx.stream);
    });
    // {bloque de entrada, ids, valores, estado [filas, R], antes [V, R], después [V, R]} → un id por fila.
    engine.register_kernel(id("draft_select"), [](ExecContext& ctx, const Command&) {
        TensorInfo* in[6];
        for (int i = 0; i < 6; i++) { in[i] = ctx.in(i); need(in[i] != nullptr, "DRAFT_SELECT"); }
        const uint32_t rows = in[1]->shape[0], rank = in[3]->shape[1];
        need(ctx.output && ctx.output->numel() == rows && in[3]->shape[0] == rows && in[4]->shape[1] == rank && in[5]->shape[1] == rank, "DRAFT_SELECT");
        launch_draft_select(static_cast<const int32_t*>(in[0]->ptr), static_cast<const int32_t*>(in[1]->ptr), static_cast<const float*>(in[2]->ptr),
                            as_fp16_const(in[3]), as_fp16_const(in[4]), as_fp16_const(in[5]), static_cast<int32_t*>(ctx.output->ptr), int(rows),
                            int(in[1]->shape[1]), int(rank), ctx.stream);
    });
}

}  // namespace kernels
}  // namespace helios
