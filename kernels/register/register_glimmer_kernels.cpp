// kernels/register/register_glimmer_kernels.cpp
// Registro de las ops de Muse Glimmer 1.5 (kernels/models/glimmer.cu, kernels/matmul/matmul_fq4.cu). Las filas salen
// de la forma: los búferes se ven con las del paso.

#include "register_common.hpp"
#include "kernels_glimmer.hpp"
#include "optype.hpp"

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
            need(x && w && out && x->shape == out->shape && w->numel() == x->shape.back(), what);
            const TensorInfo* residual = add ? out : x;
            need(residual->dtype == dtype::FP32(), what);
            const int rows = int(x->shape[0]), width = int(x->shape.back());
            const float eps = cmd.get<float>("eps", 1e-5f), offset = cmd.get<float>("offset", 1.0f);
            if (add) launch_glimmer_add_norm(as_fp16_const(x), as_fp16_const(w), static_cast<float*>(out->ptr), rows, width, eps, offset, ctx.stream);
            else launch_glimmer_norm(static_cast<const float*>(x->ptr), as_fp16_const(w), as_fp16(out), rows, width, eps, offset, ctx.stream);
        });
    }
}

}  // namespace kernels
}  // namespace helios
