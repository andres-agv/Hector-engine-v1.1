// kernels/register/register_qwen_kernels.cpp
// Registro de las ops propias de Qwen3.5 (DeltaNet) y Qwen4 (hyper-connections, PLE).

#include "register_common.hpp"
#include "optype.hpp"
#include <stdexcept>
#include <cmath>
#include <limits>
#include <memory>

namespace helios {
namespace kernels {

// Qwen3.5: la capa Gated DeltaNet y la puerta de la atención. Las formas salen de los tensores;
// el comando solo trae lo que no se puede deducir de ellas.
void register_qwen35_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };

    engine.register_kernel(id("causal_conv_silu"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* weight = ctx.in(1); TensorInfo* state = ctx.in(2);
        TensorInfo* out = ctx.output;
        if (!x || !weight || !state || !out) throw std::runtime_error("CAUSAL_CONV_SILU: missing tensors");
        if (weight->shape.size() != 2 || state->dtype != dtype::FP32()) {
            throw std::runtime_error("CAUSAL_CONV_SILU: weight must be [C, K] and the state FP32");
        }
        const int C = static_cast<int>(weight->shape[0]), K = static_cast<int>(weight->shape[1]);
        const int L = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        const int D = static_cast<int>(cmd.get<uint32_t>("dilation", 1));
        if (state->numel() != size_t(C) * D * (K - 1)) {
            throw std::runtime_error("CAUSAL_CONV_SILU: state must be [C, dilation*(K-1)]");
        }
        launch_causal_conv_silu(as_fp16_const(x), as_fp16_const(weight), static_cast<float*>(state->ptr),
                                as_fp16(out), L, C, K, ctx.stream, D);
    });

    engine.register_kernel(id("gated_delta_rule"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* in[8];
        for (int i = 0; i < 8; ++i) { in[i] = ctx.in(i); if (!in[i]) throw std::runtime_error("GATED_DELTA_RULE: missing tensors"); }
        TensorInfo* out = ctx.output;
        if (!out) throw std::runtime_error("GATED_DELTA_RULE: missing output");
        TensorInfo* state = in[7];
        const int nk = static_cast<int>(cmd.get<uint32_t>("num_key_heads", 0));
        const int nv = static_cast<int>(cmd.get<uint32_t>("num_value_heads", 0));
        const int dk = static_cast<int>(cmd.get<uint32_t>("key_head_dim", 0));
        const int dv = static_cast<int>(cmd.get<uint32_t>("value_head_dim", 0));
        const int L = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        if (state->dtype != dtype::FP32() || state->numel() != size_t(nv) * dk * dv) {
            throw std::runtime_error("GATED_DELTA_RULE: state must be FP32 [value heads, key dim, value dim]");
        }
        launch_gated_delta_rule(as_fp16_const(in[0]), as_fp16_const(in[1]), as_fp16_const(in[2]), as_fp16_const(in[3]),
                                as_fp16_const(in[4]), as_fp16_const(in[5]), as_fp16_const(in[6]),
                                static_cast<float*>(state->ptr), as_fp16(out),
                                L, nk, nv, dk, dv, cmd.get<float>("eps", 1e-6f), ctx.stream,
                                cmd.get<uint32_t>("gate_sigmoid", 0) != 0);
    });

    engine.register_kernel(id("split_query_gate"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* doubled = ctx.in(0); TensorInfo* gate = ctx.in(1); TensorInfo* query = ctx.output;
        if (!doubled || !gate || !query) throw std::runtime_error("SPLIT_QUERY_GATE: missing tensors");
        launch_split_query_gate(as_fp16_const(doubled), as_fp16(query), as_fp16(gate),
                                static_cast<int>(cmd.get<uint32_t>("seq_len", 1)),
                                static_cast<int>(cmd.get<uint32_t>("num_heads", 0)),
                                static_cast<int>(cmd.get<uint32_t>("head_dim", 0)), ctx.stream);
    });

    engine.register_kernel(id("moe_widen"), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0); TensorInfo* output = ctx.output;
        if (!input || !output || output->dtype != dtype::FP32() || output->numel() != input->numel()) {
            throw std::runtime_error("MOE_WIDEN: needs an FP16 input and an FP32 output of the same size");
        }
        launch_moe_widen(as_fp16_const(input), static_cast<float*>(output->ptr), input->numel(), ctx.stream);
    });

    engine.register_kernel(id("moe_add_gated_shared"), [](ExecContext& ctx, const Command&) {
        TensorInfo* input = ctx.in(0); TensorInfo* gate = ctx.in(1); TensorInfo* experts = ctx.in(2);
        TensorInfo* dense = ctx.output;
        if (!input || !gate || !experts || !dense) throw std::runtime_error("MOE_ADD_GATED_SHARED: missing tensors");
        const size_t width = gate->numel();
        if (width == 0 || input->numel() % width != 0 || experts->numel() != input->numel() ||
            dense->numel() != input->numel()) {
            throw std::runtime_error("MOE_ADD_GATED_SHARED: incompatible shapes");
        }
        launch_moe_add_gated_shared(as_fp16_const(input), as_fp16_const(gate), as_fp16_const(experts), as_fp16(dense),
                                    static_cast<int>(input->numel() / width), static_cast<int>(width), ctx.stream);
    });

    // logits, sesgo, pesos (se escriben) → índices.
    engine.register_kernel(id("moe_route_sigmoid"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* logits = ctx.in(0); TensorInfo* bias = ctx.in(1); TensorInfo* weights = ctx.in(2);
        if (!logits || !bias || !weights || !ctx.output) throw std::runtime_error("MOE_ROUTE_SIGMOID: missing tensors");
        if (logits->dtype != dtype::FP32() || bias->dtype != dtype::FP32() || weights->dtype != dtype::FP32() ||
            bias->numel() != logits->shape.back()) {
            throw std::runtime_error("MOE_ROUTE_SIGMOID: FP32 logits, bias of one per expert and FP32 weights");
        }
        launch_moe_route_sigmoid(static_cast<const float*>(logits->ptr), static_cast<const float*>(bias->ptr),
                                 static_cast<int32_t*>(ctx.output->ptr), static_cast<float*>(weights->ptr),
                                 static_cast<int>(cmd.get<uint32_t>("rows", 0)), static_cast<int>(logits->shape.back()),
                                 static_cast<int>(cmd.get<uint32_t>("top_k", 0)), cmd.get<float>("scale", 1.0f), ctx.stream);
    });

    engine.register_kernel(id("sigmoid_mul"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* gate = ctx.in(1);
        if (!x || !gate) throw std::runtime_error("SIGMOID_MUL: missing tensors");
        launch_sigmoid_mul(as_fp16(x), as_fp16_const(gate), cmd.get<uint32_t>("count", 0), ctx.stream);
    });
}

// Qwen4 MoE: hyper-connections y PLE de n-gramas (kernels/models/hyper_conn.cu). `streams` es el
// número de corrientes y `width` el ancho del modelo; las filas salen del tamaño activo.
void register_qwen4_kernels(Engine& engine) {
    const auto id = [](const char* name) { return OpTypeRegistry::instance().get_id(name); };
    const auto rows_of = [](const TensorInfo* t, size_t width, const char* what) {
        if (width == 0 || t->numel() % width != 0) throw std::runtime_error(std::string(what) + ": incompatible shapes");
        return t->numel() / width;
    };
    engine.register_kernel(id("hc_rmsnorm"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* w = ctx.in(1); TensorInfo* out = ctx.output;
        if (!x || !w || !out) throw std::runtime_error("HC_RMSNORM: missing tensors");
        const int group = static_cast<int>(cmd.get<uint32_t>("group", 0));
        if (group <= 0 || w->numel() % group != 0) throw std::runtime_error("HC_RMSNORM: bad group");
        launch_hc_rmsnorm(as_fp16_const(x), as_fp16_const(w), as_fp16(out), rows_of(x, w->numel(), "HC_RMSNORM"),
                          group, static_cast<int>(w->numel() / group), cmd.get<float>("eps", 1e-6f), ctx.stream);
    });
    engine.register_kernel(id("hc_expand"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0); TensorInfo* out = ctx.output;
        if (!x || !out) throw std::runtime_error("HC_EXPAND: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_expand(as_fp16_const(x), as_fp16(out), rows_of(x, D, "HC_EXPAND"), n, D, ctx.stream);
    });
    engine.register_kernel(id("hc_act"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* x = ctx.in(0);
        if (!x) throw std::runtime_error("HC_ACT: missing tensor");
        launch_hc_act(as_fp16(x), x->numel(), cmd.get<float>("scale", 1.0f),
                      static_cast<int>(cmd.get<uint32_t>("mode", 0)), ctx.stream);
    });
    engine.register_kernel(id("hc_mix"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* hn = ctx.in(0); TensorInfo* u = ctx.in(1); TensorInfo* out = ctx.output;
        if (!hn || !u || !out) throw std::runtime_error("HC_MIX: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_mix(as_fp16_const(hn), as_fp16_const(u), as_fp16(out), rows_of(hn, size_t(n) * D, "HC_MIX"), n, D, ctx.stream);
    });
    engine.register_kernel(id("hc_inject"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* w = ctx.in(0); TensorInfo* y = ctx.in(1); TensorInfo* H = ctx.output;
        if (!w || !y || !H) throw std::runtime_error("HC_INJECT: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_hc_inject(as_fp16(H), as_fp16_const(w), as_fp16_const(y), rows_of(y, D, "HC_INJECT"), n, D, ctx.stream);
    });
    engine.register_kernel(id("ple_ngram"), [](ExecContext& ctx, const Command& cmd) {
        TensorInfo* tokens = ctx.in(0); TensorInfo* hist = ctx.in(1); TensorInfo* params = ctx.in(2);
        TensorInfo* ids = ctx.output;
        if (!tokens || !hist || !params || !ids || hist->dtype != dtype::FP32() || params->dtype != dtype::INT32()) {
            throw std::runtime_error("PLE_NGRAM: needs INT32 tokens and params and an FP32 history");
        }
        launch_ple_ngram(static_cast<const int32_t*>(tokens->ptr), static_cast<float*>(hist->ptr),
                         static_cast<const int32_t*>(params->ptr), static_cast<int32_t*>(ids->ptr),
                         static_cast<int>(cmd.get<uint32_t>("seq_len", 1)), ctx.stream);
    });
    // Una por motor: el búfer de las filas cuando la tabla está en un fichero que la GPU no lee.
    auto staging = std::make_shared<PleStaging>();
    engine.register_kernel(id("ple_lookup"), [staging](ExecContext& ctx, const Command&) {
        TensorInfo* table = ctx.in(0); TensorInfo* ids = ctx.in(1); TensorInfo* out = ctx.output;
        if (!table || !ids || !out || table->shape.size() != 2) throw std::runtime_error("PLE_LOOKUP: missing tensors");
        PleTableFormat format;
        if (table->dtype == dtype::FP16()) format = PleTableFormat::FP16;
        else if (table->dtype == dtype::Q8B32()) format = PleTableFormat::Q8;
        else if (table->dtype == dtype::IQ4NLB32()) format = PleTableFormat::IQ4NL;
        else throw std::runtime_error("PLE_LOOKUP: the table must be fp16, q8_b32 or iq4nl_b32");
        if (table->host_only) {
            staging->lookup(table->ptr, table->rows.get(), table->shape[0], format, static_cast<const int32_t*>(ids->ptr), as_fp16(out),
                            out->numel(), static_cast<int>(table->shape[1]), ctx.stream);
            return;
        }
        launch_ple_lookup(table->ptr, format, static_cast<const int32_t*>(ids->ptr), as_fp16(out), out->numel(),
                          static_cast<int>(table->shape[1]), ctx.stream);
    });
    engine.register_kernel(id("ple_gate"), [rows_of](ExecContext& ctx, const Command& cmd) {
        TensorInfo* kn = ctx.in(0); TensorInfo* qn = ctx.in(1); TensorInfo* v = ctx.in(2); TensorInfo* out = ctx.output;
        if (!kn || !qn || !v || !out) throw std::runtime_error("PLE_GATE: missing tensors");
        const int n = static_cast<int>(cmd.get<uint32_t>("streams", 0)), D = static_cast<int>(cmd.get<uint32_t>("width", 0));
        launch_ple_gate(as_fp16_const(kn), as_fp16_const(qn), as_fp16_const(v), as_fp16(out),
                        rows_of(v, D, "PLE_GATE"), n, D, ctx.stream);
    });

    // QSA (kernels/attention/qsa.cu). Con device_pos, la posición se lee de la GPU (decode en CUDA Graph).
    struct Rope { int rot, axes3_limit; float theta, scaling, eps; const int32_t* positions3; const int32_t* d_pos; int pos0; };
    const auto rope = [&engine](const Command& cmd, int rows) {
        Rope r;
        r.rot = static_cast<int>(cmd.get<uint32_t>("rot", 0));
        r.axes3_limit = static_cast<int>(cmd.get<uint32_t>("axes3_limit", 1u << 30));
        r.theta = cmd.get<float>("theta", 10000.0f);
        r.scaling = cmd.get<float>("rope_scaling_factor", 1.0f);
        r.eps = cmd.get<float>("eps", 1e-6f);
        r.positions3 = nullptr;
        if (cmd.get<uint32_t>("axes3", 0)) {
            TensorInfo* table = engine.tensors().get("_s.rope3");
            if (!table || table->numel() < size_t(rows) * 3) throw std::runtime_error("QSA: falta la tabla de posiciones en tres ejes");
            r.positions3 = static_cast<const int32_t*>(table->ptr);
        }
        r.d_pos = cmd.get<uint32_t>("device_pos", 0) && engine.has_device_cache_pos() ? engine.device_cache_pos() : nullptr;
        r.pos0 = static_cast<int>(cmd.get<uint32_t>("position", 0));
        return r;
    };
    engine.register_kernel(id("qsa_index"), [rope](ExecContext& ctx, const Command& cmd) {
        TensorInfo* qk = ctx.in(0); TensorInfo* qn = ctx.in(1); TensorInfo* k_raw = ctx.in(2); TensorInfo* pos = ctx.in(3);
        TensorInfo* out = ctx.output;
        if (!qk || !qn || !k_raw || !pos || !out || out->dtype != dtype::FP32() || pos->dtype != dtype::INT32()) {
            throw std::runtime_error("QSA_INDEX: missing tensors");
        }
        const int rows = static_cast<int>(cmd.get<uint32_t>("seq_len", 1)), heads = static_cast<int>(cmd.get<uint32_t>("heads", 0));
        const int dim = static_cast<int>(qn->numel());
        const Rope r = rope(cmd, rows);
        if (size_t(rows) * (heads + 1) * dim > qk->numel() || size_t(rows) * heads * dim > out->numel()) {
            throw std::runtime_error("QSA_INDEX: bad shapes");
        }
        launch_qsa_index(as_fp16_const(qk), as_fp16_const(qn), static_cast<float*>(out->ptr), as_fp16(k_raw),
                         static_cast<int*>(pos->ptr), rows, heads, dim, r.rot, r.pos0, r.d_pos, r.positions3,
                         r.axes3_limit, r.theta, r.scaling, r.eps, ctx.stream);
    });
    engine.register_kernel(id("qsa_compress"), [rope](ExecContext& ctx, const Command& cmd) {
        TensorInfo* k_raw = ctx.in(0); TensorInfo* pos = ctx.in(1); TensorInfo* kn = ctx.in(2); TensorInfo* out = ctx.output;
        if (!k_raw || !pos || !kn || !out || out->dtype != dtype::FP32()) throw std::runtime_error("QSA_COMPRESS: missing tensors");
        const int rows = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        const Rope r = rope(cmd, rows);
        launch_qsa_compress(as_fp16_const(k_raw), static_cast<const int*>(pos->ptr), as_fp16_const(kn),
                            static_cast<float*>(out->ptr), static_cast<int>(kn->numel()), r.rot,
                            static_cast<int>(cmd.get<uint32_t>("ratio", 4)), r.pos0, r.d_pos, rows, r.axes3_limit,
                            r.theta, r.scaling, r.eps, ctx.stream);
    });
    engine.register_kernel(id("qsa_select"), [rope](ExecContext& ctx, const Command& cmd) {
        TensorInfo* q = ctx.in(0); TensorInfo* c = ctx.in(1); TensorInfo* scores = ctx.in(2); TensorInfo* mask = ctx.output;
        if (!q || !c || !scores || !mask || scores->shape.size() != 2) throw std::runtime_error("QSA_SELECT: missing tensors");
        const int rows = static_cast<int>(cmd.get<uint32_t>("seq_len", 1));
        const int dim = static_cast<int>(c->shape.back());
        const int words = static_cast<int>(mask->shape.back());
        if (size_t(rows) * words > mask->numel()) throw std::runtime_error("QSA_SELECT: the mask is too small");
        // El decode deja también la lista de elegidos que lee el flash decode (cuarta entrada).
        const int keep = static_cast<int>(cmd.get<uint32_t>("keep", 0));
        TensorInfo* list = rows == 1 ? ctx.in(3) : nullptr;
        if (list && (list->dtype != dtype::INT32() || list->numel() < size_t(keep) + 2))
            throw std::runtime_error("QSA_SELECT: the list of chosen groups is too small");
        const Rope r = rope(cmd, rows);
        launch_qsa_select(static_cast<const float*>(q->ptr), static_cast<const float*>(c->ptr),
                          static_cast<float*>(scores->ptr), static_cast<int>(scores->shape[0]),
                          static_cast<int>(scores->shape[1]), static_cast<uint32_t*>(mask->ptr),
                          list ? static_cast<int*>(list->ptr) : nullptr, rows,
                          static_cast<int>(cmd.get<uint32_t>("heads", 0)), dim,
                          static_cast<int>(cmd.get<uint32_t>("ratio", 4)), keep, words, r.pos0, r.d_pos, ctx.stream);
    });
}

} // namespace kernels
} // namespace helios
