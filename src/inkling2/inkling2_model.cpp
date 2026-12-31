// src/inkling2/inkling2_model.cpp
// El grafo de Inkling 2 sobre las ops de kernels/models/inkling2.cu. Ver inkling2_model.hpp.

#include "inkling2_model.hpp"
#include "expert_cache.hpp"
#include "optype.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace helios {

namespace {

const std::string kPrefix = "text.";

std::string W(const std::string& name) { return kPrefix + name; }
std::string L(uint32_t layer, const std::string& name) { return kPrefix + "layer" + std::to_string(layer) + "." + name; }
std::string S(const std::string& name) { return "_ink." + name; }

OpTypeID ink_op(const char* name) { return OpTypeRegistry::instance().get_id(name); }

} // namespace

Inkling2Model::Shape Inkling2Model::read_shape(const Engine& engine, const ModelConfig& config) {
    if (config.get<std::string>("text_family", "") != "inkling2") throw std::runtime_error("el HNF no es de Inkling 2");
    const auto shape = [&](const std::string& name) -> const std::vector<uint32_t>& {
        const TensorInfo* t = engine.tensors().get(W(name));
        if (!t) throw std::runtime_error("Inkling 2: falta " + W(name));
        return t->shape;
    };
    const auto integer = [&](const char* key) { return uint32_t(config.get<int64_t>(key, 0)); };
    const auto real = [&](const char* key) { return float(config.get<double>(key, 0.0)); };
    Shape s;
    s.layer_types = config.get<std::string>("layer_types", "");
    s.layers = uint32_t(s.layer_types.size());
    s.hidden = shape("embed_norm.weight")[0];
    s.vocab = shape("lm_head.weight")[0];
    s.head_dim = shape("layer0.attn.q_scale")[1];
    s.heads = shape("layer0.attn.q_scale")[0];
    s.kv_heads = shape("layer0.attn.k_proj.weight")[0] / s.head_dim;
    s.rel_dim = shape("layer0.attn.rel_table")[0];
    s.rel_extent = shape("layer0.attn.rel_table")[1];
    s.window = integer("sliding_window");
    s.conv = integer("sconv_kernel");
    s.block = integer("attn_res_block");
    s.loop_start = integer("loop_start");
    s.loop_end = integer("loop_end");
    s.passes = integer("loop_passes");
    s.gate_rank = integer("loop_gate_rank");
    s.experts = integer("moe_experts");
    s.top_k = integer("moe_top_k");
    s.inner = integer("moe_intermediate");
    s.eps = float(config.rms_norm_eps());
    s.qk_clip = real("qk_clip");
    s.rel_clip = real("rel_clip");
    s.log_floor = float(integer("log_scaling_floor"));
    s.log_alpha = real("log_scaling_alpha");
    s.gate_cap = real("mlp_gate_softcap");
    s.up_cap = real("mlp_up_softcap");
    s.route_scale = real("moe_route_scale");
    s.logit_cap = real("final_logit_softcapping");
    if (s.layers == 0 || s.layer_types.find_first_not_of("sg") != std::string::npos || s.block == 0 || s.passes == 0 ||
        s.loop_start == 0 || s.loop_start >= s.loop_end || s.loop_end > s.layers || s.loop_start % s.block ||
        s.loop_end % s.block || s.conv < 1 || s.conv > 8 || s.window == 0 || s.heads % s.kv_heads || s.top_k == 0 ||
        s.experts == 0 || s.qk_clip <= 0 || s.rel_clip <= 0 || s.log_floor < 1) {
        throw std::runtime_error("Inkling 2: la configuración del HNF no es válida");
    }
    return s;
}

ArchDescriptor Inkling2Model::expert_arch() const {
    ArchDescriptor arch;
    arch.prefix = "text";
    arch.num_layers = shape_.layers;
    arch.moe_experts = shape_.experts;
    arch.moe_top_k = shape_.top_k;
    arch.moe_intermediate = shape_.inner;
    arch.moe_cache_slots = cache_slots_;
    return arch;
}

uint32_t Inkling2Model::layer_of(uint32_t e) const {
    const Shape& s = shape_;
    const uint32_t span = s.loop_end - s.loop_start;
    if (e < s.loop_end) return e;
    if (e < s.loop_end + (s.passes - 1) * span) return s.loop_start + (e - s.loop_end) % span;
    return e - (s.passes - 1) * span;
}

uint32_t Inkling2Model::pass_of(uint32_t e) const {
    const Shape& s = shape_;
    const uint32_t span = s.loop_end - s.loop_start;
    if (e < s.loop_start) return 0;
    if (e < s.loop_start + s.passes * span) return (e - s.loop_start) / span;
    return 0;
}

void Inkling2Model::alloc(Engine& engine, const std::string& name, std::vector<uint32_t> shape, DTypeID type, bool per_row) {
    const std::string stored = per_row ? name + "@" : name;
    engine.tensors().allocate_and_register(stored, shape, type);
    owned_.push_back(stored);
    if (per_row) per_row_.push_back(name);
}

std::string Inkling2Model::KV(uint32_t effective, const char* what) const {
    return state_ + std::to_string(effective) + "." + what;
}

void Inkling2Model::prepare(Engine& engine, const ModelConfig& config, uint32_t max_rows, uint32_t max_context,
                            uint32_t logit_rows, bool with_state) {
    release(engine);
    shape_ = read_shape(engine, config);
    max_rows_ = max_rows;
    logit_rows_ = std::max(1u, std::min(logit_rows, max_rows));
    max_context_ = max_context;
    const Shape& s = shape_;
    const uint32_t R = max_rows, H = s.hidden, Q = s.heads * s.head_dim, KVD = s.kv_heads * s.head_dim;
    const DTypeID f32 = dtype::FP32(), f16 = dtype::FP16();
    alloc(engine, S("tokens"), {R}, dtype::INT32());
    for (const char* name : {"h", "x", "xk", "xv", "res", "y", "a", "m", "pre_h", "prev_h", "gtmp"}) alloc(engine, S(name), {R, H}, f32);
    for (const char* name : {"msg_q", "msg_k", "msg_v", "msg_mlp"}) alloc(engine, S(name), {R, H}, f32);
    for (const char* name : {"n", "nk", "nv", "o", "moe_out", "emb", "gf", "gg"}) alloc(engine, S(name), {R, H}, f16);
    alloc(engine, S("gin"), {R, 2 * H}, f16);
    alloc(engine, S("gd"), {R, s.gate_rank}, f16);
    for (const char* name : {"q", "qn", "att", "gate"}) alloc(engine, S(name), {R, Q}, f16);
    for (const char* name : {"k", "v"}) alloc(engine, S(name), {R, KVD}, f16);
    for (const char* name : {"kc", "vc"}) alloc(engine, S(name), {R, KVD}, f32);
    alloc(engine, S("dyn"), {R, s.kv_heads * s.conv}, f16);
    alloc(engine, S("rel_raw"), {R, s.heads * s.rel_dim}, f16);
    alloc(engine, S("rel"), {R, s.heads * s.rel_dim}, f32);
    alloc(engine, S("sink"), {R, s.heads}, f16);
    alloc(engine, S("router"), {R, H}, f32);
    alloc(engine, S("router_logits"), {R, s.experts}, f32);
    alloc(engine, S("idx"), {R, s.top_k}, dtype::INT32());
    alloc(engine, S("wts"), {R, s.top_k}, f32);
    // Expertos de un token (decode): gate_up, la capa oculta con su relleno y las filas de down.
    const TensorInfo* down = engine.tensors().get(L(0, "moe.experts.down.weight"));
    const uint32_t physical = down->shape.back();
    alloc(engine, S("moe_gate_up"), {s.top_k, 2 * s.inner}, f16, false);
    alloc(engine, S("moe_hidden"), {s.top_k, physical}, f16, false);
    alloc(engine, S("moe_rows"), {s.top_k, H}, f16, false);
    // Cabeza: los últimos `logit_rows` tokens.
    alloc(engine, S("final"), {logit_rows_, H}, f32, false);
    alloc(engine, S("final_n"), {logit_rows_, H}, f16, false);
    alloc(engine, kLogits, {logit_rows_, s.vocab}, f16, false);
    // Estados de bloque: la entrada de cada capa frontera de cada capa efectiva.
    for (uint32_t e = 0; e < s.effective_layers(); ++e) {
        if (layer_of(e) % s.block == 0) alloc(engine, S("blk" + std::to_string(e)), {R, H}, f32);
    }
    if (with_state) {
        allocate_state(engine, kDefaultState, max_context);
        default_state_ = true;
        use_state(kDefaultState, max_context);
    }
}

// La caché K/V y los estados de las convoluciones de cada capa efectiva, con el prefijo de una
// conversación: lo que cambia de una sesión a otra.
size_t Inkling2Model::state_bytes() const {
    const Shape& s = shape_;
    return size_t(s.effective_layers()) * (s.conv - 1) * (2 * s.kv_heads * s.head_dim + 2 * s.hidden) * sizeof(float);
}

uint64_t Inkling2Model::kv_bytes(const ModelConfig& config, uint32_t max_context, uint32_t step_rows) {
    const std::string types = config.get<std::string>("layer_types", "");
    const uint64_t start = uint64_t(config.get<int64_t>("loop_start", 0)), end = uint64_t(config.get<int64_t>("loop_end", 0));
    const uint64_t passes = uint64_t(std::max<int64_t>(1, config.get<int64_t>("loop_passes", 1)));
    const uint64_t window = uint64_t(config.get<int64_t>("sliding_window", 0));
    const uint64_t local = std::min<uint64_t>(max_context, window + step_rows);
    uint64_t positions = 0;
    for (uint64_t l = 0; l < types.size(); ++l) {
        const uint64_t runs = l >= start && l < end ? passes : 1;
        positions += runs * (types[l] == 'g' ? max_context : local);
    }
    return positions * 2 * config.num_key_value_heads() * config.head_dim() * sizeof(uint16_t);
}

uint64_t Inkling2Model::kv_bytes(uint32_t max_context) const {
    uint64_t positions = 0;
    for (uint32_t e = 0; e < shape_.effective_layers(); ++e) {
        positions += shape_.global(layer_of(e)) ? max_context : local_slots(max_context);
    }
    return positions * 2 * shape_.kv_heads * shape_.head_dim * sizeof(uint16_t);
}

size_t Inkling2Model::ring_window_bytes() const {
    size_t locals = 0;
    for (uint32_t e = 0; e < shape_.effective_layers(); ++e) locals += shape_.global(layer_of(e)) ? 0 : 1;
    return locals * 2 * shape_.window * shape_.kv_heads * shape_.head_dim * sizeof(uint16_t);
}

// Las posiciones [position - ventana, position) de cada capa local en el orden de las capas, K y V,
// cada una de la ventana completa (lo que falta al principio de la conversación, sin tocar). En el
// anillo pueden ser dos trozos.
namespace {
template <typename Copy>
void walk_ring(const Inkling2Model& model, Engine& engine, const std::string& prefix, uint32_t max_context,
               uint32_t position, Copy copy) {
    const auto& s = model.shape();
    const size_t row = size_t(s.kv_heads) * s.head_dim * sizeof(uint16_t), window = size_t(s.window) * row;
    const uint32_t slots = model.local_slots(max_context);
    const uint32_t first = position > s.window ? position - s.window : 0;
    size_t at = 0;
    for (uint32_t e = 0; e < s.effective_layers(); ++e) {
        if (s.global(model.layer_of(e))) continue;
        for (const char* what : {"k", "v"}) {
            const TensorInfo& t = engine.tensors().at(prefix + std::to_string(e) + "." + what);
            char* base = static_cast<char*>(t.ptr);
            size_t offset = at + size_t(first + s.window - position) * row;
            for (uint32_t p = first; p < position;) {
                const uint32_t slot = p % slots, run = std::min(position - p, slots - slot);
                copy(base + size_t(slot) * row, offset, size_t(run) * row);
                offset += size_t(run) * row;
                p += run;
            }
            at += window;
        }
    }
}
}  // namespace

void Inkling2Model::save_ring(Engine& engine, const std::string& prefix, uint32_t max_context, uint32_t position,
                              char* dst) const {
    engine.sync();
    walk_ring(*this, engine, prefix, max_context, position, [&](char* device, size_t offset, size_t bytes) {
        if (cudaMemcpy(dst + offset, device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("Inkling 2: no pude copiar la ventana de las capas locales");
        }
    });
}

void Inkling2Model::restore_ring(Engine& engine, const std::string& prefix, uint32_t max_context, uint32_t position,
                                 const char* src) const {
    engine.sync();
    walk_ring(*this, engine, prefix, max_context, position, [&](char* device, size_t offset, size_t bytes) {
        if (cudaMemcpy(device, src + offset, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("Inkling 2: no pude devolver la ventana de las capas locales");
        }
    });
}

void Inkling2Model::allocate_state(Engine& engine, const std::string& prefix, uint32_t max_context, float* block) {
    const Shape& s = shape_;
    const uint32_t H = s.hidden, KVD = s.kv_heads * s.head_dim;
    const std::string saved = state_;
    state_ = prefix;
    float* at = block;
    const auto conv_state = [&](const std::string& name, uint32_t width) {
        if (!block) {
            engine.tensors().allocate_and_register(name, {s.conv - 1, width}, dtype::FP32());
            return;
        }
        TensorInfo info;
        info.ptr = at;
        info.shape = {s.conv - 1, width};
        info.dtype = dtype::FP32();
        info.size_bytes = size_t(s.conv - 1) * width * sizeof(float);
        info.owns_memory = false;
        engine.tensors().register_tensor(name, info);
        at += size_t(s.conv - 1) * width;
    };
    for (uint32_t e = 0; e < s.effective_layers(); ++e) {
        const uint32_t slots = s.global(layer_of(e)) ? max_context : local_slots(max_context);
        engine.tensors().allocate_and_register(KV(e, "k"), {slots, KVD}, dtype::FP16());
        engine.tensors().allocate_and_register(KV(e, "v"), {slots, KVD}, dtype::FP16());
        conv_state(KV(e, "ck"), KVD);
        conv_state(KV(e, "cv"), KVD);
        conv_state(KV(e, "ca"), H);
        conv_state(KV(e, "cm"), H);
    }
    if (!block) reset_state(engine, prefix);
    state_ = saved;
}

void Inkling2Model::release_state(Engine& engine, const std::string& prefix) {
    const std::string saved = state_;
    state_ = prefix;
    for (uint32_t e = 0; e < shape_.effective_layers(); ++e) {
        for (const char* what : {"k", "v", "ck", "cv", "ca", "cm"}) {
            if (engine.tensors().exists(KV(e, what))) engine.tensors().remove(KV(e, what));
        }
    }
    state_ = saved;
}

void Inkling2Model::reset_state(Engine& engine, const std::string& prefix) {
    const std::string saved = state_;
    state_ = prefix;
    for (uint32_t e = 0; e < shape_.effective_layers(); ++e) {
        for (const char* what : {"ck", "cv", "ca", "cm"}) {
            TensorInfo* t = engine.tensors().get(KV(e, what));
            if (!t || cudaMemset(t->ptr, 0, t->size_bytes) != cudaSuccess) {
                state_ = saved;
                throw std::runtime_error("Inkling 2: no pude vaciar los estados");
            }
        }
    }
    state_ = saved;
}

void Inkling2Model::release(Engine& engine) {
    if (default_state_) release_state(engine, kDefaultState);
    default_state_ = false;
    for (const std::string& name : per_row_) engine.tensors().remove(name);
    for (const std::string& name : owned_) engine.tensors().remove(name);
    owned_.clear();
    per_row_.clear();
}

void Inkling2Model::reset(Engine& engine) { reset_state(engine, state_); }

// Vistas con las filas del paso sobre los búferes de filas: los kernels de expertos y las GEMM
// sacan los tokens de la forma.
void Inkling2Model::set_rows(Engine& engine, uint32_t rows) {
    if (rows == 0 || rows > max_rows_) throw std::runtime_error("Inkling 2: paso de más filas que los búferes");
    for (const std::string& name : per_row_) {
        TensorInfo* whole = engine.tensors().get(name + "@");
        const size_t row_bytes = whole->size_bytes / whole->shape[0];
        TensorInfo piece;
        piece.ptr = whole->ptr;
        piece.shape = whole->shape;
        piece.shape[0] = rows;
        piece.dtype = whole->dtype;
        piece.size_bytes = rows * row_bytes;
        piece.owns_memory = false;
        if (engine.tensors().get(name)) engine.tensors().remove(name);
        engine.tensors().register_tensor(name, piece);
    }
}

// x ← (1 - tanh(F·d)) ⊙ x + tanh(G·d) ⊙ m, d = down([rms(x), rms(m)]), con los pesos de `who`.
void Inkling2Model::gate(CommandBuffer& cb, uint32_t layer, const char* who, const std::string& x, const std::string& message,
                         const std::string& out, uint32_t rows) const {
    const std::string base = std::string("msg.") + who + ".";
    cb.add_op(ink_op("ink_gate_input"), S("gin")).in({x, message}).set("rows", rows).set("eps", shape_.eps);
    cb.add_matmul(S("gd"), S("gin"), L(layer, base + "down.weight"));
    cb.commands().back().set("seq_len", rows);
    cb.add_matmul(S("gf"), S("gd"), L(layer, base + "forget.weight"));
    cb.commands().back().set("seq_len", rows);
    cb.add_matmul(S("gg"), S("gd"), L(layer, base + "gain.weight"));
    cb.commands().back().set("seq_len", rows);
    cb.add_op(ink_op("ink_gate_mix"), out).in({x, message, S("gf"), S("gg")}).set("rows", rows);
}

CommandBuffer Inkling2Model::layer(uint32_t e, uint32_t rows, uint32_t position, std::vector<std::string>& blocks,
                                   const std::vector<std::string>& previous, bool messages) const {
    const Shape& s = shape_;
    const uint32_t l = layer_of(e);
    const bool global = s.global(l), boundary = l % s.block == 0;
    CommandBuffer cb;
    const auto matmul = [&](const std::string& dst, const std::string& src, const std::string& weight) {
        cb.add_matmul(dst, src, L(l, weight));
        cb.commands().back().set("seq_len", rows);
    };
    const auto block_res = [&](const std::string& dst, const std::string& query, uint32_t row, const std::string& current,
                               const std::vector<std::string>& states) {
        auto& c = cb.add_op(ink_op("ink_block_res"), dst);
        c.in({query, current});
        for (const std::string& st : states) c.inputs.push_back(st);
        c.set("rows", rows).set("query_row", row).set("eps", 1e-6f);
    };
    const auto norm = [&](const std::string& dst, const std::string& src, const std::string& weight) {
        cb.add_op(ink_op("ink_rmsnorm"), dst).in({src, L(l, weight)}).set("rows", rows).set("eps", s.eps);
    };
    if (boundary) cb.add_op(ink_op("ink_copy"), S("blk" + std::to_string(e))).in({kHidden}).set("rows", rows);

    // Mensajes de la pasada anterior: una consulta por destino (q, k, v, mlp) de esta capa.
    if (messages) {
        const uint32_t base = (l - s.loop_start) * 4;
        const char* names[] = {"msg_q", "msg_k", "msg_v", "msg_mlp"};
        for (uint32_t i = 0; i < 4; ++i) block_res(S(names[i]), W("loop.message_queries"), base + i, S("prev_h"), previous);
    }
    // Entradas de la atención: q (y en las globales k y v por su lado), con las compuertas y sus normas.
    std::string xq = kHidden, xk = kHidden, xv = kHidden;
    if (l > 0) {
        block_res(S("x"), L(l, "res.attn_query"), 0, kHidden, blocks);
        xq = xk = xv = S("x");
        if (global) {
            block_res(S("xk"), L(l, "res.attn_query"), 1, kHidden, blocks);
            block_res(S("xv"), L(l, "res.attn_query"), 2, kHidden, blocks);
            xk = S("xk");
            xv = S("xv");
        }
    }
    std::string nq = S("n"), nk = S("n"), nv = S("n");
    if (global || messages) {
        nk = S("nk");
        nv = S("nv");
    }
    if (messages) {
        // Las compuertas escriben en sus propios búferes: x se lee tres veces en las locales.
        gate(cb, l, "q", xq, S("msg_q"), S("gtmp"), rows);
        norm(nq, S("gtmp"), global ? "ln_q_in.weight" : "ln_attn_in.weight");
        gate(cb, l, "k", xk, S("msg_k"), S("gtmp"), rows);
        norm(nk, S("gtmp"), global ? "ln_k_in.weight" : "ln_attn_in.weight");
        gate(cb, l, "v", xv, S("msg_v"), S("gtmp"), rows);
        norm(nv, S("gtmp"), global ? "ln_v_in.weight" : "ln_attn_in.weight");
    } else if (global) {
        norm(nq, xq, "ln_q_in.weight");
        norm(nk, xk, "ln_k_in.weight");
        norm(nv, xv, "ln_v_in.weight");
    } else {
        norm(nq, xq, "ln_attn_in.weight");
    }

    // Atención.
    const float alpha = global ? s.log_alpha : 0.0f;
    matmul(S("q"), nq, "attn.q_proj.weight");
    cb.add_op(ink_op("ink_head_norm"), S("qn")).in({S("q"), L(l, "attn.q_scale")}).set("rows", rows).set("heads", s.heads)
        .set("dim", s.head_dim).set("mode", 0u).set("clip", s.qk_clip).set("position", position).set("floor", s.log_floor)
        .set("alpha", alpha);
    for (const char* which : {"k", "v"}) {
        const bool key = which[0] == 'k';
        const std::string in = key ? nk : nv, conv = std::string("attn.") + which + "_conv.";
        matmul(S(which), in, std::string("attn.") + which + "_proj.weight");
        // Las tomas del token, antes de la convolución (y antes de tomar la referencia a la op: añadir
        // comandos mueve el vector).
        if (global) matmul(S("dyn"), in, conv + "proj.weight");
        auto& c = cb.add_op(ink_op("ink_conv"), S(std::string(which) + "c"));
        if (global) c.in({S(which), L(l, conv + "static"), KV(e, key ? "ck" : "cv"), S("dyn")});
        else c.in({S(which), L(l, conv + "weight"), KV(e, key ? "ck" : "cv")});
        c.set("rows", rows).set("kernel", s.conv).set("heads", s.kv_heads);
        cb.add_op(ink_op("ink_head_norm"), KV(e, which)).in({S(std::string(which) + "c")}).set("rows", rows)
            .set("heads", s.kv_heads).set("dim", s.head_dim).set("mode", key ? 0u : 1u).set("clip", s.qk_clip)
            .set("eps", s.eps).set("out_row", position).set("ring", global ? 0u : ring(max_context_));
    }
    matmul(S("rel_raw"), nq, "attn.rel_proj.weight");
    cb.add_op(ink_op("ink_head_norm"), S("rel")).in({S("rel_raw"), L(l, "attn.rel_scale")}).set("rows", rows).set("heads", s.heads)
        .set("dim", s.rel_dim).set("mode", 0u).set("clip", s.rel_clip).set("position", position).set("floor", s.log_floor)
        .set("alpha", alpha);
    matmul(S("sink"), nq, "attn.sink.weight");
    cb.add_op(ink_op("ink_attention"), S("att"))
        .in({S("qn"), KV(e, "k"), KV(e, "v"), S("rel"), L(l, "attn.rel_table"), S("sink")})
        .set("rows", rows).set("heads", s.heads).set("kv_heads", s.kv_heads).set("dim", s.head_dim)
        .set("position", position).set("window", global ? 0u : s.window).set("ring", global ? 0u : ring(max_context_));
    matmul(S("gate"), nq, "attn.gate.weight");
    cb.add_op(ink_op("sigmoid_mul"), S("att")).in({S("att"), S("gate")}).set("count", rows * s.heads * s.head_dim);
    matmul(S("o"), S("att"), "attn.o_proj.weight");
    cb.add_op(ink_op("ink_conv"), S("a")).in({S("o"), L(l, "attn_conv.weight"), KV(e, "ca")}).set("rows", rows)
        .set("kernel", s.conv).set("heads", 1u);

    // Residuo: en la frontera la capa empieza bloque y no suma su entrada.
    std::vector<std::string> local = blocks;
    std::string residual = S("a");
    if (boundary) {
        local.push_back(S("blk" + std::to_string(e)));
    } else {
        cb.add_op(ink_op("ink_add"), S("res")).in({kHidden, S("a")}).set("rows", rows);
        residual = S("res");
    }

    // MoE.
    block_res(S("y"), L(l, "res.mlp_query"), 0, residual, local);
    std::string y = S("y");
    if (messages) {
        gate(cb, l, "mlp", y, S("msg_mlp"), S("gtmp"), rows);
        y = S("gtmp");
    }
    norm(S("n"), y, "ln_attn_out.weight");
    cb.add_op(ink_op("moe_widen"), S("router")).in({S("n")});
    cb.add_moe_logits(S("router_logits"), S("router"), L(l, "moe.router.weight"));
    cb.add_op(ink_op("moe_route_sigmoid"), S("idx")).in({S("router_logits"), L(l, "moe.router.bias"), S("wts")}).set("rows", rows)
        .set("top_k", s.top_k).set("scale", s.route_scale);
    if (rows == 1) {
        cb.add_moe_experts_decode(S("moe_out"), S("n"), S("idx"), S("wts"), L(l, "moe.experts.gate_up.weight"),
                                  L(l, "moe.experts.down.weight"), S("moe_gate_up"), S("moe_hidden"), S("moe_rows"));
    } else {
        cb.add_moe_experts(S("moe_out"), S("n"), S("idx"), S("wts"), L(l, "moe.experts.gate_up.weight"),
                           L(l, "moe.experts.down.weight"));
    }
    cb.commands().back().set("silu", 2u).set("gate_cap", s.gate_cap).set("up_cap", s.up_cap);
    if (cache_slots_) {
        // Los tensores de expertos son la copia en RAM; se añaden los huecos de VRAM con su mapa y,
        // en decode, el registro de lo elegido. Las pasadas del bucle comparten caché.
        const ArchDescriptor arch = expert_arch();
        auto& inputs = cb.commands().back().inputs;
        for (const char* part : {"gate_up", "down", "map"}) inputs.push_back(GraphBuilder::expert_cache_name(arch, l, part));
        // Cada pasada del bucle apunta en su propio registro.
        if (rows == 1) inputs.push_back(GraphBuilder::expert_cache_name(arch, l, ExpertCache::record_name(pass_of(e))));
    }
    cb.add_op(ink_op("ink_conv"), S("m")).in({S("moe_out"), L(l, "mlp_conv.weight"), KV(e, "cm")}).set("rows", rows)
        .set("kernel", s.conv).set("heads", 1u);
    cb.add_op(ink_op("ink_add"), kHidden).in({residual, S("m")}).set("rows", rows);
    if (boundary) blocks.push_back(S("blk" + std::to_string(e)));
    return cb;
}

std::vector<CommandBuffer> Inkling2Model::step(Engine& engine, const std::string& tokens, uint32_t rows, uint32_t position,
                                               std::vector<int32_t>* effective, const std::vector<ImageRows>& images) {
    const Shape& s = shape_;
    if (position + rows > max_context_) throw std::runtime_error("Inkling 2: el paso se sale de la caché");
    set_rows(engine, rows);
    std::vector<CommandBuffer> out;
    CommandBuffer input;
    input.add_embedding(S("emb"), tokens, W("token_embedding.weight"));
    input.add_op(ink_op("ink_rmsnorm"), kHidden).in({S("emb"), W("embed_norm.weight")}).set("rows", rows).set("eps", s.eps);
    for (const ImageRows& image : images) {
        if (image.first_row + image.rows > rows) throw std::runtime_error("Inkling 2: una imagen se sale del paso");
        input.add_op(ink_op("ink_put_rows"), kHidden).in({image.tensor}).set("rows", image.rows).set("first_row", image.first_row);
    }
    out.push_back(std::move(input));
    if (effective) effective->assign(1, -1);

    std::vector<std::string> blocks, pre_blocks, previous;
    const uint32_t span = s.loop_end - s.loop_start;
    for (uint32_t e = 0; e < s.effective_layers(); ++e) {
        const uint32_t l = layer_of(e), pass = pass_of(e);
        const bool in_loop = s.looped(l) && e >= s.loop_start && e < s.loop_start + s.passes * span;
        if (in_loop && l == s.loop_start) {
            CommandBuffer edge;
            if (pass == 0) {
                pre_blocks = blocks;
                edge.add_op(ink_op("ink_copy"), S("pre_h")).in({kHidden}).set("rows", rows);
            } else {
                // Los mensajes salen de los estados de la pasada anterior menos el primero (el que
                // añade la entrada del bucle, igual en todas) y de su salida.
                previous.assign(blocks.begin() + pre_blocks.size() + 1, blocks.end());
                edge.add_op(ink_op("ink_copy"), S("prev_h")).in({kHidden}).set("rows", rows);
                edge.add_op(ink_op("ink_copy"), kHidden).in({S("pre_h")}).set("rows", rows);
                blocks = pre_blocks;
            }
            out.push_back(std::move(edge));
            if (effective) effective->push_back(-1);
        }
        out.push_back(layer(e, rows, position, blocks, previous, in_loop && pass > 0));
        if (effective) effective->push_back(int32_t(e));
    }

    // Cabeza, los últimos tokens (normalmente uno).
    const uint32_t heads = std::min(logit_rows_, rows);
    CommandBuffer head;
    auto& final_res = head.add_op(ink_op("ink_block_res"), S("final"));
    final_res.in({W("res.final_query"), kHidden});
    for (const std::string& st : blocks) final_res.inputs.push_back(st);
    final_res.set("rows", heads).set("first_row", rows - heads).set("eps", 1e-6f);
    head.add_op(ink_op("ink_rmsnorm"), S("final_n")).in({S("final"), W("final_norm.weight")}).set("rows", heads).set("eps", s.eps);
    head.add_matmul(kLogits, S("final_n"), W("lm_head.weight"));
    head.commands().back().set("seq_len", heads);
    if (s.logit_cap > 0) head.add_softcap(kLogits, kLogits, s.logit_cap);
    out.push_back(std::move(head));
    if (effective) effective->push_back(-1);
    return out;
}

void Inkling2Model::run(Engine& engine, const std::vector<CommandBuffer>& commands) {
    for (const CommandBuffer& cb : commands) engine.execute(cb);
}

} // namespace helios
