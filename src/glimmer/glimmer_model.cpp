// El grafo de Muse Glimmer 1.5. Ver glimmer_model.hpp.

#include "glimmer_model.hpp"
#include "kernels.hpp"
#include "kernels_glimmer.hpp"
#include "optype.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace helios {

namespace {

constexpr uint32_t kFlashSplits = 64;   // como en el camino general (graph_builder_internal.hpp)

std::string S(const char* name) { return std::string("_glim.") + name; }
std::string W(uint32_t layer, const char* name) { return "text.layer" + std::to_string(layer) + "." + name; }
OpTypeID glim_op(const char* name) { return OpTypeRegistry::instance().get_id(name); }

// Los búferes que se ven con las filas del paso.
const char* const kPerRow[] = {"h", "n", "o", "q", "k", "v", "gate", "attn", "mlp_gate", "mlp_up"};

}  // namespace

GlimmerShape GlimmerShape::read(const ModelConfig& c) {
    if (c.get<std::string>("text_family", "") != "muse_glimmer") throw std::runtime_error("el HNF no es de Muse Glimmer");
    const auto real = [&](const char* key) {
        const double v = c.get<double>(key, NAN);
        if (std::isnan(v)) throw std::runtime_error(std::string("Glimmer: al HNF le falta ") + key);
        return float(v);
    };
    GlimmerShape s;
    s.layer_types = c.get<std::string>("layer_types", "");
    s.layers = uint32_t(s.layer_types.size());
    s.hidden = c.hidden_size();
    s.heads = c.num_attention_heads();
    s.kv_heads = c.num_key_value_heads();
    s.head_dim = c.head_dim();
    s.inner = c.intermediate_size();
    s.vocab = c.vocab_size();
    s.window = uint32_t(c.get<int64_t>("sliding_window", 0));
    s.eps = float(c.rms_norm_eps());
    s.rope_theta = float(c.rope_theta());
    s.post_eps = real("post_norm_eps");
    s.norm_offset = real("layer_norm_weight_offset");
    s.q_scale = real("q_scale");
    s.logit_scale = real("output_multiplier");
    s.logit_cap = real("final_logit_softcapping");
    if (!s.layers || s.layers != c.num_hidden_layers() || s.layer_types.find_first_not_of("sg") != std::string::npos ||
        !s.window || !s.kv_heads || s.heads % s.kv_heads || s.hidden % 256 || s.inner % 256 || !s.head_dim ||
        (s.heads * s.head_dim) % 256 || !s.vocab || s.eps <= 0 || s.rope_theta <= 0 || s.logit_cap <= 0) {
        throw std::runtime_error("Glimmer: la configuración del HNF no es válida");
    }
    return s;
}

void GlimmerModel::prepare(Engine& engine, uint32_t max_rows, uint32_t logit_rows) {
    max_rows_ = max_rows;
    logit_rows_ = std::max(1u, std::min(logit_rows, max_rows));
    const uint32_t R = max_rows, H = shape_.hidden, Q = shape_.heads * shape_.head_dim, KV = shape_.kv_heads * shape_.head_dim;
    const auto alloc = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        engine.tensors().allocate_and_register(name, shape, type);
    };
    alloc(S("h@"), {R, H}, dtype::FP32());
    for (const auto& [name, width] : {std::pair<const char*, uint32_t>{"n@", H}, {"o@", H}, {"q@", Q}, {"k@", KV}, {"v@", KV},
                                      {"gate@", Q}, {"attn@", Q}, {"mlp_gate@", shape_.inner}, {"mlp_up@", shape_.inner}}) {
        alloc(S(name), {R, width}, dtype::FP16());
    }
    // Lo compartido por las matrices de una subcapa, y la salida de la atención o de la MLP antes de su última matriz.
    alloc(S("in"), {uint32_t(kernels::fq4_input_bytes(int(R), int(std::max({H, Q, shape_.inner}))))}, dtype::INT8());
    alloc(S("logits@"), {logit_rows_, shape_.vocab}, dtype::FP16());
    if (!captured_.empty()) alloc(S("captured@"), {R, H * uint32_t(captured_.size())}, dtype::FP16());
    alloc(S("flash"), {uint32_t(kernels::attention_flash_decode_workspace_bytes(int(shape_.heads), int(shape_.head_dim), int(kFlashSplits)) / sizeof(float))},
          dtype::FP32());
    if (few_rows(std::min(max_rows, 2u)))
        alloc(S("few"), {uint32_t(kernels::glimmer_few_rows_workspace_bytes(int(shape_.heads)))}, dtype::INT8());
    set_rows(engine, max_rows);
}

bool GlimmerModel::few_rows(uint32_t rows) const {
    static const bool off = std::getenv("HELIOS_GLIMMER_ATENCION_PREFILL") != nullptr;   // para comparar
    return !off && rows > 1 && kernels::glimmer_few_rows_fits(int(rows), int(shape_.heads), int(shape_.kv_heads), int(shape_.head_dim));
}

// Los kernels sacan las filas de la forma: cada paso ve los búferes con las suyas.
void GlimmerModel::set_rows(Engine& engine, uint32_t rows) const {
    if (rows == 0 || rows > max_rows_) throw std::runtime_error("Glimmer: paso de más filas que los búferes");
    const auto view = [&](const std::string& name, uint32_t n) {
        const TensorInfo& whole = engine.tensors().at(name + "@");
        if (engine.tensors().exists(name)) engine.tensors().remove(name);
        engine.tensors().register_external(name, whole.ptr, {n, whole.shape[1]}, whole.dtype);
    };
    for (const char* name : kPerRow) view(S(name), rows);
    view(kLogits, std::min(rows, logit_rows_));
    if (!captured_.empty()) view(kCaptured, rows);
}

CommandBuffer GlimmerModel::input(Engine& engine, const std::string& tokens, uint32_t rows) const {
    CommandBuffer cb = embed(engine, tokens, rows);
    cb.append(normalize(engine, rows));
    return cb;
}

CommandBuffer GlimmerModel::embed(Engine& engine, const std::string& tokens, uint32_t rows) const {
    set_rows(engine, rows);
    CommandBuffer cb;
    cb.add_embedding(kEmbedded, tokens, "text.token_embedding.weight");
    return cb;
}

CommandBuffer GlimmerModel::normalize(Engine& engine, uint32_t rows) const {
    set_rows(engine, rows);
    CommandBuffer cb;
    cb.add_op(glim_op("ink_rmsnorm"), kHidden).in({kEmbedded}).set("rows", rows).set("eps", shape_.eps);
    return cb;
}

void GlimmerModel::layer(CommandBuffer& cb, Engine& engine, uint32_t l, uint32_t rows, uint32_t position, const Cache& cache) const {
    const GlimmerShape& s = shape_;
    const bool global = s.global(l), one = rows == 1;
    const auto norm = [&](const char* weight) {
        cb.add_op(glim_op("glim_norm"), S("n")).in({kHidden, W(l, weight)}).set("eps", s.eps).set("offset", s.norm_offset);
    };
    const auto add = [&](const char* weight) {
        cb.add_op(glim_op("glim_add_norm"), kHidden).in({S("o"), W(l, weight)}).set("eps", s.post_eps).set("offset", s.norm_offset);
    };
    const auto quantize = [&](const char* x) { cb.add_op(glim_op("fq4_input"), S("in")).in({S(x)}); };
    const auto matmul = [&](const char* out, const char* weight) {
        cb.add_op(glim_op("matmul_fq4"), S(out)).in({S("in"), W(l, weight)});
    };

    norm("ln_attn_in.weight");
    quantize("n");
    matmul("q", "attn.q_proj.weight");
    matmul("k", "attn.k_proj.weight");
    matmul("v", "attn.v_proj.weight");
    matmul("gate", "attn.gate.weight");
    for (const auto& [name, heads] : {std::pair<const char*, uint32_t>{"q", s.heads}, {"k", s.kv_heads}}) {
        cb.add_rmsnorm_no_weight(S(name), S(name), s.eps, s.head_dim);
        if (global) continue;
        cb.add_rope(S(name), S(name), s.rope_theta, s.head_dim, position);
        auto& rope = cb.commands().back();
        rope.set("num_heads", heads).set("seq_len", rows);
        if (one) rope.set("device_pos", 1u);
    }
    const std::string k = cache.prefix + ".layer" + std::to_string(l) + ".k", v = cache.prefix + ".layer" + std::to_string(l) + ".v";
    const uint32_t slots = engine.tensors().at(k).shape[1], window = global ? 0 : s.window;
    if (slots < cache.max_context && slots < window + rows) throw std::runtime_error("Glimmer: el anillo de la K/V no da para la tanda");
    cb.add_kv_cache_update(k, v, S("k"), S("v"), position, slots, s.kv_heads, s.head_dim, rows);
    if (one) cb.commands().back().set("device_pos", 1u);

    // q se normaliza a 1 y el modelo la multiplica por q_scale: va en la escala de la atención.
    const float scale = s.q_scale / std::sqrt(float(s.head_dim));
    if (one) {
        cb.add_attention_cached(S("attn"), S("q"), k, v, s.heads, s.kv_heads, s.head_dim, position + 1, cache.max_context, window);
        auto& a = cb.commands().back();
        a.set("scale", scale).set("device_pos", 1u).set("cache_slots", slots);
        if (engine.config().attention.flash_decode) a.in(S("flash")).set("flash_splits", kFlashSplits);
    } else if (few_rows(rows)) {
        cb.add_op(glim_op("glim_attention"), S("attn")).in({S("q"), k, v, S("few")}).set("past_len", position).set("scale", scale).set("window", window);
    } else {
        cb.add_op(op::ATTENTION_PREFILL_CACHED(), S("attn")).in({S("q"), k, v}).set("num_heads", s.heads)
            .set("num_kv_heads", s.kv_heads).set("head_dim", s.head_dim).set("scale", scale).set("seq_len", rows)
            .set("past_len", position).set("max_seq_len", cache.max_context).set("cache_slots", slots).set("window_size", window);
    }
    cb.add_op(glim_op("sigmoid_mul"), S("attn")).in({S("attn"), S("gate")}).set("count", rows * s.heads * s.head_dim);
    quantize("attn");
    matmul("o", "attn.o_proj.weight");
    add("ln_attn_post.weight");

    norm("ln_mlp_in.weight");
    quantize("n");
    matmul("mlp_gate", "mlp.gate.weight");
    matmul("mlp_up", "mlp.up.weight");
    cb.add_op(op::SILU_MUL(), S("mlp_up")).in({S("mlp_gate"), S("mlp_up")});
    quantize("mlp_up");
    matmul("o", "mlp.down.weight");
    add("ln_mlp_post.weight");
    for (uint32_t slot = 0; slot < captured_.size(); ++slot)
        if (captured_[slot] == l) cb.add_op(glim_op("glim_capture"), kCaptured).in({kHidden}).set("slot", slot);
}

CommandBuffer GlimmerModel::layers(Engine& engine, uint32_t first, uint32_t end, uint32_t rows, uint32_t position,
                                   const Cache& cache) const {
    set_rows(engine, rows);
    CommandBuffer cb;
    for (uint32_t l = first; l < end; ++l) layer(cb, engine, l, rows, position, cache);
    return cb;
}

CommandBuffer GlimmerModel::head(Engine& engine, uint32_t rows) const {
    set_rows(engine, rows);
    CommandBuffer cb;
    // La norma final lleva su peso tal cual, sin el desplazamiento de las otras.
    cb.add_op(glim_op("glim_norm"), S("n")).in({kHidden, "text.final_norm.weight"}).set("eps", shape_.eps).set("offset", 0.0f);
    cb.add_op(glim_op("fq4_input"), S("in")).in({S("n")}).set("first_row", rows - std::min(rows, logit_rows_));
    cb.add_op(glim_op("matmul_fq4"), kLogits).in({S("in"), "text.lm_head.weight"});
    cb.add_scale(kLogits, kLogits, shape_.logit_scale);
    cb.add_softcap(kLogits, kLogits, shape_.logit_cap);
    return cb;
}

}  // namespace helios
