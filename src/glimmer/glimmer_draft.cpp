// El grafo del borrador de Muse Glimmer 1.5. Ver glimmer_draft.hpp; la referencia es tools/glimmer/glimmer_draft_ref.py.

#include "glimmer_draft.hpp"

#include "kernels.hpp"
#include "kernels_glimmer.hpp"
#include "optype.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace helios {

namespace {

std::string S(const char* name) { return std::string("_draft.") + name; }
std::string W(uint32_t layer, const char* name) { return "draft.layer" + std::to_string(layer) + "." + name; }
OpTypeID op_id(const char* name) { return OpTypeRegistry::instance().get_id(name); }
std::string ring(const std::string& prefix, uint32_t layer, const char* what) {
    return prefix + ".draft" + std::to_string(layer) + "." + what;
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("borrador de Glimmer, ") + what + ": " + cudaGetErrorString(error));
}

}  // namespace

std::optional<DraftShape> DraftShape::read(const HnfLoader& loader, const GlimmerShape& text) {
    const ModelConfig& c = loader.config();
    if (c.get<std::string>("draft_family", "") != "dflash2") return std::nullopt;
    const auto number = [&](const char* key) { return uint32_t(c.get<int64_t>(key, 0)); };
    DraftShape s;
    s.layers = number("draft_layers");
    s.heads = number("draft_heads");
    s.kv_heads = number("draft_kv_heads");
    s.head_dim = number("draft_head_dim");
    s.inner = number("draft_intermediate");
    s.window = number("draft_sliding_window");
    s.block = number("draft_block");
    s.conv_group = number("draft_conv_group");
    s.conv_taps = number("draft_conv_taps");
    s.rank = number("draft_selector_rank");
    s.top_k = number("draft_selector_top_k");
    s.mask = int32_t(c.get<int64_t>("draft_mask_token_id", -1));
    s.eps = float(c.get<double>("draft_norm_eps", 0));
    s.rope_theta = float(c.get<double>("draft_rope_theta", 0));
    std::stringstream list(c.get<std::string>("draft_target_layers", ""));
    for (std::string item; std::getline(list, item, ',');) s.targets.push_back(uint32_t(std::stoul(item)));
    // La atención es la flash de cabezas de 128.
    if (!s.layers || !s.kv_heads || s.heads % s.kv_heads || s.head_dim != 128 || s.inner % 256 || !s.inner || !s.window || s.block < 2 ||
        !s.conv_group || text.hidden % s.conv_group || !s.conv_taps || !s.rank || !s.top_k || s.mask < 0 || s.mask >= int32_t(text.vocab) ||
        s.eps <= 0 || s.rope_theta <= 0 || s.targets.empty() || !std::is_sorted(s.targets.begin(), s.targets.end()) ||
        s.targets.back() >= text.layers) {
        throw std::runtime_error("Glimmer: la configuración del borrador del HNF no es válida");
    }
    return s;
}

GlimmerDraft::~GlimmerDraft() {
    if (host_) cudaFreeHost(host_);
}

bool GlimmerDraft::few_rows() const {
    return kernels::glimmer_few_rows_fits(int(shape_.block), int(shape_.heads), int(shape_.kv_heads), int(shape_.head_dim));
}

uint64_t GlimmerDraft::session_bytes() const {
    return uint64_t(shape_.layers) * 2 * (shape_.window + shape_.block) * shape_.kv_heads * shape_.head_dim * sizeof(uint16_t);
}

uint64_t GlimmerDraft::working_bytes(uint32_t max_rows) const {
    // Lo capturado de una tanda de prefill, su trozo en INT8, las filas del bloque y sus logits.
    const uint64_t H = text_.hidden, wide = H * shape_.targets.size(), T = shape_.block, S = kSlice;
    return max_rows * wide * 2 + kernels::fq4_input_bytes(int(S), int(wide)) + S * (H + 2 * shape_.kv_heads * shape_.head_dim) * 2 +
           T * (H * 8 + 2 * shape_.heads * shape_.head_dim * 2 + shape_.inner * 4 + text_.vocab * 2 + 4 * H) +
           (few_rows() ? kernels::glimmer_few_rows_workspace_bytes(int(shape_.heads)) : 0);
}

void GlimmerDraft::prepare(Engine& engine, Engine* secondary, uint32_t boundary) {
    engine_ = &engine;
    secondary_ = secondary && boundary <= shape_.targets.back() ? secondary : nullptr;
    boundary_ = boundary;
    const uint32_t H = text_.hidden, T = shape_.block, P = T - 1, wide = H * uint32_t(shape_.targets.size());
    const uint32_t Q = shape_.heads * shape_.head_dim, KV = shape_.kv_heads * shape_.head_dim;
    const auto alloc = [&](const char* name, std::vector<uint32_t> shape, DTypeID type) {
        engine.tensors().allocate_and_register(S(name), shape, type);
    };
    alloc("tokens", {1, T}, dtype::INT32());
    alloc("proposed", {P}, dtype::INT32());
    alloc("ctx@", {kSlice, H}, dtype::FP16());
    alloc("k@", {kSlice, KV}, dtype::FP16());
    alloc("v@", {kSlice, KV}, dtype::FP16());
    alloc("in", {uint32_t(std::max(kernels::fq4_input_bytes(int(kSlice), int(wide)), kernels::fq4_input_bytes(int(T), int(std::max(Q, shape_.inner)))))},
          dtype::INT8());
    alloc("h", {T, H}, dtype::FP32());
    for (const char* name : {"n", "x", "o"}) alloc(name, {T, H}, dtype::FP16());
    alloc("delta", {T, 2 * shape_.conv_taps * (H / shape_.conv_group)}, dtype::FP16());
    alloc("q", {T, Q}, dtype::FP16());
    alloc("attn", {T, Q}, dtype::FP16());
    alloc("gate", {T, shape_.inner}, dtype::FP16());
    if (few_rows()) alloc("few", {uint32_t(kernels::glimmer_few_rows_workspace_bytes(int(shape_.heads)))}, dtype::INT8());
    alloc("up", {T, shape_.inner}, dtype::FP16());
    alloc("logits", {P, text_.vocab}, dtype::FP16());
    alloc("cand", {P, shape_.top_k}, dtype::INT32());
    alloc("points", {P, shape_.top_k}, dtype::FP32());
    alloc("state", {P, shape_.rank}, dtype::FP16());
    engine.tensors().register_external(S("tail"), static_cast<uint16_t*>(engine.tensors().at(kFinal).ptr) + H, {P, H}, dtype::FP16());
    if (secondary_) check(cudaHostAlloc(&host_, size_t(kSlice) * wide * sizeof(uint16_t), cudaHostAllocPortable), "reservar el cruce");
}

void GlimmerDraft::open_session(const std::string& prefix) {
    for (uint32_t l = 0; l < shape_.layers; ++l)
        for (const char* what : {"k", "v"}) {
            const std::string name = ring(prefix, l, what);
            engine_->tensors().allocate_and_register(name, {1, shape_.window + shape_.block, shape_.kv_heads, shape_.head_dim}, dtype::FP16());
            const TensorInfo& t = engine_->tensors().at(name);
            check(cudaMemset(t.ptr, 0, t.size_bytes), "vaciar el anillo");
        }
}

void GlimmerDraft::close_session(const std::string& prefix) {
    if (pending_.prefix == prefix) pending_.rows = 0;
    for (uint32_t l = 0; l < shape_.layers; ++l)
        for (const char* what : {"k", "v"}) engine_->tensors().remove(ring(prefix, l, what));
}

void GlimmerDraft::captured(const std::string& prefix, uint32_t position, uint32_t rows) {
    pending_.prefix = prefix;
    pending_.position = position;
    pending_.rows = 0;
    pending_.total = rows;
}

void GlimmerDraft::trim(const std::string& prefix, uint32_t position) {
    if (pending_.prefix != prefix) return;
    pending_.rows = position > pending_.position ? std::min(position - pending_.position, pending_.total) : 0;
}

void GlimmerDraft::view(const std::string& name, uint32_t rows) {
    const TensorInfo& whole = engine_->tensors().at(name + "@");
    if (engine_->tensors().exists(name)) engine_->tensors().remove(name);
    engine_->tensors().register_external(name, whole.ptr, {rows, whole.shape[1]}, whole.dtype);
}

// Las columnas de las capas de la segunda GPU, que son las últimas.
void GlimmerDraft::bring_captured(uint32_t first, uint32_t rows) {
    if (!secondary_) return;
    const size_t H = text_.hidden, pitch = H * shape_.targets.size() * sizeof(uint16_t);
    const size_t slot = size_t(std::lower_bound(shape_.targets.begin(), shape_.targets.end(), boundary_) - shape_.targets.begin());
    const size_t left = slot * H * sizeof(uint16_t), offset = first * pitch + left;
    const std::string name = std::string(GlimmerModel::kCaptured) + "@";
    secondary_->activate();
    check(cudaMemcpy2DAsync(host_, pitch - left, static_cast<char*>(secondary_->tensors().at(name).ptr) + offset, pitch, pitch - left, rows,
                            cudaMemcpyDeviceToHost, secondary_->config().stream), "bajar lo capturado");
    secondary_->sync();
    engine_->activate();
    check(cudaMemcpy2DAsync(static_cast<char*>(engine_->tensors().at(name).ptr) + offset, pitch, host_, pitch - left, pitch - left, rows,
                            cudaMemcpyHostToDevice, engine_->config().stream), "subir lo capturado");
    engine_->sync();
}

void GlimmerDraft::flush() {
    const auto todo = pending_;
    pending_.rows = pending_.total = 0;
    // De una tanda más larga que la ventana solo queda el final.
    for (uint32_t done = todo.rows > shape_.window ? todo.rows - shape_.window : 0; done < todo.rows;) {
        const uint32_t rows = std::min(kSlice, todo.rows - done);
        bring_captured(done, rows);
        CommandBuffer cb = context(done, rows);
        for (uint32_t l = 0; l < shape_.layers; ++l) cb.append(context_layer(l, rows, todo.position + done, todo.prefix));
        engine_->execute(cb);
        done += rows;
    }
}

void GlimmerDraft::propose(const std::string& prefix, uint32_t position, int32_t token, int32_t* out) {
    std::vector<int32_t> ids(shape_.block, shape_.mask);
    ids[0] = token;
    check(cudaMemcpy(engine_->tensors().at(S("tokens")).ptr, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "subir el bloque");
    CommandBuffer cb = input();
    for (uint32_t l = 0; l < shape_.layers; ++l) cb.append(block_layer(l, position, prefix));
    cb.append(head());
    engine_->execute(cb);
    engine_->sync();
    check(cudaMemcpy(out, engine_->tensors().at(kProposed).ptr, (shape_.block - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost), "leer las propuestas");
}

CommandBuffer GlimmerDraft::context(uint32_t first, uint32_t rows) {
    if (rows == 0 || rows > kSlice) throw std::runtime_error("borrador de Glimmer: trozo de contexto de más filas que sus búferes");
    view(kContext, rows);
    const TensorInfo& whole = engine_->tensors().at(std::string(GlimmerModel::kCaptured) + "@");
    if (engine_->tensors().exists(S("captured"))) engine_->tensors().remove(S("captured"));
    engine_->tensors().register_external(S("captured"), static_cast<uint16_t*>(whole.ptr) + size_t(first) * whole.shape[1], {rows, whole.shape[1]}, dtype::FP16());
    CommandBuffer cb;
    cb.add_op(op_id("fq4_input"), S("in")).in({S("captured")});
    cb.add_op(op_id("matmul_fq4"), kContext).in({S("in"), "draft.context_proj.weight"});
    cb.add_op(op_id("glim_norm"), kContext).in({kContext, "draft.context_norm.weight"}).set("eps", shape_.eps).set("offset", 0.0f);
    return cb;
}

namespace {

// k y v de `rows` filas, desde la entrada ya en INT8, y a los puestos `slot`… de la K/V, que da la vuelta en `slots`.
void write_kv(CommandBuffer& cb, const DraftShape& s, uint32_t l, uint32_t rows, uint32_t position, uint32_t slot, uint32_t slots,
              const std::string& prefix) {
    cb.add_op(op_id("matmul_fq4"), S("k")).in({S("in"), W(l, "attn.k_proj.weight")});
    cb.add_op(op_id("matmul_fq4"), S("v")).in({S("in"), W(l, "attn.v_proj.weight")});
    cb.add_op(op_id("glim_norm"), S("k")).in({S("k"), W(l, "attn.k_norm.weight")}).set("eps", s.eps).set("offset", 0.0f);
    cb.add_rope(S("k"), S("k"), s.rope_theta, s.head_dim, position);
    cb.commands().back().set("num_heads", s.kv_heads).set("seq_len", rows);
    cb.add_kv_cache_update(ring(prefix, l, "k"), ring(prefix, l, "v"), S("k"), S("v"), slot, slots, s.kv_heads, s.head_dim, rows);
}

}  // namespace

CommandBuffer GlimmerDraft::context_layer(uint32_t l, uint32_t rows, uint32_t position, const std::string& prefix) {
    view(S("k"), rows);
    view(S("v"), rows);
    CommandBuffer cb;
    // La misma entrada para todas las capas, en INT8 una vez.
    if (l == 0) cb.add_op(op_id("fq4_input"), S("in")).in({kContext});
    write_kv(cb, shape_, l, rows, position, position, shape_.window, prefix);
    return cb;
}

CommandBuffer GlimmerDraft::input() {
    CommandBuffer cb;
    // El embebido del modelo grande, sin su norma.
    cb.add_embedding(S("n"), S("tokens"), "text.token_embedding.weight");
    cb.add_op(op_id("draft_widen"), kHidden).in({S("n")});
    return cb;
}

CommandBuffer GlimmerDraft::block_layer(uint32_t l, uint32_t position, const std::string& prefix) {
    const DraftShape& s = shape_;
    view(S("k"), s.block);
    view(S("v"), s.block);
    CommandBuffer cb;
    const auto quantize = [&](const char* x) { cb.add_op(op_id("fq4_input"), S("in")).in({S(x)}); };
    const auto matmul = [&](const char* out, const char* weight) { cb.add_op(op_id("matmul_fq4"), S(out)).in({S("in"), W(l, weight)}); };
    // Cada subcapa va entre dos convoluciones, cuyos coeficientes salen de su entrada.
    const auto conv = [&](const char* which, uint32_t side, const char* from, const std::string& to) {
        cb.add_op(op_id("draft_conv"), to).in({S(from), S("delta"), W(l, which) + ".base"}).set("side", side).set("group", s.conv_group);
    };
    const auto open = [&](const char* norm, const char* which) {
        cb.add_op(op_id("glim_norm"), S("n")).in({kHidden, W(l, norm)}).set("eps", s.eps).set("offset", 0.0f);
        cb.add_matmul(S("delta"), S("n"), W(l, which) + ".proj.weight");
        conv(which, 0, "n", S("x"));
        quantize("x");
    };

    open("ln_attn_in.weight", "attn_conv");
    matmul("q", "attn.q_proj.weight");
    cb.add_op(op_id("glim_norm"), S("q")).in({S("q"), W(l, "attn.q_norm.weight")}).set("eps", s.eps).set("offset", 0.0f);
    cb.add_rope(S("q"), S("q"), s.rope_theta, s.head_dim, position);
    cb.commands().back().set("num_heads", s.heads).set("seq_len", s.block);
    // El bloque va detrás de lo que hay en el anillo: todo lo que se ve queda seguido.
    const uint32_t seen = std::min(position, s.window);
    write_kv(cb, s, l, s.block, position, seen, s.window + s.block, prefix);
    if (few_rows())
        cb.add_op(op_id("glim_attention"), S("attn")).in({S("q"), ring(prefix, l, "k"), ring(prefix, l, "v"), S("few")}).set("past_len", seen)
            .set("scale", 1.0f / std::sqrt(float(s.head_dim))).set("full", 1u);
    else
        cb.add_op(op_id("draft_attention"), S("attn")).in({S("q"), ring(prefix, l, "k"), ring(prefix, l, "v")}).set("keys", seen + s.block);
    quantize("attn");
    matmul("o", "attn.o_proj.weight");
    conv("attn_conv", 1, "o", kHidden);

    open("ln_attn_out.weight", "mlp_conv");
    matmul("gate", "mlp.gate.weight");
    matmul("up", "mlp.up.weight");
    cb.add_op(op::SILU_MUL(), S("up")).in({S("gate"), S("up")});
    quantize("up");
    matmul("o", "mlp.down.weight");
    conv("mlp_conv", 1, "o", kHidden);
    return cb;
}

CommandBuffer GlimmerDraft::head() {
    CommandBuffer cb;
    cb.add_op(op_id("glim_norm"), kFinal).in({kHidden, "draft.final_norm.weight"}).set("eps", shape_.eps).set("offset", 0.0f);
    // La primera fila es el token que ya se conoce.
    cb.add_op(op_id("fq4_input"), S("in")).in({kFinal}).set("first_row", 1u);
    cb.add_op(op_id("matmul_fq4"), S("logits")).in({S("in"), "text.lm_head.weight"});
    cb.add_op(op_id("draft_topk"), kCandidates).in({S("logits")}).set("values", std::string(kPoints));
    cb.add_matmul(S("state"), S("tail"), "draft.selector.hidden_proj.weight");
    cb.add_op(op_id("draft_select"), kProposed)
        .in({S("tokens"), kCandidates, kPoints, S("state"), "draft.selector.predecessor", "draft.selector.successor"});
    return cb;
}

}  // namespace helios
