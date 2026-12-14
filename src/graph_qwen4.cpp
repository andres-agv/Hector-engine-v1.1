// src/graph_qwen4.cpp
// ============================================================================
// QWEN4 MOE: HYPER-CONNECTIONS Y PLE DE N-GRAMAS EN EL GRAFO
// ============================================================================
//
// El Qwen4 es el Qwen3.6 (DeltaNet y atención con puerta, MoE con experto compartido) con dos
// piezas que cambian el flujo de todas las capas:
//
//   - Hyper-connections: el residual son hc_count corrientes del ancho del modelo. Antes de
//     cada bloque, un mezclador lee las corrientes y deja la entrada del bloque en `normed`,
//     ya normalizada (sustituye a la norma de entrada); después, la salida del bloque entra
//     en cada corriente con su peso. El último mezclador hace de norma final.
//   - PLE de n-gramas, en una capa lineal: un embedding de bigramas y trigramas del token,
//     de una tabla que vive fuera de la VRAM, que se suma a las corrientes por una puerta y
//     una convolución dilatada con memoria.
//
// Los kernels están en kernels/hyper_conn.cu. La capa la compone Qwen4GraphBuilder::build_layer
// (graph_qwen4.hpp) con los bloques del camino general; la referencia, modeling_qwen4_moe.py de
// transformers.

#include "graph_qwen4.hpp"

#include <cstdlib>
#include "../kernels/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

namespace {

std::vector<int64_t> integer_list(const ModelConfig& config, const std::string& key) {
    std::vector<int64_t> values;
    const std::string text = config.get<std::string>(key, "");
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find(',', at);
        if (end == std::string::npos) end = text.size();
        values.push_back(std::stoll(text.substr(at, end - at)));
        at = end + 1;
    }
    return values;
}

} // namespace

Qwen4GraphBuilder GraphBuilder::qwen4() { return Qwen4GraphBuilder(*this); }

CommandBuffer GraphBuilder::build_mtp(Engine& engine, const ModelConfig& config, const ArchDescriptor& arch,
                                      const std::string& kv_prefix, uint32_t cache_position, uint32_t max_cache_len,
                                      uint32_t seq_len) {
    set_active_scratch_shape(engine, 1, seq_len);
    TensorInfo* tokens = engine.tensors().get(S("mtp_tokens"));
    if (!tokens) throw std::runtime_error("GraphBuilder: sin scratch del MTP");
    tokens->shape = {1, seq_len};
    const KVCacheParams cache{kv_prefix, cache_position, max_cache_len};
    CommandBuffer cb;
    qwen4().build_mtp(cb, config, arch, seq_len, cache_position, &cache);
    return cb;
}

// Lo que traen las propiedades del HNF y las formas de los tensores.
// El indexador QSA, si el HNF trae sus pesos (attn.indexer.*) en las capas de atención.
// HELIOS_QSA=no lo apaga: la atención mira entonces todo el contexto, para compararlo.
void Qwen4GraphBuilder::detect_qsa(const TensorLookup& tensors, const std::string& prefix, const ModelConfig& config,
                                   ArchDescriptor& arch) {
    if (const char* off = getenv("HELIOS_QSA"); off && std::string(off) == "no") return;
    const uint32_t budget = uint32_t(config.get<int64_t>("indexer_budget", 0));
    const uint32_t ratio = uint32_t(config.get<int64_t>("indexer_compress_ratio", 0));
    const uint32_t heads = uint32_t(config.get<int64_t>("indexer_n_heads", 0));
    const uint32_t dim = uint32_t(config.get<int64_t>("indexer_head_dim", 0));
    bool any = false;
    for (uint32_t l = 0; l < arch.num_layers; ++l) {
        if (arch.is_linear(l)) continue;
        const TensorInfo* qk = tensors.get(prefix + ".layer" + std::to_string(l) + ".attn.indexer.qk.weight");
        if (!qk) {
            if (any) throw std::runtime_error("el indexador QSA falta en la capa " + std::to_string(l));
            return;
        }
        if (qk->shape.size() != 2 || qk->shape[0] != (heads + 1) * dim) {
            throw std::runtime_error("el indexador QSA no cuadra con indexer_n_heads e indexer_head_dim");
        }
        any = true;
    }
    if (!any) return;
    if (budget == 0 || ratio == 0 || budget % ratio || dim == 0 || dim > 1024 || heads == 0) {
        throw std::runtime_error("la configuración del indexador QSA no es válida");
    }
    arch.qsa_budget = budget;
    arch.qsa_ratio = ratio;
    arch.qsa_heads = heads;
    arch.qsa_dim = dim;
}

void Qwen4GraphBuilder::detect(const TensorLookup& tensors, const std::string& prefix, const ModelConfig& config,
                               ArchDescriptor& arch) {
    const auto shape = [&](const std::string& name) -> const std::vector<uint32_t>& {
        const TensorInfo* t = tensors.get(prefix + "." + name);
        if (!t) throw std::runtime_error("falta " + prefix + "." + name);
        return t->shape;
    };
    // Las normas de cada bloque van dentro de sus mezcladores (hc_attn, hc_mlp).
    arch.pre_attn_norm = "hc_attn.norm";
    arch.post_attn_norm = "hc_mlp.norm";
    arch.hc_width = config.hidden_size();
    arch.hc_lowrank = shape("layer0.hc_attn.down.weight")[0];
    if (shape("layer0.hc_attn.up.weight")[0] != arch.hc_count * arch.hc_width ||
        shape("layer0.hc_attn.inject.weight")[0] != arch.hc_count) {
        throw std::runtime_error("las hyper-connections no cuadran con hc_count");
    }
    detect_qsa(tensors, prefix, config, arch);
    // La capa MTP, si el HNF la trae (hnf10 convert --mtp). HELIOS_MTP=no la deja fuera.
    const char* mtp = getenv("HELIOS_MTP");
    if (tensors.get(prefix + ".mtp.fc_hidden.weight") && !(mtp && std::string(mtp) == "no")) {
        if (arch.has_qsa() && !tensors.get(prefix + ".mtp.attn.indexer.qk.weight")) {
            throw std::runtime_error("la capa MTP no trae su indexador QSA");
        }
        arch.mtp_layer = arch.num_layers;
    }
    arch.ple_layer = (int32_t)config.get<int64_t>("ple_layer", -1);
    if (!arch.has_ple()) return;
    if (!arch.is_linear(uint32_t(arch.ple_layer))) throw std::runtime_error("la PLE solo va en una capa lineal");
    arch.ple_ngram = (uint32_t)config.get<int64_t>("ple_ngram_size", 0);
    const uint32_t per = (uint32_t)config.get<int64_t>("ple_heads_per_ngram", 0);
    arch.ple_heads = (arch.ple_ngram - 1) * per;
    arch.ple_kernel = (uint32_t)config.get<int64_t>("ple_conv_kernel", 0);
    const std::vector<int64_t> mult = integer_list(config, "ple_layer_multipliers");
    const std::vector<int64_t> sizes = integer_list(config, "ple_head_vocab_sizes");
    const std::vector<int64_t> offsets = integer_list(config, "ple_head_offsets");
    const auto& table = shape("layer" + std::to_string(arch.ple_layer) + ".ple.ngram_table.weight");
    if (arch.ple_ngram < 2 || arch.ple_ngram > 4 || per == 0 || arch.ple_kernel < 2 || table.size() != 2 ||
        mult.size() != arch.ple_ngram || sizes.size() != arch.ple_heads || offsets.size() != arch.ple_heads) {
        throw std::runtime_error("la configuración de la PLE no es válida");
    }
    arch.ple_row = table[1];
    if (shape("layer" + std::to_string(arch.ple_layer) + ".ple.key.weight")[1] != arch.ple_dim()) {
        throw std::runtime_error("la tabla de la PLE no cuadra con su proyección");
    }
    arch.ple_params = {int32_t(arch.ple_ngram), int32_t(per),
                       int32_t(config.get<int64_t>("ple_eos_token_id", 0)),
                       int32_t(config.get<int64_t>("ple_image_token_id", 0))};
    for (int64_t m : mult) {
        arch.ple_params.push_back(int32_t(uint32_t(uint64_t(m))));
        arch.ple_params.push_back(int32_t(uint32_t(uint64_t(m) >> 32)));
    }
    for (int64_t s : sizes) arch.ple_params.push_back(int32_t(s));
    for (size_t h = 0; h < offsets.size(); ++h) {
        if (sizes[h] <= 0 || offsets[h] < 0 || offsets[h] + sizes[h] > int64_t(table[0])) {
            throw std::runtime_error("las cabezas de la PLE se salen de su tabla");
        }
        arch.ple_params.push_back(int32_t(offsets[h]));
    }
}

void Qwen4GraphBuilder::allocate_scratch(Engine& engine, const ArchDescriptor& arch, uint32_t B, uint32_t L) {
    const auto alloc = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        engine.tensors().allocate_and_register(S(name), shape, type);
        b_.scratch_names_.push_back(S(name));
    };
    const DTypeID half_type = arch.compute_dtype ? arch.compute_dtype : dtype::FP16();
    const uint32_t D = arch.hc_width, N = arch.hc_count;
    alloc("hc",        {B, L, N * D}, half_type);
    alloc("hc_normed", {B, L, N * D}, half_type);
    alloc("hc_low",    {B, L, arch.hc_lowrank}, half_type);
    alloc("hc_up",     {B, L, N * D}, half_type);
    alloc("hc_inj",    {B, L, N}, half_type);
    if (arch.has_mtp()) {
        // El MTP: las corrientes normalizadas y proyectadas (cuatro filas de D por token, por eso
        // cuatro dimensiones: el ajuste de forma de cada paso no las toca y la matriz lee D
        // columnas), el embedding del token siguiente y ese token.
        alloc("mtp_hn",     {B, L, N, D}, half_type);
        alloc("mtp_hf",     {B, L, N, D}, half_type);
        alloc("mtp_emb",    {B, L, D}, half_type);
        alloc("mtp_tokens", {B, L}, dtype::INT32());
    }
    if (arch.has_qsa()) {
        // El indexador QSA: sus consultas y su clave del paso, y las consultas ya rotadas en FP32.
        alloc("qsa_qk", {B, L, (arch.qsa_heads + 1) * arch.qsa_dim}, half_type);
        alloc("qsa_q",  {B, L, arch.qsa_heads * arch.qsa_dim}, dtype::FP32());
    }
    if (!arch.has_ple()) return;
    alloc("ple_ids",   {B, L, arch.ple_heads}, dtype::INT32());
    alloc("ple_emb",   {B, L, arch.ple_dim()}, half_type);
    alloc("ple_value", {B, L, D}, half_type);
    // Tres búferes anchos: la clave (que se normaliza en su sitio y, tras la puerta, guarda
    // la entrada de la convolución), el valor por corriente y la salida.
    for (const char* name : {"ple_key", "ple_gv", "ple_out"}) alloc(name, {B, L, N * D}, half_type);
    const uint32_t count = uint32_t(arch.ple_params.size());
    alloc("ple_params", {count}, dtype::INT32());
    if (cudaMemcpy(engine.tensors().get(S("ple_params"))->ptr, arch.ple_params.data(), count * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        throw std::runtime_error("GraphBuilder: no pude subir los enteros de la PLE");
    }
}

void Qwen4GraphBuilder::build_mixer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                    const std::string& base, bool inject, uint32_t seq_len) {
    const auto& ops = OpTypeRegistry::instance();
    const float inv_n = 1.0f / float(arch.hc_count);
    auto& norm = cb.add_op(ops.get_id("hc_rmsnorm"), S("hc_normed"));
    norm.in({S("hc"), base + "norm.weight"});
    norm.set("group", arch.hc_width);
    norm.set("eps", config.rms_norm_eps());
    // m = sigmoide(up(silu(down(Hn) / n))); la sigmoide va dentro de hc_mix.
    cb.add_matmul(S("hc_low"), S("hc_normed"), base + "down.weight");
    cb.commands().back().set("seq_len", seq_len);
    auto& low = cb.add_op(ops.get_id("hc_act"), S("hc_low"));
    low.in({S("hc_low")});
    low.set("scale", inv_n);
    low.set("mode", 0u);
    cb.add_matmul(S("hc_up"), S("hc_low"), base + "up.weight");
    cb.commands().back().set("seq_len", seq_len);
    auto& mix = cb.add_op(ops.get_id("hc_mix"), S("normed"));
    mix.in({S("hc_normed"), S("hc_up")});
    mix.set("streams", arch.hc_count);
    mix.set("width", arch.hc_width);
    if (!inject) return;
    // w = 2 · sigmoide(inject(Hn) / n)
    cb.add_matmul(S("hc_inj"), S("hc_normed"), base + "inject.weight");
    cb.commands().back().set("seq_len", seq_len);
    auto& weights = cb.add_op(ops.get_id("hc_act"), S("hc_inj"));
    weights.in({S("hc_inj")});
    weights.set("scale", inv_n);
    weights.set("mode", 1u);
}

void Qwen4GraphBuilder::build_inject(CommandBuffer& cb, const ArchDescriptor& arch, const std::string& block) {
    auto& inject = cb.add_op(OpTypeRegistry::instance().get_id("hc_inject"), S("hc"));
    inject.in({S("hc_inj"), block});
    inject.set("streams", arch.hc_count);
    inject.set("width", arch.hc_width);
}

std::string Qwen4GraphBuilder::ple_conv_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".ple_conv";
}
std::string Qwen4GraphBuilder::ple_history_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".ple_hist";
}

void Qwen4GraphBuilder::build_ple(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                  uint32_t layer_idx, uint32_t batch_size, uint32_t seq_len, const KVCacheParams* cache) {
    if (!cache) throw std::runtime_error("GraphBuilder: la PLE necesita el estado de una sesión");
    if (batch_size != 1) throw std::runtime_error("GraphBuilder: la PLE va de una en una conversación");
    if (b_.input_tokens_.empty()) throw std::runtime_error("GraphBuilder: la PLE necesita los ids del paso");
    const auto& ops = OpTypeRegistry::instance();
    const float eps = config.rms_norm_eps();
    const auto norm = [&](const char* dst, const std::string& src, const char* weight) {
        auto& c = cb.add_op(ops.get_id("hc_rmsnorm"), S(dst));
        c.in({src, W(arch, layer_idx, weight)});
        c.set("group", arch.hc_width);
        c.set("eps", eps);
    };
    const auto project = [&](const char* dst, const char* weight) {
        cb.add_matmul(S(dst), S("ple_emb"), W(arch, layer_idx, weight));
        cb.commands().back().set("seq_len", seq_len);
    };
    // Las filas de los n-gramas de cada token, y su embedding.
    auto& ids = cb.add_op(ops.get_id("ple_ngram"), S("ple_ids"));
    ids.in({b_.input_tokens_, ple_history_name(cache->kv_prefix, layer_idx), S("ple_params")});
    ids.set("seq_len", seq_len);
    cb.add_op(ops.get_id("ple_lookup"), S("ple_emb")).in({W(arch, layer_idx, "ple.ngram_table.weight"), S("ple_ids")});
    // Una clave por corriente contra la corriente misma decide cuánto valor entra en ella.
    project("ple_key", "ple.key.weight");
    norm("ple_key", S("ple_key"), "ple.norm_key.weight");      // hc_rmsnorm admite hacerse en su sitio
    norm("hc_normed", S("hc"), "ple.norm_query.weight");
    project("ple_value", "ple.value.weight");
    auto& gate = cb.add_op(ops.get_id("ple_gate"), S("ple_gv"));
    gate.in({S("ple_key"), S("hc_normed"), S("ple_value")});
    gate.set("streams", arch.hc_count);
    gate.set("width", arch.hc_width);
    // Y una convolución dilatada, canal a canal, con lo de los tokens anteriores.
    norm("ple_key", S("ple_gv"), "ple.norm_conv.weight");      // la clave ya no hace falta
    auto& conv = cb.add_op(ops.get_id("causal_conv_silu"), S("ple_out"));
    conv.in({S("ple_key"), W(arch, layer_idx, "ple.conv.weight"), ple_conv_name(cache->kv_prefix, layer_idx)});
    conv.set("seq_len", seq_len);
    conv.set("dilation", arch.ple_ngram);
    cb.add_add(S("ple_out"), S("ple_out"), S("ple_gv"));
    cb.add_add(S("hc"), S("hc"), S("ple_out"));
}

void Qwen4GraphBuilder::build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                    uint32_t layer_idx, uint32_t batch_size, uint32_t seq_len, uint32_t position_offset,
                                    const KVCacheParams* cache) {
    if (layer_idx == 0) {
        // El embedding (o lo que haya dejado en `hidden` la visión) entra en todas las corrientes.
        auto& expand = cb.add_op(OpTypeRegistry::instance().get_id("hc_expand"), S("hc"));
        expand.in({S("hidden")});
        expand.set("streams", arch.hc_count);
        expand.set("width", arch.hc_width);
    }
    if (int32_t(layer_idx) == arch.ple_layer) build_ple(cb, config, arch, layer_idx, batch_size, seq_len, cache);
    build_mixer(cb, config, arch, W(arch, layer_idx, "hc_attn."), true, seq_len);
    if (arch.is_linear(layer_idx)) {
        b_.build_linear_block(cb, config, arch, layer_idx, seq_len, cache);
    } else {
        b_.build_attention_block(cb, config, arch, layer_idx, batch_size, seq_len, position_offset, cache);
    }
    build_inject(cb, arch, S("attn_proj"));
    build_mixer(cb, config, arch, W(arch, layer_idx, "hc_mlp."), true, seq_len);
    b_.build_mlp_block(cb, config, arch, layer_idx, batch_size, seq_len);
    build_inject(cb, arch, S("mlp_out"));
}

// El MTP, como el Qwen4ExpMultiTokenPredictor de vLLM (tools/qwen4/qwen4_mtp_ref.py): las corrientes
// que hay en `hc` (las del modelo antes de su último mezclador, o las del paso anterior del MTP),
// normalizadas las cuatro a la vez y proyectadas cada una con fc_hidden, más el embedding de
// `mtp_tokens` normalizado y proyectado con fc_embedding en cada corriente; una capa de atención
// con su MoE; su último mezclador y la cabeza del modelo. Deja en `hc` sus corrientes para el
// paso siguiente y en `logits` la propuesta.
void Qwen4GraphBuilder::build_mtp(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                  uint32_t seq_len, uint32_t position_offset, const KVCacheParams* cache) {
    if (!arch.has_mtp()) throw std::runtime_error("GraphBuilder: el modelo no trae la capa MTP");
    const auto& ops = OpTypeRegistry::instance();
    const uint32_t N = arch.hc_count, D = arch.hc_width, L = arch.mtp_layer;
    const float eps = config.rms_norm_eps();
    auto& hidden_norm = cb.add_op(ops.get_id("hc_rmsnorm"), S("mtp_hn"));
    hidden_norm.in({S("hc"), W(arch, L, "norm_hidden.weight")});
    hidden_norm.set("group", N * D);
    hidden_norm.set("eps", eps);
    cb.add_matmul(S("mtp_hf"), S("mtp_hn"), W(arch, L, "fc_hidden.weight"));
    cb.commands().back().set("seq_len", seq_len * N);
    cb.add_embedding(S("mtp_emb"), S("mtp_tokens"), b_.WG(arch, arch.embedding_name));
    auto& embedding_norm = cb.add_op(ops.get_id("hc_rmsnorm"), S("mtp_emb"));
    embedding_norm.in({S("mtp_emb"), W(arch, L, "norm_embedding.weight")});
    embedding_norm.set("group", D);
    embedding_norm.set("eps", eps);
    cb.add_matmul(S("hidden"), S("mtp_emb"), W(arch, L, "fc_embedding.weight"));
    cb.commands().back().set("seq_len", seq_len);
    auto& expand = cb.add_op(ops.get_id("hc_expand"), S("hc"));
    expand.in({S("hidden")});
    expand.set("streams", N);
    expand.set("width", D);
    cb.add_add(S("hc"), S("hc"), S("mtp_hf"));

    build_mixer(cb, config, arch, W(arch, L, "hc_attn."), true, seq_len);
    b_.build_attention_block(cb, config, arch, L, 1, seq_len, position_offset, cache);
    build_inject(cb, arch, S("attn_proj"));
    build_mixer(cb, config, arch, W(arch, L, "hc_mlp."), true, seq_len);
    b_.build_mlp_block(cb, config, arch, L, 1, seq_len);
    build_inject(cb, arch, S("mlp_out"));

    build_mixer(cb, config, arch, W(arch, L, "hc_out."), false, seq_len);
    cb.add_matmul(S("logits"), S("normed"), b_.WG(arch, arch.lm_head_name.empty() ? arch.embedding_name : arch.lm_head_name));
    cb.commands().back().set("seq_len", 1u);
    if (seq_len > 1) cb.commands().back().set("row_offset", seq_len - 1);
}

void Qwen4GraphBuilder::build_final_mixer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                          uint32_t seq_len) {
    build_mixer(cb, config, arch, b_.WG(arch, "hc_out."), false, seq_len);
}

} // namespace helios
