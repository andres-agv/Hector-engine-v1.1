// src/graph_gemma4_layer.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: capas de Gemma 4
// ============================================================================
// Una capa de Gemma 4, sin caché (validación) y con caché heterogénea o compartida,
// con sus piezas: q/k/v, la rama MoE y la cola MLP + PLE.

#include "graph_gemma4.hpp"
#include "graph_builder_internal.hpp"
#include "gemma4_ple.hpp"
#include "../kernels/kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace helios {

CommandBuffer Gemma4GraphBuilder::build_single_layer(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset
) {
    if (!b_.scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call gemma4().allocate_scratch() first");
    }
    if (layer_idx >= gemma.layers.size() || batch_size == 0 || seq_len == 0 ||
        batch_size > b_.alloc_batch_ || seq_len > b_.alloc_seq_) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 layer request");
    }
    if (gemma.num_kv_shared_layers > config.num_hidden_layers()) {
        throw std::invalid_argument("GraphBuilder: invalid shared-KV layer count");
    }
    const uint32_t first_shared = config.num_hidden_layers() -
                                  gemma.num_kv_shared_layers;
    if (layer_idx >= first_shared) {
        throw std::invalid_argument(
            "GraphBuilder: shared-KV Gemma 4 layers belong to Phase 6");
    }

    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    set_active_scratch_shape(engine, batch_size, seq_len);

    const uint32_t H = config.num_attention_heads();
    // «unified» trae los KV heads por capa; los HNF anteriores traen 0 y se
    // sigue usando el valor global, asi que esto es no-op para E2B/E4B.
    const uint32_t KVH = layer.kv_heads_or(config.num_key_value_heads());
    const uint32_t HD = layer.head_dim;
    const std::string attn_out = G4(layer_idx, "attn_out");
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };

    CommandBuffer cb;
    cb.reserve(32);
    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_attn_in.weight"),
                   config.rms_norm_eps());
    const Gemma4Qkv proj = append_gemma4_qkv(cb, config, gemma, arch, layer_idx,
                                             batch_size, seq_len, true);
    const std::string& q = proj.q;
    const std::string& k = proj.k;
    const std::string& v = proj.v;

    cb.add_rmsnorm(q, q, W(arch, layer_idx, "attn.q_norm.weight"),
                   config.rms_norm_eps(), HD);
    cb.add_rmsnorm(k, k, W(arch, layer_idx, "attn.k_norm.weight"),
                   config.rms_norm_eps(), HD);
    cb.add_rmsnorm_no_weight(v, v, config.rms_norm_eps(), HD);

    cb.add_rope(q, q, layer.rope_theta, HD, position_offset,
                layer.partial_rotary_factor, layer.rope_type == ROPE_PROPORTIONAL);
    cb.commands().back().set("num_heads", H).set("seq_len", seq_len);
    cb.add_rope(k, k, layer.rope_theta, HD, position_offset,
                layer.partial_rotary_factor, layer.rope_type == ROPE_PROPORTIONAL);
    cb.commands().back().set("num_heads", KVH).set("seq_len", seq_len);

    auto& attention = cb.add_op(op::ATTENTION(), attn_out);
    attention.in({q, k, v})
        .set("num_heads", H)
        .set("num_kv_heads", KVH)
        .set("head_dim", HD)
        .set("scale", 1.0f)
        .set("causal", true)
        .set("seq_q", seq_len)
        .set("seq_kv", seq_len)
        .set("window_size", layer.is_global_attention() ? 0u
                                                         : layer.sliding_window);

    cb.add_matmul(S("attn_proj"), attn_out,
                  W(arch, layer_idx, "attn.o_proj.weight"));
    set_seq(cb);
    // Post-norm + residual + the MLP's input norm, in one kernel.
    cb.add_rmsnorm_residual(S("hidden"), S("attn_proj"),
                            W(arch, layer_idx, "ln_attn_post.weight"),
                            config.rms_norm_eps(), "", S("normed"),
                            W(arch, layer_idx, "ln_mlp_in.weight"));

    append_gemma4_mlp_ple_tail(
        cb, config, gemma, arch, layer_idx, batch_size, seq_len, true);
    return cb;
}

CommandBuffer Gemma4GraphBuilder::build_layer_cached(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    const KVCacheParams& cache,
    Gemma4BidirectionalBlock bidirectional
) {
    if (!b_.scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call gemma4().allocate_scratch() first");
    }
    if (!bidirectional.empty() && (seq_len == 1 || bidirectional.end > seq_len)) {
        throw std::invalid_argument("GraphBuilder: image block outside the prefill chunk");
    }
    if (layer_idx >= gemma.layers.size() || batch_size == 0 || seq_len == 0 ||
        batch_size > b_.alloc_batch_ || seq_len > b_.alloc_seq_ ||
        cache.max_cache_len == 0 || cache.cache_position > cache.max_cache_len ||
        seq_len > cache.max_cache_len - cache.cache_position ||
        gemma.num_kv_shared_layers > gemma.layers.size()) {
        throw std::invalid_argument("GraphBuilder: invalid cached Gemma 4 layer request");
    }

    const uint32_t first_shared = static_cast<uint32_t>(gemma.layers.size()) -
                                  gemma.num_kv_shared_layers;
    const bool shared = layer_idx >= first_shared;
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    const uint32_t H = config.num_attention_heads();
    // «unified» trae los KV heads por capa; los HNF anteriores traen 0 y se
    // sigue usando el valor global, asi que esto es no-op para E2B/E4B.
    const uint32_t KVH = layer.kv_heads_or(config.num_key_value_heads());
    const uint32_t HD = layer.head_dim;
    const uint32_t window = layer.is_global_attention() ? 0u : layer.sliding_window;
    if (H == 0 || KVH == 0 || HD == 0 || (shared && first_shared == 0)) {
        throw std::invalid_argument("GraphBuilder: invalid cached Gemma 4 geometry");
    }

    const std::string attn_out = G4(layer_idx, "attn_out");
    const std::string cache_base = cache.kv_prefix + ".layer" +
                                   std::to_string(layer_idx);
    const std::string k_cache = cache_base + ".k";
    const std::string v_cache = cache_base + ".v";
    const TensorInfo* cached_k = engine.tensors().get(k_cache);
    const TensorInfo* cached_v = engine.tensors().get(v_cache);
    if (!cached_k || !cached_v || cached_k->shape.size() != 4 ||
        cached_v->shape != cached_k->shape || cached_k->shape[0] < batch_size ||
        cached_k->shape[2] != KVH || cached_k->shape[3] != HD) {
        throw std::invalid_argument("GraphBuilder: Gemma 4 KV alias shape mismatch");
    }
    /* Ranuras REALES de esta capa, tomadas del tensor ya registrado. Una capa
     * deslizante tiene un anillo más corto que la secuencia, y ahí la posición
     * lógica y la ranura física dejan de coincidir: los kernels hacen el módulo.
     * Cuando son iguales —capas globales, o modelos sin ventana— el módulo no
     * cambia nada y se recorre el mismo camino de siempre. */
    const uint32_t slots = cached_k->shape[1];
    if (slots < (window ? 1u : cache.max_cache_len) ||
        (window == 0 && slots < cache.max_cache_len)) {
        throw std::invalid_argument("GraphBuilder: Gemma 4 KV alias shape mismatch");
    }
    if (window && slots < cache.max_cache_len && slots < window + seq_len) {
        // El anillo tiene que aguantar la ventana MÁS la tanda que se escribe de
        // una vez; si no, una tanda larga se pisa a sí misma antes de atenderse.
        throw std::invalid_argument("GraphBuilder: anillo de KV menor que ventana + tanda");
    }

    set_active_scratch_shape(engine, batch_size, seq_len);
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };
    auto add_rope = [&](CommandBuffer& commands, const std::string& tensor,
                        uint32_t heads) {
        commands.add_rope(tensor, tensor, layer.rope_theta, HD,
                          cache.cache_position, layer.partial_rotary_factor,
                          layer.rope_type == ROPE_PROPORTIONAL);
        auto& rope = commands.commands().back();
        rope.set("num_heads", heads).set("seq_len", seq_len);
        if (seq_len == 1) rope.set("device_pos", uint32_t{1});
    };

    CommandBuffer cb;
    cb.reserve(shared ? 26 : 34);
    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_attn_in.weight"),
                   config.rms_norm_eps());
    const Gemma4Qkv proj = append_gemma4_qkv(cb, config, gemma, arch, layer_idx,
                                             batch_size, seq_len, !shared);
    const std::string& q = proj.q;
    const std::string& k = proj.k;
    const std::string& v = proj.v;
    cb.add_rmsnorm(q, q, W(arch, layer_idx, "attn.q_norm.weight"),
                   config.rms_norm_eps(), HD);
    add_rope(cb, q, H);

    if (!shared) {
        cb.add_rmsnorm(k, k, W(arch, layer_idx, "attn.k_norm.weight"),
                       config.rms_norm_eps(), HD);
        cb.add_rmsnorm_no_weight(v, v, config.rms_norm_eps(), HD);
        add_rope(cb, k, KVH);
        cb.add_kv_cache_update(k_cache, v_cache, k, v,
                               cache.cache_position, slots,
                               KVH, HD, seq_len);
        if (seq_len == 1) cb.commands().back().set("device_pos", uint32_t{1});
    }

    if (seq_len > 1) {
        auto& attention = cb.add_op(op::ATTENTION_PREFILL_CACHED(), attn_out);
        attention.in({q, k_cache, v_cache})
            .set("num_heads", H)
            .set("num_kv_heads", KVH)
            .set("head_dim", HD)
            .set("scale", 1.0f)
            .set("seq_len", seq_len)
            .set("past_len", cache.cache_position)
            .set("max_seq_len", cache.max_cache_len)
            .set("cache_slots", slots)
            .set("window_size", window);
        if (window > 0 && !bidirectional.empty()) {
            attention.set("bidir_begin", cache.cache_position + bidirectional.begin)
                     .set("bidir_end", cache.cache_position + bidirectional.end);
        }
    } else {
        cb.add_attention_cached(attn_out, q, k_cache, v_cache,
                                H, KVH, HD, cache.cache_position + 1,
                                cache.max_cache_len, window);
        auto& attention = cb.commands().back();
        attention.set("scale", 1.0f).set("device_pos", uint32_t{1})
                 .set("cache_slots", slots);
        // Select once when constructing decode commands; no device-to-host
        // length read or allocation during capture. The session default
        // threshold is 0, so every turn takes the flash path from its start.
        const bool geometry = H == 16 &&
            ((HD == 256 && KVH == 8 && window == 1024) ||
             (HD == 512 && KVH == 1 && window == 0));
        if (engine.config().attention.flash_decode &&
            cache.cache_position + 1 >= engine.config().attention.flash_decode_min_seq &&
            engine.tensors().exists(S("g4.flash_partials"))) {
            attention.in(S("g4.flash_partials")).set("flash_splits", kFlashDecodeSplits);
            // Only the global 12B geometry shares one KV head across 16 Q heads.
            if (H == 16 && HD == 512 && KVH == 1 && window == 0)
                attention.set("flash_grouped", uint32_t{1});
        } else if (engine.config().attention.split_decode && geometry &&
            cache.cache_position + 1 >= 2048 &&
            engine.tensors().exists(S("g4.attn_partials"))) {
            attention.in(S("g4.attn_partials"));
        }
    }

    cb.add_matmul(S("attn_proj"), attn_out,
                  W(arch, layer_idx, "attn.o_proj.weight"));
    set_seq(cb);
    // Post-norm + residual + the MLP's input norm, in one kernel.
    cb.add_rmsnorm_residual(S("hidden"), S("attn_proj"),
                            W(arch, layer_idx, "ln_attn_post.weight"),
                            config.rms_norm_eps(), "", S("normed"),
                            W(arch, layer_idx, "ln_mlp_in.weight"));
    append_gemma4_mlp_ple_tail(cb, config, gemma, arch, layer_idx, batch_size, seq_len, true);
    return cb;
}

// Deja en mlp_out la suma de las dos ramas, cada una con su norma propia. El
// router y la rama de expertos leen hidden, que sigue siendo el residual.
void Gemma4GraphBuilder::append_gemma4_moe_branch(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    const float eps = config.rms_norm_eps();
    cb.add_rmsnorm(S("mlp_out"), S("mlp_out"),
                   W(arch, layer_idx, "ln_mlp_branch_post.weight"), eps);

    cb.add_moe_router_input(S("g4.moe_router"), S("hidden"),
                            W(arch, layer_idx, "moe.router.input_scale"), eps,
                            std::pow(static_cast<float>(config.hidden_size()), -0.5f));
    cb.add_moe_logits(S("g4.moe_logits"), S("g4.moe_router"),
                      W(arch, layer_idx, "moe.router.weight"));
    cb.add_moe_route(S("g4.moe_indices"), S("g4.moe_weights"), S("g4.moe_logits"),
                     W(arch, layer_idx, "moe.router.expert_scale"), gemma.moe_top_k);

    cb.add_rmsnorm(S("normed"), S("hidden"),
                   W(arch, layer_idx, "ln_moe_in.weight"), eps);
    if (batch_size == 1 && seq_len == 1) {
        cb.add_moe_experts_decode(S("g4.moe_out"), S("normed"), S("g4.moe_indices"),
                                  S("g4.moe_weights"),
                                  W(arch, layer_idx, "moe.experts.gate_up.weight"),
                                  W(arch, layer_idx, "moe.experts.down.weight"),
                                  S("g4.moe_gate_up"), S("g4.moe_hidden"), S("g4.moe_rows"));
    } else {
        cb.add_moe_experts(S("g4.moe_out"), S("normed"), S("g4.moe_indices"),
                           S("g4.moe_weights"),
                           W(arch, layer_idx, "moe.experts.gate_up.weight"),
                           W(arch, layer_idx, "moe.experts.down.weight"));
    }
    if (arch.moe_cache_slots) {
        // Igual que en el camino general: los tensores de arriba son la copia en RAM y
        // aquí entra la caché de VRAM con su mapa y, en decode, el registro.
        auto& inputs = cb.commands().back().inputs;
        inputs.push_back(expert_cache_name(arch, layer_idx, "gate_up"));
        inputs.push_back(expert_cache_name(arch, layer_idx, "down"));
        inputs.push_back(expert_cache_name(arch, layer_idx, "map"));
        if (batch_size * seq_len == 1) inputs.push_back(expert_cache_name(arch, layer_idx, "record"));
    }
    cb.add_rmsnorm(S("g4.moe_out"), S("g4.moe_out"),
                   W(arch, layer_idx, "ln_moe_branch_post.weight"), eps);
    cb.add_add(S("mlp_out"), S("mlp_out"), S("g4.moe_out"));
}

Gemma4GraphBuilder::Gemma4Qkv Gemma4GraphBuilder::append_gemma4_qkv(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    bool with_kv
) {
    Gemma4Qkv names{G4(layer_idx, "q"), G4(layer_idx, "k"), G4(layer_idx, "v")};
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    auto set_seq = [&]() { cb.commands().back().set("seq_len", seq_len); };
    // El cargador no fusiona las capas con KV compartido, que solo proyectan q.
    if (with_kv && layer_idx < b_.g4_fused_qkv_.size() && b_.g4_fused_qkv_[layer_idx]) {
        cb.add_matmul(G4(layer_idx, "qkv"), S("normed"), W(arch, layer_idx, "attn.qkv_proj.weight"));
        set_seq();
        if (batch_size * seq_len == 1) {
            return {G4(layer_idx, "q_dec"), G4(layer_idx, "k_dec"), G4(layer_idx, "v_dec")};
        }
        const uint32_t q = config.num_attention_heads() * layer.head_dim;
        const uint32_t kv = layer.kv_heads_or(config.num_key_value_heads()) * layer.head_dim;
        cb.add_split_qkv(names.q, names.k, names.v, G4(layer_idx, "qkv"), q, kv, kv);
        cb.commands().back().set("seq_len", batch_size * seq_len);
        return names;
    }
    cb.add_matmul(names.q, S("normed"), W(arch, layer_idx, "attn.q_proj.weight"));
    set_seq();
    if (!with_kv) return names;
    cb.add_matmul(names.k, S("normed"), W(arch, layer_idx, "attn.k_proj.weight"));
    set_seq();
    // attention_k_eq_v: la capa no tiene v_proj y V sale de la MISMA
    // proyeccion que K.  Lo que sigue diferenciandolos es el tramo de abajo:
    // K lleva k_norm + RoPE, V solo su norma sin peso.
    cb.add_matmul(names.v, S("normed"),
                  W(arch, layer_idx, layer.k_eq_v() ? "attn.k_proj.weight" : "attn.v_proj.weight"));
    set_seq();
    return names;
}

void Gemma4GraphBuilder::append_gemma4_mlp_ple_tail(
    CommandBuffer& cb,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    bool mlp_input_normed
) {
    const std::string gate = G4(layer_idx, "gate");
    const std::string up = G4(layer_idx, "up");
    const std::string mlp_h = G4(layer_idx, "mlp_h");
    auto set_seq = [&](CommandBuffer& commands) {
        commands.commands().back().set("seq_len", seq_len);
    };

    if (!mlp_input_normed) {
        cb.add_rmsnorm(S("normed"), S("hidden"),
                       W(arch, layer_idx, "ln_mlp_in.weight"),
                       config.rms_norm_eps());
    }
    if (layer_idx < b_.g4_fused_gate_up_.size() && b_.g4_fused_gate_up_[layer_idx]) {
        // gate|up en un GEMV. En decode el producto lee los dos trozos de su
        // salida; en prefill se copian antes a gate y up.
        cb.add_matmul(G4(layer_idx, "gate_up"), S("normed"), W(arch, layer_idx, "mlp.gate_up.weight"));
        set_seq(cb);
        if (batch_size * seq_len == 1) {
            cb.add_gelu_mul_rounded(mlp_h, G4(layer_idx, "gate_dec"), G4(layer_idx, "up_dec"), 0);
        } else {
            cb.add_split_half(gate, up, G4(layer_idx, "gate_up"),
                              gemma.layers[layer_idx].intermediate_size);
            cb.commands().back().set("seq_len", batch_size * seq_len);
            cb.add_gelu_mul_rounded(mlp_h, gate, up, 0);
        }
    } else {
        cb.add_matmul(gate, S("normed"), W(arch, layer_idx, "mlp.gate.weight"));
        set_seq(cb);
        cb.add_matmul(up, S("normed"), W(arch, layer_idx, "mlp.up.weight"));
        set_seq(cb);
        cb.add_gelu_mul_rounded(mlp_h, gate, up, 0);
    }
    // GM4X v2 guarda down con columnas fisicas: mlp_h entra con su cola a cero.
    const Gemma4LayerConfig& layer = gemma.layers[layer_idx];
    const bool padded_down = layer.moe_shared_down.physical_cols != 0 &&
                             layer.moe_shared_down.physical_cols != layer.intermediate_size;
    if (padded_down) cb.add_pad_columns(S("g4.mlp_h_padded"), mlp_h);
    cb.add_matmul(S("mlp_out"), padded_down ? S("g4.mlp_h_padded") : mlp_h,
                  W(arch, layer_idx, "mlp.down.weight"));
    set_seq(cb);
    if (gemma.has_flag(GEMMA4_EXT_FLAG_MOE)) {
        append_gemma4_moe_branch(cb, config, gemma, arch, layer_idx, batch_size, seq_len);
    }
    // Gemma 4 «unified» no tiene Per-Layer Embeddings, pero SI layer_scalar:
    // la referencia cierra cada capa con `hidden_states *= layer_scalar`, y en
    // las E-series ese producto viaja dentro de la inyeccion PLE.  Sin PLE hay
    // que aplicarlo igualmente o las 48 capas salen sin escalar.
    const bool ple = gemma.has_flag(GEMMA4_EXT_FLAG_PLE);
    const bool scalar_here = !ple && gemma.has_flag(GEMMA4_EXT_FLAG_LAYER_SCALAR);
    cb.add_rmsnorm_residual(S("hidden"), S("mlp_out"),
                            W(arch, layer_idx, "ln_mlp_post.weight"),
                            config.rms_norm_eps(),
                            scalar_here ? "text.layer" + std::to_string(layer_idx) + ".layer_scalar"
                                        : std::string());
    if (!ple) return;

    Gemma4PleLayerNames ple_names;
    ple_names.hidden = S("hidden");
    ple_names.ple_packed = S("g4.ple");
    ple_names.gate = S("g4.ple_gate");
    ple_names.projected = S("g4.ple_projected");
    append_gemma4_ple_layer_injection(
        cb, config, gemma, layer_idx, ple_names);
}

CommandBuffer Gemma4GraphBuilder::build_mlp_ple_tail(
    Engine& engine,
    const ModelConfig& config,
    const Gemma4Config& gemma,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    if (!b_.scratch_allocated_ || layer_idx >= gemma.layers.size() ||
        batch_size == 0 || seq_len == 0 || batch_size > b_.alloc_batch_ ||
        seq_len > b_.alloc_seq_) {
        throw std::invalid_argument("GraphBuilder: invalid Gemma 4 MLP/PLE request");
    }
    set_active_scratch_shape(engine, batch_size, seq_len);
    CommandBuffer cb;
    cb.reserve(18);
    append_gemma4_mlp_ple_tail(
        cb, config, gemma, arch, layer_idx, batch_size, seq_len);
    return cb;
}

} // namespace helios
