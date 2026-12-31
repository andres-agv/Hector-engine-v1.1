// src/graph/graph_blocks.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder: bloques del camino general
// ============================================================================
// Los bloques de una capa del camino general: atención (con y sin caché), la capa
// lineal Gated DeltaNet de la familia Qwen3.5 y la MLP. Leen `normed` y no llevan norma ni
// residual: los compone build_layer (o Qwen4GraphBuilder::build_layer, con sus mezcladores).

#include "graph_builder.hpp"
#include "graph_builder_internal.hpp"
#include "qsa_state.hpp"
#include "kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace helios {

// ============================================================================
// ATTENTION BLOCK (unificado: con y sin cache)
// ============================================================================

void GraphBuilder::build_attention_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    uint32_t H = config.num_attention_heads();
    uint32_t KVH = config.num_key_value_heads();
    uint32_t HD = config.head_dim();
    
    // 1. Q/K/V projections de `normed` (la norma la pone quien compone la capa)
    if (arch.has_fused_qkv) {
        cb.add_matmul(S("qkv_fused"), S("normed"), W(arch, layer_idx, "attn.qkv_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
        
        if (arch.has_qkv_bias) {
            cb.add_bias(S("qkv_fused"), S("qkv_fused"), W(arch, layer_idx, "attn.qkv_proj.bias"));
        }
        
        uint32_t q_size = H * HD;
        uint32_t kv_size = KVH * HD;
        cb.add_split_qkv(S("q"), S("k"), S("v"), S("qkv_fused"), 
                         q_size, kv_size, kv_size);
        cb.commands().back().set("seq_len", seq_len);
    } else {
        // Con puerta, q_proj saca el doble: por cabeza, la consulta y después la puerta.
        cb.add_matmul(arch.attn_output_gate ? S("q_doubled") : S("q"), S("normed"),
                      W(arch, layer_idx, "attn.q_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
        if (arch.attn_output_gate) {
            auto& split = cb.add_op(OpTypeRegistry::instance().get_id("split_query_gate"), S("q"));
            split.in({S("q_doubled"), S("attn_gate")});
            split.set("seq_len", seq_len);
            split.set("num_heads", H);
            split.set("head_dim", HD);
        }
        cb.add_matmul(S("k"), S("normed"), W(arch, layer_idx, "attn.k_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
        cb.add_matmul(S("v"), S("normed"), W(arch, layer_idx, "attn.v_proj.weight"));
        cb.commands().back().set("seq_len", seq_len);
        
        if (arch.has_qkv_bias) {
            cb.add_bias(S("q"), S("q"), W(arch, layer_idx, "attn.q_proj.bias"));
            cb.add_bias(S("k"), S("k"), W(arch, layer_idx, "attn.k_proj.bias"));
            cb.add_bias(S("v"), S("v"), W(arch, layer_idx, "attn.v_proj.bias"));
        }
    }
    
    // 2b/3 fusionados (Qwen3): qk_norm + rope de Q y K en UN kernel.
    // 4 lanzamientos por capa → 1 (rmsnorm(q), rmsnorm(k), rope(q), rope(k)).
    if (arch.use_qk_norm && arch.rope_type != RoPEType::NONE) {
        uint32_t rope_offset = cache ? cache->cache_position : position_offset;
        bool device_pos = (cache != nullptr) && (seq_len == 1);
        // Si ademas escribe el cache, el KV_CACHE_UPDATE de esta capa sobra.
        // Solo en decode: en prefill el cache debe escribirse antes de la
        // atencion sobre toda la historia, y ese orden lo fija el branch de
        // abajo.
        const bool fuse_kv = fuse_kv_into_rope_ && cache && seq_len == 1;
        auto id = OpTypeRegistry::instance().get_id("qk_norm_rope");
        auto& c = cb.add_op(id, S("q"));
        if (fuse_kv) {
            c.in({S("q"), S("k"),
                  W(arch, layer_idx, "attn.q_norm.weight"),
                  W(arch, layer_idx, "attn.k_norm.weight"),
                  S("v"),
                  cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".k",
                  cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".v"});
            c.set("max_seq_len", cache->max_cache_len);
        } else {
            c.in({S("q"), S("k"),
                  W(arch, layer_idx, "attn.q_norm.weight"),
                  W(arch, layer_idx, "attn.k_norm.weight")});
        }
        c.set("num_heads", H);
        c.set("num_kv_heads", KVH);
        c.set("dim", HD);
        c.set("seq_len", seq_len);
        c.set("offset", rope_offset);
        c.set("eps", config.rms_norm_eps());
        c.set("theta", arch.rope_theta);
        c.set("partial_rotary", arch.partial_rotary_factor);
        c.set("rope_scaling_factor", arch.rope_scaling_factor);
        if (device_pos) c.set("device_pos", (uint32_t)1);
        if (arch.rope_axes3) c.set("axes3", (uint32_t)1).set("axes3_limit", arch.rope_axes3_limit);
    }
    // 2b. QK-norm sin RoPE (poco común): RMSNorm por-head separada
    else if (arch.use_qk_norm) {
        cb.add_rmsnorm(S("q"), S("q"), W(arch, layer_idx, "attn.q_norm.weight"),
                       config.rms_norm_eps());
        cb.commands().back().set("dim", HD);
        cb.add_rmsnorm(S("k"), S("k"), W(arch, layer_idx, "attn.k_norm.weight"),
                       config.rms_norm_eps());
        cb.commands().back().set("dim", HD);
    }

    // 3. RoPE clásico (arquitecturas sin qk_norm)
    if (!arch.use_qk_norm && arch.rope_type != RoPEType::NONE) {
        uint32_t rope_offset = cache ? cache->cache_position : position_offset;
        // All RoPE config as explicit params — polimórfico, escalable.
        // Cada modelo aporta su propia combinación:
        //   - partial_rotary: fracción de head_dim a rotar (Phi=0.75, default=1.0)
        //   - rope_scaling_factor: escala posicional (DeepSeek linear=4.0, default=1.0)
        //   - theta/dim/offset: standard RoPE params
        //   - num_heads/seq_len: explícitos (no deducir de scratch shapes)
        // En decode con cache, offset se lee de device (d_cache_pos) para que el
        // command buffer sea capturable una sola vez (CUDA Graph replay).
        bool device_pos = (cache != nullptr) && (seq_len == 1);
        {
            auto& cmd_q = cb.add_op(op::ROPE(), S("q"));
            cmd_q.in({S("q")});
            cmd_q.set("theta", arch.rope_theta);
            cmd_q.set("dim", HD);
            cmd_q.set("offset", rope_offset);
            cmd_q.set("num_heads", H);
            cmd_q.set("seq_len", seq_len);
            cmd_q.set("partial_rotary", arch.partial_rotary_factor);
            cmd_q.set("rope_scaling_factor", arch.rope_scaling_factor);
            if (device_pos) cmd_q.set("device_pos", (uint32_t)1);
        }
        {
            auto& cmd_k = cb.add_op(op::ROPE(), S("k"));
            cmd_k.in({S("k")});
            cmd_k.set("theta", arch.rope_theta);
            cmd_k.set("dim", HD);
            cmd_k.set("offset", rope_offset);
            cmd_k.set("num_heads", KVH);
            cmd_k.set("seq_len", seq_len);
            cmd_k.set("partial_rotary", arch.partial_rotary_factor);
            cmd_k.set("rope_scaling_factor", arch.rope_scaling_factor);
            if (device_pos) cmd_k.set("device_pos", (uint32_t)1);
        }
    }
    
    // 4. Attention (bifurcación prefill vs decode)
    if (cache) {
        std::string k_cache = cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".k";
        std::string v_cache = cache->kv_prefix + ".layer" + std::to_string(layer_idx) + ".v";
        // Qwen4: el indexador QSA elige los grupos que mira cada fila (qsa_state.hpp, kernels/attention/qsa.cu).
        const bool qsa = arch.has_qsa();
        if (qsa) build_qsa(cb, config, arch, layer_idx, seq_len, *cache);
        
        if (seq_len > 1) {
            // ============================================================
            // PREFILL con cache: cache primero, atención sobre TODO el cache
            // ============================================================
            // El orden importa: al escribir K/V nuevos al cache antes de la
            // atención, cada query nueva atiende causalmente a la historia
            // completa [0..past+q]. (El branch anterior atendía solo dentro
            // del turno nuevo — incorrecto en multi-turno.)
            cb.add_kv_cache_update(k_cache, v_cache, S("k"), S("v"),
                                   cache->cache_position, cache->max_cache_len, KVH, HD, seq_len);
            {
                float scale = 1.0f / std::sqrt(static_cast<float>(HD));
                auto pf_id = OpTypeRegistry::instance().get_id("attention_prefill_cached");
                auto& c = cb.add_op(pf_id, S("attn_out"));
                c.in({S("q"), k_cache, v_cache});
                c.set("num_heads", H);
                c.set("num_kv_heads", KVH);
                c.set("head_dim", HD);
                c.set("scale", scale);
                c.set("seq_len", seq_len);
                c.set("past_len", cache->cache_position);
                c.set("max_seq_len", cache->max_cache_len);
                if (cache->key_limit) c.set("key_limit", cache->key_limit);
                if (qsa) c.in(QsaState::mask_name(cache->kv_prefix)).set("qsa_ratio", arch.qsa_ratio);
            }
        } else {
            // ============================================================
            // DECODE: update cache primero, luego cached attention
            // ============================================================
            // device_pos: position/total_seq se leen de device en ejecución
            // (los params horneados son solo fallback sin CUDA Graph)
            const bool ya_escrito = fuse_kv_into_rope_ && arch.use_qk_norm &&
                                    arch.rope_type != RoPEType::NONE;
            if (!ya_escrito) {
                cb.add_kv_cache_update(k_cache, v_cache, S("k"), S("v"),
                                       cache->cache_position, cache->max_cache_len, KVH, HD, 1);
                cb.commands().back().set("device_pos", (uint32_t)1);
            }

            uint32_t total_seq = cache->cache_position + seq_len;
            cb.add_attention_cached(S("attn_out"), S("q"), k_cache, v_cache,
                                    H, KVH, HD, total_seq, cache->max_cache_len);
            cb.commands().back().set("device_pos", (uint32_t)1);
            // Con QSA, flash desde el primer token: solo el flash decode lee la lista de elegidos, y el turno
            // puede pasar del presupuesto a mitad de la respuesta.
            if (flash_decode_ && (total_seq >= flash_decode_min_seq_ || qsa)) {
                cb.commands().back().in(S("flash_partials")).set("flash_splits", kFlashDecodeSplits);
                if (qsa) cb.commands().back().in(QsaState::list_name(cache->kv_prefix)).set("qsa_ratio", arch.qsa_ratio);
            } else if (qsa) {
                throw std::runtime_error("GraphBuilder: el QSA del Qwen4 necesita el flash decode");
            }
        }
    } else {
        // 4b. Full attention (no cache)
        cb.add_attention(S("attn_out"), S("q"), S("k"), S("v"), H, KVH, HD, true,
                        seq_len, seq_len);
    }
    
    // 5. Output projection. Con puerta (Qwen3.5), la salida pasa antes por su sigmoide.
    if (arch.attn_output_gate) {
        auto& gate = cb.add_op(OpTypeRegistry::instance().get_id("sigmoid_mul"), S("attn_out"));
        gate.in({S("attn_out"), S("attn_gate")});
        gate.set("count", batch_size * seq_len * H * HD);
    }
    cb.add_matmul(S("attn_proj"), S("attn_out"), W(arch, layer_idx, "attn.o_proj.weight"));
    cb.commands().back().set("seq_len", seq_len);
    
    if (arch.has_o_proj_bias) {
        cb.add_bias(S("attn_proj"), S("attn_proj"), W(arch, layer_idx, "attn.o_proj.bias"));
    }
    
    // 6. Residual (deferred to fused add_rmsnorm in mlp_block)
    // cb.add_add(S("residual"), S("hidden"), S("attn_proj")); // FUSED into mlp_block
}

// El indexador QSA de una capa de atención del Qwen4: proyección, consultas rotadas y clave del
// paso, grupos que se completan y selección por fila. Deja la máscara de la sesión y, en el decode,
// la lista de elegidos.
void GraphBuilder::build_qsa(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                             uint32_t layer_idx, uint32_t seq_len, const KVCacheParams& cache) {
    const auto& ops = OpTypeRegistry::instance();
    int rot = int(float(config.head_dim()) * arch.partial_rotary_factor) / 2 * 2;
    if (rot <= 0) rot = int(config.head_dim());
    const bool device_pos = seq_len == 1;
    const auto rope = [&](Command& c) {
        c.set("seq_len", seq_len).set("position", cache.cache_position).set("rot", uint32_t(rot))
            .set("theta", arch.rope_theta).set("rope_scaling_factor", arch.rope_scaling_factor)
            .set("eps", config.rms_norm_eps());
        if (device_pos) c.set("device_pos", 1u);
        if (arch.rope_axes3) c.set("axes3", 1u).set("axes3_limit", arch.rope_axes3_limit);
    };
    cb.add_matmul(S("qsa_qk"), S("normed"), W(arch, layer_idx, "attn.indexer.qk.weight"));
    cb.commands().back().set("seq_len", seq_len);
    const std::string keys = QsaState::key_name(cache.kv_prefix, layer_idx);
    const std::string groups = QsaState::group_name(cache.kv_prefix, layer_idx);
    const std::string positions = QsaState::positions_name(cache.kv_prefix);
    auto& index = cb.add_op(ops.get_id("qsa_index"), S("qsa_q"));
    index.in({S("qsa_qk"), W(arch, layer_idx, "attn.indexer.q_norm.weight"), keys, positions});
    index.set("heads", arch.qsa_heads);
    rope(index);
    auto& compress = cb.add_op(ops.get_id("qsa_compress"), groups);
    compress.in({keys, positions, W(arch, layer_idx, "attn.indexer.k_norm.weight")});
    compress.set("ratio", arch.qsa_ratio);
    rope(compress);
    auto& select = cb.add_op(ops.get_id("qsa_select"), QsaState::mask_name(cache.kv_prefix));
    select.in({S("qsa_q"), groups, QsaState::scores_name(cache.kv_prefix)});
    if (seq_len == 1) select.in(QsaState::list_name(cache.kv_prefix));   // la lista del flash decode
    select.set("heads", arch.qsa_heads).set("ratio", arch.qsa_ratio).set("keep", arch.qsa_budget / arch.qsa_ratio);
    rope(select);
}

// ============================================================================
// LINEAR ATTENTION BLOCK (Gated DeltaNet, familia Qwen3.5)
// ============================================================================

// Los nombres del estado de una capa lineal, junto a los de la caché de su sesión.
std::string GraphBuilder::linear_state_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".lin_state";
}
std::string GraphBuilder::linear_conv_name(const std::string& kv_prefix, uint32_t layer) {
    return kv_prefix + ".layer" + std::to_string(layer) + ".lin_conv";
}

void GraphBuilder::build_linear_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t seq_len,
    const KVCacheParams* cache
) {
    if (!cache) {
        throw std::runtime_error("GraphBuilder: una capa de atención lineal necesita el estado de una sesión");
    }
    const float eps = config.rms_norm_eps();
    const auto project = [&](const char* dst, const char* weight) {
        cb.add_matmul(S(dst), S("normed"), W(arch, layer_idx, weight));
        cb.commands().back().set("seq_len", seq_len);
    };
    project("lin_qkv", "lin.qkv.weight");
    project("lin_z", "lin.z.weight");
    project("lin_a", "lin.a.weight");
    project("lin_b", "lin.b.weight");

    auto& conv = cb.add_op(OpTypeRegistry::instance().get_id("causal_conv_silu"), S("lin_mixed"));
    conv.in({S("lin_qkv"), W(arch, layer_idx, "lin.conv.weight"), linear_conv_name(cache->kv_prefix, layer_idx)});
    conv.set("seq_len", seq_len);

    auto& rule = cb.add_op(OpTypeRegistry::instance().get_id("gated_delta_rule"), S("lin_out"));
    rule.in({S("lin_mixed"), S("lin_z"), S("lin_a"), S("lin_b"),
             W(arch, layer_idx, "lin.a_log"), W(arch, layer_idx, "lin.dt_bias"),
             W(arch, layer_idx, "lin.norm.weight"), linear_state_name(cache->kv_prefix, layer_idx)});
    rule.set("seq_len", seq_len);
    rule.set("num_key_heads", arch.lin_key_heads);
    rule.set("num_value_heads", arch.lin_value_heads);
    rule.set("key_head_dim", arch.lin_key_dim);
    rule.set("value_head_dim", arch.lin_value_dim);
    rule.set("eps", eps);
    rule.set("gate_sigmoid", arch.lin_gate_sigmoid ? 1u : 0u);

    cb.add_matmul(S("attn_proj"), S("lin_out"), W(arch, layer_idx, "lin.out.weight"));
    cb.commands().back().set("seq_len", seq_len);
}

// ============================================================================
// MLP BLOCK (polimórfico: gated / fused_gate / simple)
// ============================================================================

void GraphBuilder::build_mlp_block(
    CommandBuffer& cb,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    uint32_t layer_idx,
    uint32_t batch_size,
    uint32_t seq_len
) {
    // La norma (y el residual) los pone quien compone la capa: aquí `normed` ya es la entrada.
    // 2. MLP (polimórfico según estructura detectada)
    if (arch.has_fused_gate_up) {
        // Fused gate_up: single matmul then split
        cb.add_matmul(S("gate_up_fused"), S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_gate_name + ".weight"));
        cb.commands().back().set("seq_len", seq_len);
        
        uint32_t I = config.intermediate_size();
        cb.add_split_half(S("gate"), S("up"), S("gate_up_fused"), I);
        cb.commands().back().set("seq_len", seq_len);
        
        // Gated activation: fused act(gate) * up
        add_gated_activation(cb, S("mlp_h"), S("gate"), S("up"), arch.activation);
        cb.add_matmul(S("mlp_out"), S("mlp_h"),
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    } else if (arch.has_gate) {
        // Separate gate and up: gate, up, act(gate) * up, down. El experto compartido de
        // MiniCPM5, más estrecho que la MLP densa de sus primeras capas, va en sus búferes.
        const bool shared = arch.moe_shared_scratch && arch.layer_has_moe(layer_idx);
        const std::string gate = S(shared ? "sh_gate" : "gate"), up = S(shared ? "sh_up" : "up");
        const std::string hidden = S(shared ? "sh_h" : "mlp_h");
        cb.add_matmul(gate, S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_gate_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        cb.add_matmul(up, S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_up_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        
        // Gated activation: fused act(gate) * up
        add_gated_activation(cb, hidden, gate, up, arch.activation);
        cb.add_matmul(S("mlp_out"), hidden,
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    } else {
        // Simple MLP: up → activation → down (CLIP, older models)
        cb.add_matmul(S("up"), S("normed"),
                      W(arch, layer_idx, "mlp." + arch.mlp_up_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
        
        add_activation(cb, S("gate_act"), S("up"), arch.activation);
        
        cb.add_matmul(S("mlp_out"), S("gate_act"),
                      W(arch, layer_idx, "mlp." + arch.mlp_down_name + ".weight"));
    cb.commands().back().set("seq_len", seq_len);
    }

    // MoE de Qwen: lo anterior ha sido el experto compartido. Se le suman los expertos
    // elegidos y él entra por su puerta. Enrutador y expertos leen la misma `normed`.
    if (arch.layer_has_moe(layer_idx)) {
        const auto& ops = OpTypeRegistry::instance();
        const uint32_t silu = arch.activation == ActivationType::SILU ? 1 : 0;
        cb.add_op(ops.get_id("moe_widen"), S("moe_router")).in({S("normed")});
        cb.add_moe_logits(S("moe_logits"), S("moe_router"), W(arch, layer_idx, "moe.router.weight"));
        if (arch.moe_sigmoid) {
            // MiniCPM5: σ + sesgo elige; las σ elegidas, normalizadas y por la escala.
            cb.add_op(ops.get_id("moe_route_sigmoid"), S("moe_indices"))
                .in({S("moe_logits"), W(arch, layer_idx, "moe.router.bias"), S("moe_weights")})
                .set("rows", batch_size * seq_len).set("top_k", arch.moe_top_k).set("scale", arch.moe_route_scale);
        } else {
            cb.add_moe_route(S("moe_indices"), S("moe_weights"), S("moe_logits"), S("moe_ones"), arch.moe_top_k);
        }
        if (batch_size * seq_len == 1) {
            cb.add_moe_experts_decode(S("moe_out"), S("normed"), S("moe_indices"), S("moe_weights"),
                                      W(arch, layer_idx, "moe.experts.gate_up.weight"),
                                      W(arch, layer_idx, "moe.experts.down.weight"),
                                      S("moe_gate_up"), S("moe_hidden"), S("moe_rows"));
        } else {
            cb.add_moe_experts(S("moe_out"), S("normed"), S("moe_indices"), S("moe_weights"),
                               W(arch, layer_idx, "moe.experts.gate_up.weight"),
                               W(arch, layer_idx, "moe.experts.down.weight"));
        }
        if (arch.moe_cache_slots) {
            // Los tensores de expertos de arriba son la copia completa en RAM; se añade la
            // caché de VRAM con su mapa y, en decode, el registro de lo elegido.
            auto& inputs = cb.commands().back().inputs;
            inputs.push_back(expert_cache_name(arch, layer_idx, "gate_up"));
            inputs.push_back(expert_cache_name(arch, layer_idx, "down"));
            inputs.push_back(expert_cache_name(arch, layer_idx, "map"));
            if (batch_size * seq_len == 1) inputs.push_back(expert_cache_name(arch, layer_idx, "record"));
        }
        cb.commands().back().set("silu", silu);
        if (arch.moe_shared_gate) {
            cb.add_op(ops.get_id("moe_add_gated_shared"), S("mlp_out"))
                .in({S("normed"), W(arch, layer_idx, "moe.shared_gate.weight"), S("moe_out")});
        } else {
            cb.add_add(S("mlp_out"), S("mlp_out"), S("moe_out"));
        }
    }
}

} // namespace helios
