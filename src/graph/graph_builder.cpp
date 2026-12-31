// src/graph/graph_builder.cpp
// ============================================================================
// HELIOS ENGINE - GraphBuilder Implementation
// ============================================================================
//
// REGLA DE ORO: No inventar nombres. Detectar desde tensores reales.
// REGLA DE PLATA: Un solo path. Si hay variante, parametrizar, no duplicar.
//
// Data flow genérico (por capa):
//
//   hidden → pre_norm → normed
//   normed → QKV projection (separado o fusionado) → +bias?
//   Q, K → RoPE (tipo desde config)
//   [cached: update KV cache]
//   Q, K, V → Attention [cached: usa K/V de cache] → attn_out
//   attn_out → o_proj → attn_proj
//   hidden + attn_proj → residual
//   residual → post_norm → normed2
//   normed2 → MLP (gated/fused_gate/simple) → mlp_out
//   residual + mlp_out → hidden (next layer)
//
// Este fichero lleva lo común: nombres, activaciones, el forward general (con y sin
// reuso del decode), la capa entera, la salida y la validación. El resto, por
// responsabilidad, está en los graph_*.cpp que lista graph_builder.hpp.

#include "graph_builder.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <sstream>
#include <iostream>

namespace helios {

// ============================================================================
// NAMING HELPERS
// ============================================================================

std::string GraphBuilder::W(const ArchDescriptor& arch, uint32_t layer,
                             const std::string& component) const {
    return arch.prefix + ".layer" + std::to_string(layer) + "." + component;
}

std::string GraphBuilder::WG(const ArchDescriptor& arch, const std::string& name) const {
    return arch.prefix + "." + name;
}

std::string GraphBuilder::S(const std::string& name) {
    return "_s." + name;
}

std::string GraphBuilder::G4(uint32_t layer, const std::string& name) {
    return "_s.g4.layer" + std::to_string(layer) + "." + name;
}

// ============================================================================
// ACTIVATION DISPATCH (polimórfico)
// ============================================================================

void GraphBuilder::add_activation(
    CommandBuffer& cb,
    const std::string& dst,
    const std::string& src,
    ActivationType type
) {
    switch (type) {
        case ActivationType::SILU:
            cb.add_silu(dst, src);
            break;
        case ActivationType::GELU:
        case ActivationType::GELU_NEW:
            cb.add_gelu(dst, src);
            break;
        case ActivationType::RELU:
            // TODO: add_relu cuando tengamos el kernel
            cb.add_silu(dst, src);  // Fallback temporal
            break;
    }
}

// Fused activation × mul: act(gate) * up → dst (single kernel)
void GraphBuilder::add_gated_activation(
    CommandBuffer& cb,
    const std::string& dst,
    const std::string& gate,
    const std::string& up,
    ActivationType type
) {
    OpTypeID fused_op;
    switch (type) {
        case ActivationType::SILU:
            fused_op = op_id("silu_mul");
            break;
        case ActivationType::GELU:
        case ActivationType::GELU_NEW:
            fused_op = op_id("gelu_mul");
            break;
        default:
            // Fallback to unfused
            add_activation(cb, dst, gate, type);
            cb.add_mul(dst, dst, up);
            return;
    }
    cb.add_op(fused_op, dst).in({gate, up});
}

// ============================================================================
// BUILD FORWARD (UNIFICADO)
// ============================================================================
// Un solo path para cached y non-cached.
// Si cache == nullptr → prefill (full attention)
// Si cache != nullptr → autoregresivo (KV cache)

CommandBuffer GraphBuilder::build_forward(
    Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    if (!scratch_allocated_) {
        throw std::runtime_error("GraphBuilder: call allocate_scratch() first");
    }

    // Ajustar la METADATA de forma de los scratch al seq actual (los buffers
    // siguen dimensionados a max_seq; solo cambia shape[1]). Los kernels que
    // derivan su tamaño de la forma (silu, add, rmsnorm, mul...) procesan así
    // exactamente seq filas — sin esto, un decode con scratch de 512 hacía
    // 512× trabajo en cada op elementwise (¡21 tok/s en vez de 85!).
    if (seq_len <= alloc_seq_) {
        for (const auto& name : scratch_names_) {
            TensorInfo* t = engine.tensors().get(name);
            if (t && t->shape.size() == 3) t->shape[1] = seq_len;
        }
    }

    CommandBuffer cb;
    cb.reserve(arch.num_layers * 20 + 10);
    
    // 1. Embedding
    input_tokens_ = input_tokens;
    cb.add_embedding(S("hidden"), input_tokens, WG(arch, arch.embedding_name));
    
    // 2. Transformer layers. El residual de cada capa va junto con la norma que viene detrás
    // (HELIOS_FUSE_NEXT_NORM=0 lo deja en dos kernels, para comparar).
    const char* fuse_env = std::getenv("HELIOS_FUSE_NEXT_NORM");
    const bool fuse_next = !(fuse_env && fuse_env[0] == '0');
    bool normed_ready = false;
    for (uint32_t i = 0; i < arch.num_layers; i++) {
        const std::string next = fuse_next ? fused_norm_after(arch, i) : std::string();
        build_layer(cb, config, arch, i, batch_size, seq_len, position_offset, cache, next.empty() ? nullptr : &next,
                    normed_ready);
        normed_ready = !next.empty();
    }
    
    // 3. Final norm
    if (!normed_ready) build_final_norm(cb, config, arch, seq_len);
    
    // 4. LM head (logits)
    // En prefill (seq>1) solo importa la ÚLTIMA posición: es de donde sale el
    // token siguiente. Calcular vocab×seq logits para tirar seq-1 filas es el
    // mayor desperdicio del prefill y obliga a descuantizar la matriz entera
    // (1.16 GB en un 8B). Con row_offset el lm_head del prefill es un GEMV y
    // los logits quedan SIEMPRE en la fila 0.
    {
        add_head(cb, arch, S("logits"), seq_len - 1, 1);
    }
    
    return cb;
}

void GraphBuilder::add_head(CommandBuffer& cb, const ArchDescriptor& arch, const std::string& out, uint32_t first, uint32_t rows) const {
    cb.add_matmul(out, S("normed"), WG(arch, arch.lm_head_name.empty() ? arch.embedding_name : arch.lm_head_name));
    cb.commands().back().set("seq_len", rows);
    if (first > 0) cb.commands().back().set("row_offset", first);
    if (!arch.head_lora) return;
    static const OpTypeID op = OpTypeRegistry::instance().get_id("head_lora");
    cb.add_op(op, out).in({S("normed"), WG(arch, "lm_head.lora_down"), WG(arch, "lm_head.lora_up")})
        .set("mid", WG(arch, "lm_head.lora_mid")).set("row_offset", first).set("rows", rows);
}

// ============================================================================
// FORWARD PASS CON REUSE (decode optimizado)
// ============================================================================
// En decode (batch=1, seq=1), el CommandBuffer es idéntico entre tokens
// excepto por cache_position. Esta función:
//   1ª llamada: build completo + indexa qué commands tienen cache_pos params
//   N llamadas: solo actualiza esos params (O(K) donde K ~ 3*num_layers)

const CommandBuffer& GraphBuilder::build_forward_reuse(
    Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const std::string& input_tokens,
    uint32_t batch_size,
    uint32_t seq_len,
    uint32_t position_offset,
    const KVCacheParams* cache
) {
    // Si dimensiones cambian (ej: prefill→decode) o no hay cache → rebuild
    if (cached_decode_.valid &&
        cached_decode_.batch_size == batch_size &&
        cached_decode_.seq_len == seq_len)
    {
        // Fast path: solo actualizar cache_pos params
        if (cache) {
            uint32_t pos = cache->cache_position;
            auto& cmds = cached_decode_.cb.commands();
            for (const auto& ref : cached_decode_.refs) {
                uint32_t val = (ref.kind == CachedDecode::CachePosRef::PLUS_SEQ)
                             ? (pos + seq_len) : pos;
                cmds[ref.cmd_idx].params[ref.param_name] = ParamValue(val);
            }
        }
        return cached_decode_.cb;
    }
    
    // Build completo (primera vez o cambio de dimensiones)
    cached_decode_.cb = build_forward(
        engine, config, arch, input_tokens,
        batch_size, seq_len, position_offset, cache);
    cached_decode_.batch_size = batch_size;
    cached_decode_.seq_len = seq_len;
    cached_decode_.refs.clear();
    
    // Indexar commands que contienen cache_pos-dependent params
    auto& cmds = cached_decode_.cb.commands();
    for (size_t i = 0; i < cmds.size(); i++) {
        const auto& cmd = cmds[i];
        
        // RoPE: "offset" param = cache_pos
        if (cmd.op == op::ROPE() && cmd.has("offset")) {
            cached_decode_.refs.push_back({
                i, "offset", CachedDecode::CachePosRef::DIRECT
            });
        }
        // KV_CACHE_UPDATE: "position" param = cache_pos
        else if (cmd.op == op::KV_CACHE_UPDATE() && cmd.has("position")) {
            cached_decode_.refs.push_back({
                i, "position", CachedDecode::CachePosRef::DIRECT
            });
        }
        // ATTENTION_CACHED: "seq_len" param = cache_pos + seq_len
        else if (cmd.op == op::ATTENTION_CACHED() && cmd.has("seq_len")) {
            cached_decode_.refs.push_back({
                i, "seq_len", CachedDecode::CachePosRef::PLUS_SEQ
            });
        }
    }
    
    cached_decode_.valid = true;
    return cached_decode_.cb;
}

// ============================================================================
// UNA CAPA (la del Qwen4 la compone Qwen4GraphBuilder, en graph_qwen4.cpp)
// ============================================================================

std::string GraphBuilder::fused_norm_after(const ArchDescriptor& arch, uint32_t layer_idx) const {
    if (arch.has_hc() || arch.norm_has_bias) return {};
    if (layer_idx + 1 < arch.num_layers) return W(arch, layer_idx + 1, arch.pre_attn_norm + ".weight");
    return WG(arch, arch.final_norm_name);
}

void GraphBuilder::build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                               uint32_t layer_idx, uint32_t batch_size, uint32_t seq_len, uint32_t position_offset,
                               const KVCacheParams* cache, const std::string* next_norm, bool normed_ready) {
    if (arch.has_hc()) {
        qwen4().build_layer(cb, config, arch, layer_idx, batch_size, seq_len, position_offset, cache);
        return;
    }
    const float eps = config.rms_norm_eps();
    // Norma de entrada: de `hidden` a `normed`, si no la dejó hecha la capa anterior.
    const std::string pre = W(arch, layer_idx, arch.pre_attn_norm + ".weight");
    if (!normed_ready && arch.norm_has_bias) {
        cb.add_layernorm(S("normed"), S("hidden"), pre, W(arch, layer_idx, arch.pre_attn_norm + ".bias"), eps);
    } else if (!normed_ready) {
        cb.add_rmsnorm(S("normed"), S("hidden"), pre, eps);
    }
    if (arch.is_linear(layer_idx)) {
        build_linear_block(cb, config, arch, layer_idx, seq_len, cache);
    } else {
        build_attention_block(cb, config, arch, layer_idx, batch_size, seq_len, position_offset, cache);
    }
    // Norma de la MLP; sin sesgo, con el residual (`residual` = `hidden` + `attn_proj`) en el mismo kernel.
    const std::string post = W(arch, layer_idx, arch.post_attn_norm + ".weight");
    if (arch.norm_has_bias) {
        cb.add_layernorm(S("normed"), S("residual"), post, W(arch, layer_idx, arch.post_attn_norm + ".bias"), eps);
    } else {
        cb.add_add_rmsnorm(S("residual"), S("normed"), S("hidden"), S("attn_proj"), post, eps);
    }
    build_mlp_block(cb, config, arch, layer_idx, batch_size, seq_len);
    if (next_norm) cb.add_add_rmsnorm(S("hidden"), S("normed"), S("residual"), S("mlp_out"), *next_norm, eps);
    else cb.add_add(S("hidden"), S("residual"), S("mlp_out"));
}

void GraphBuilder::build_final_norm(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                                    uint32_t seq_len) {
    if (arch.has_hc()) {
        qwen4().build_final_mixer(cb, config, arch, seq_len);
    } else if (arch.norm_has_bias && !arch.final_norm_bias.empty()) {
        cb.add_layernorm(S("normed"), S("hidden"), WG(arch, arch.final_norm_name), WG(arch, arch.final_norm_bias),
                         config.rms_norm_eps());
    } else {
        cb.add_rmsnorm(S("normed"), S("hidden"), WG(arch, arch.final_norm_name), config.rms_norm_eps());
    }
}

// ============================================================================
// OUTPUT ACCESS
// ============================================================================

TensorInfo* GraphBuilder::get_logits(Engine& engine) const {
    return engine.tensors().get("_s.logits");
}

// ============================================================================
// VALIDATION
// ============================================================================

std::string GraphBuilder::validate_weights(
    const Engine& engine,
    const ModelConfig& config,
    const ArchDescriptor& arch,
    const Gemma4Config* gemma
) const {
    std::ostringstream missing;
    int count = 0;
    
    auto check = [&](const std::string& name) {
        if (!engine.tensors().exists(name)) {
            if (count > 0) missing << ", ";
            missing << name;
            count++;
        }
    };
    
    // Global
    check(WG(arch, arch.embedding_name));
    check(WG(arch, arch.final_norm_name));
    if (!arch.lm_head_name.empty()) {
        check(WG(arch, arch.lm_head_name));
    }
    
    // Per layer
    for (uint32_t i = 0; i < arch.num_layers; i++) {
        check(W(arch, i, arch.pre_attn_norm + ".weight"));
        check(W(arch, i, arch.post_attn_norm + ".weight"));
        
        // QKV
        if (arch.has_fused_qkv) {
            check(W(arch, i, "attn.qkv_proj.weight"));
        } else {
            check(W(arch, i, "attn.q_proj.weight"));
            check(W(arch, i, "attn.k_proj.weight"));
            // Gemma 4 «unified»: las capas globales declaran attention_k_eq_v y
            // no traen v_proj porque V sale de k_proj.  Exigirlo las marcaria
            // como incompletas estando bien formadas.
            const bool k_eq_v = gemma != nullptr &&
                                i < gemma->layers.size() &&
                                gemma->layers[i].k_eq_v();
            if (!k_eq_v) {
                check(W(arch, i, "attn.v_proj.weight"));
            }
        }
        check(W(arch, i, "attn.o_proj.weight"));
        
        // MLP
        if (arch.has_fused_gate_up) {
            check(W(arch, i, "mlp." + arch.mlp_gate_name + ".weight"));
        } else if (arch.has_gate) {
            check(W(arch, i, "mlp." + arch.mlp_gate_name + ".weight"));
            check(W(arch, i, "mlp." + arch.mlp_up_name + ".weight"));
        } else {
            check(W(arch, i, "mlp." + arch.mlp_up_name + ".weight"));
        }
        check(W(arch, i, "mlp." + arch.mlp_down_name + ".weight"));
    }
    
    if (count > 0) {
        return "Missing " + std::to_string(count) + " weight(s): " + missing.str();
    }
    return "";
}

void GraphBuilder::print_scratch_info(const Engine& engine) const {
    if (!scratch_allocated_) {
        std::cout << "GraphBuilder: no scratch allocated" << std::endl;
        return;
    }
    
    size_t total = 0;
    std::cout << "Scratch tensors:" << std::endl;
    for (const auto& name : scratch_names_) {
        auto* t = engine.tensors().get(name);
        if (t) {
            std::cout << "  " << name << " " << (t->size_bytes / 1024) << " KB" << std::endl;
            total += t->size_bytes;
        }
    }
    std::cout << "  TOTAL: " << (total / 1024 / 1024) << " MB" << std::endl;
}

} // namespace helios
