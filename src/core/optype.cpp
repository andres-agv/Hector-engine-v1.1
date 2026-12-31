// optype.cpp
// HELIOS ENGINE - OpType Registry Implementation
// ==============================================

#include <tuple>
#include "optype.hpp"
#include <stdexcept>
#include <utility>

namespace helios {

// ============================================================================
// OPTYPE REGISTRY
// ============================================================================

OpTypeRegistry& OpTypeRegistry::instance() {
    static OpTypeRegistry instance;
    return instance;
}

OpTypeRegistry::OpTypeRegistry() {
    register_builtins();
}

void OpTypeRegistry::register_builtins() {
    // Usar register_op directamente para evitar recursión via instance()
    OpTypeInfo info;
    
    // Core
    info = OpTypeInfo{}; info.name = "nop"; info.category = "core"; 
    info.min_inputs = 0; info.max_inputs = 0;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "copy"; info.category = "core";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    // Elementwise
    info = OpTypeInfo{}; info.name = "add"; info.category = "elementwise";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "add_bias"; info.category = "elementwise";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "mul"; info.category = "elementwise";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    info = OpTypeInfo{}; info.name = "mul_scalar_tensor"; info.category = "elementwise";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "scale"; info.category = "elementwise";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    // Activations
    info = OpTypeInfo{}; info.name = "silu"; info.category = "activation";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "gelu"; info.category = "activation";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "relu"; info.category = "activation";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "softmax"; info.category = "activation";
    info.min_inputs = 1; info.max_inputs = 1; info.is_reduction = true;
    register_op(info);

    info = OpTypeInfo{}; info.name = "softcap"; info.category = "activation";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);

    info = OpTypeInfo{}; info.name = "silu_mul"; info.category = "activation";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    info = OpTypeInfo{}; info.name = "gelu_mul"; info.category = "activation";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    info = OpTypeInfo{}; info.name = "gelu_mul_rounded"; info.category = "activation";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    
    // Normalization
    info = OpTypeInfo{}; info.name = "rmsnorm"; info.category = "norm";
    info.min_inputs = 1; info.max_inputs = 2;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "layernorm"; info.category = "norm";
    info.min_inputs = 2; info.max_inputs = 3;
    register_op(info);

    info = OpTypeInfo{}; info.name = "add_rmsnorm"; info.category = "norm";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);

    // Inputs: x, w1, hidden (hidden is also the output). Optional "scalar",
    // "norm2_weight" and "normed" name further tensors.
    info = OpTypeInfo{}; info.name = "rmsnorm_residual"; info.category = "norm";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);
    
    // Linear algebra
    info = OpTypeInfo{}; info.name = "matmul"; info.category = "linear";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    
    // Position encoding
    info = OpTypeInfo{}; info.name = "rope"; info.category = "position";
    info.min_inputs = 1; info.max_inputs = 2;
    register_op(info);
    
    // Attention
    info = OpTypeInfo{}; info.name = "attention"; info.category = "attention";
    info.min_inputs = 3; info.max_inputs = 4;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "attention_cached"; info.category = "attention";
    info.min_inputs = 5; info.max_inputs = 5;  // Q, K_cache, V_cache, K_new, V_new
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "kv_cache_update"; info.category = "attention";
    info.min_inputs = 2; info.max_inputs = 2;  // K/V new, K/V cache
    register_op(info);

    info = OpTypeInfo{}; info.name = "qk_norm_rope"; info.category = "attention";
    info.min_inputs = 4; info.max_inputs = 4;
    register_op(info);

    info = OpTypeInfo{}; info.name = "attention_prefill_cached"; info.category = "attention";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);

    // Qwen3.5: capa Gated DeltaNet y atención con puerta (kernels/models/delta_net.cu).
    info = OpTypeInfo{}; info.name = "causal_conv_silu"; info.category = "attention";
    info.min_inputs = 3; info.max_inputs = 3;      // entrada, pesos, estado
    register_op(info);
    info = OpTypeInfo{}; info.name = "gated_delta_rule"; info.category = "attention";
    info.min_inputs = 8; info.max_inputs = 8;      // mixed, z, a, b, a_log, dt_bias, norma, estado
    register_op(info);
    info = OpTypeInfo{}; info.name = "split_query_gate"; info.category = "attention";
    info.min_inputs = 2; info.max_inputs = 2;      // q_proj doble, y la puerta (se escribe)
    register_op(info);
    info = OpTypeInfo{}; info.name = "sigmoid_mul"; info.category = "attention";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);
    // Qwen4 MoE: hyper-connections y PLE de n-gramas (kernels/models/hyper_conn.cu).
    for (const auto& [name, inputs] : std::initializer_list<std::pair<const char*, int>>{
            {"hc_rmsnorm", 2},      // entrada, peso de toda la fila
            {"hc_expand", 1},
            {"hc_act", 1},          // en su sitio
            {"hc_mix", 2},          // Hn, u
            {"hc_inject", 2},       // la salida es H; pesos por corriente, salida del bloque
            {"ple_ngram", 3},       // tokens, historia (se escribe), enteros de la PLE
            {"ple_lookup", 2},      // tabla, ids
            {"ple_gate", 3},        // clave normalizada, consulta normalizada, valor
            {"qsa_index", 4},       // q y k del indexador, norma de q, claves y posiciones (se escriben)
            {"qsa_compress", 3},    // claves, posiciones, norma de k
            {"qsa_select", 3}}) {   // consultas, claves comprimidas, puntuaciones de trabajo
        info = OpTypeInfo{}; info.name = name; info.category = "qwen4";
        info.min_inputs = inputs; info.max_inputs = inputs;
        if (std::string(name) == "qsa_select") info.max_inputs = 4;   // y en el decode, la lista de elegidos
        register_op(info);
    }
    // Inkling 2 (kernels/models/inkling2.cu, src/inkling2/inkling2_model.cpp).
    for (const auto& [name, low, high] : std::initializer_list<std::tuple<const char*, int, int>>{
            {"ink_rmsnorm", 1, 2},     // x [, peso]
            {"ink_block_res", 2, 0},   // consultas, actual, estados...
            {"ink_conv", 3, 4},        // x, pesos, estado [, tomas del token]
            {"ink_head_norm", 1, 2},   // x [, escala]
            {"ink_attention", 6, 6},   // q, k, v, rel, tabla, sumidero
            {"ink_gate_input", 2, 2},  // h, mensaje
            {"ink_gate_mix", 4, 4},    // h, mensaje, olvido, ganancia
            {"ink_add", 2, 2},
            {"ink_copy", 1, 1},
            {"ink_put_rows", 1, 1}}) {  // filas FP16 (una imagen) sobre el estado FP32
        info = OpTypeInfo{}; info.name = name; info.category = "inkling2";
        info.min_inputs = uint8_t(low); info.max_inputs = uint8_t(high);
        register_op(info);
    }
    // Muse Glimmer 1.5 (kernels/models/glimmer.cu, src/glimmer/glimmer_model.cpp).
    for (const auto& [name, inputs] : std::initializer_list<std::pair<const char*, int>>{
            {"fq4_input", 1},       // x FP16; la salida es la entrada INT8 de las matmul_fq4 que la comparten
            {"matmul_fq4", 2},      // entrada INT8, peso
            {"glim_norm", 2},       // residuo FP32, peso; salida FP16
            {"glim_add_norm", 2},   // la salida es el residuo; y FP16, peso
            // El borrador de Glimmer (glimmer_draft.hpp).
            {"glim_attention", 4},  // q, K, V y memoria de trabajo: hasta 16 filas
            {"glim_capture", 1},    // residuo FP32; a sus columnas de lo capturado
            {"draft_widen", 1},     // FP16 a FP32
            {"draft_conv", 3},      // x, coeficientes del puesto, coeficientes fijos
            {"draft_attention", 3}, // q, K y V con el bloque detrás del contexto
            {"draft_topk", 1},      // logits; salen los ids
            {"draft_select", 6}}) { // bloque, ids, valores, estado y las dos tablas del selector
        info = OpTypeInfo{}; info.name = name; info.category = "glimmer";
        info.min_inputs = inputs; info.max_inputs = inputs;
        register_op(info);
    }
    // FLUX.2 [klein]: el transformer de difusión (kernels/models/flux2.cu, src/diffusion/flux2/flux2_dit.cpp).
    for (const auto& [name, inputs] : std::initializer_list<std::pair<const char*, int>>{
            {"flux2_ln_mod", 2},     // residuo FP32, modulación
            {"flux2_gated_add", 2},  // la salida es el residuo; modulación, y
            {"flux2_to_f32", 1},
            {"flux2_swiglu", 1},
            {"flux2_qk_prep", 7},    // q, k, v, normas de q y k, tablas cos y sin
            {"flux2_copy_cols", 1},
            {"flux2_euler", 1},      // la salida son los latentes FP32; velocidad
            {"flux2_matmul_f32", 2},     // entrada FP16, peso (cualquier formato); salida FP32
            {"flux2_gated_add_bias", 3},   // la salida es el residuo; modulación, y FP32, sesgo
            {"flux2_gelu_scale_f32", 2},   // capa oculta FP32 y sesgo; salida FP16 escalada por fila
            {"flux2_abs_max_scale", 2}}) {  // x FP32 y sesgo; la salida es la escala (un float)
        info = OpTypeInfo{}; info.name = name; info.category = "flux2";
        info.min_inputs = inputs; info.max_inputs = inputs;
        register_op(info);
    }
    // Entrada FP32 y sesgo; opcionales, la norma por cabeza y las tablas cos y sin (q y k).
    info = OpTypeInfo{}; info.name = "flux2_head_prep_f32"; info.category = "flux2";
    info.min_inputs = 2; info.max_inputs = 5;
    register_op(info);
    // Wan 2.2: el transformer de difusión y el codificador UMT5 (kernels/models/wan22.cu).
    for (const auto& [name, low, high] : std::initializer_list<std::tuple<const char*, int, int>>{
            {"wan_rmsnorm_f32", 2, 2},       // residuo FP32, peso
            {"wan_qk_norm", 2, 4},           // la salida es q o k; sesgo, peso y, opcionales, cos y sin
            {"wan_ln_affine", 3, 3},         // residuo FP32, peso, sesgo
            {"wan_gelu_bias", 1, 1},         // en el sitio; sesgo
            {"wan_lora", 3, 3},              // x, down, up; la salida se suma a lo que haya
            {"wan_add", 1, 2},               // la salida es el residuo; y, sesgo opcional
            {"wan_geglu_scale", 2, 2},       // gate y up FP32; salida FP16 escalada por fila
            {"wan_text_attention", 5, 5},    // q, k, v, cubos, sesgo relativo
            {"wan_cross_attention", 3, 3},
            {"wan_put_columns", 1, 1},       // copia la entrada en las primeras columnas de la salida
            {"wan_euler", 1, 1}}) {          // la salida son los latentes FP32; velocidad
        info = OpTypeInfo{}; info.name = name; info.category = "wan22";
        info.min_inputs = uint8_t(low); info.max_inputs = uint8_t(high);
        register_op(info);
    }
    // La LoRA de la cabeza (kernels/matmul/head_lora.cu): normed, down, up; se suma a los logits que haya.
    info = OpTypeInfo{}; info.name = "head_lora"; info.category = "linear";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);
    // MoE de Qwen: entrada del enrutador sin escalar, y la suma del experto compartido.
    info = OpTypeInfo{}; info.name = "moe_widen"; info.category = "moe";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    info = OpTypeInfo{}; info.name = "moe_add_gated_shared"; info.category = "moe";
    info.min_inputs = 3; info.max_inputs = 3;      // entrada de la MLP, puerta, salida de los expertos
    register_op(info);
    // Inkling 2 y MiniCPM5: enrutador sigmoide. Salida: índices [filas, K]. Entradas: logits, sesgo y
    // pesos [filas, K], que el kernel también escribe. `rows`, `top_k` y `scale` van en el comando.
    info = OpTypeInfo{}; info.name = "moe_route_sigmoid"; info.category = "moe";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);
    
    // Quantization
    info = OpTypeInfo{}; info.name = "dequant"; info.category = "quantization";
    info.min_inputs = 1; info.max_inputs = 1; info.is_quantized = true;
    register_op(info);
    
    // Memory
    info = OpTypeInfo{}; info.name = "reshape"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1; info.is_inplace = true;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "transpose"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "concat"; info.category = "memory";
    info.min_inputs = 2; info.max_inputs = 0;  // unlimited
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "split"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "split_qkv"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1;  // Input: fused QKV
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "split_half"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1;  // Input: fused tensor
    register_op(info);
    
    info = OpTypeInfo{}; info.name = "embedding"; info.category = "memory";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    // Replaces complete rows in an existing activation tensor. The source
    // rows and their INT32 destination indices are separate inputs so the op
    // remains capturable by CUDA Graphs.
    info = OpTypeInfo{}; info.name = "scatter_rows"; info.category = "memory";
    info.min_inputs = 2; info.max_inputs = 2; info.is_inplace = true;
    register_op(info);

    info = OpTypeInfo{}; info.name = "ple_slice"; info.category = "memory";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);


    info = OpTypeInfo{}; info.name = "moe_router_input"; info.category = "moe";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    info = OpTypeInfo{}; info.name = "moe_logits"; info.category = "moe";
    info.min_inputs = 2; info.max_inputs = 2;
    register_op(info);

    // Gemma 4 MoE. Salida: indices [tokens,K]. Entradas: logits, escala por
    // experto y pesos [tokens,K], que el kernel tambien escribe.
    info = OpTypeInfo{}; info.name = "moe_route"; info.category = "moe";
    info.min_inputs = 3; info.max_inputs = 3;
    register_op(info);

    // Entradas: filas, indices, pesos, gate_up [E,2I,H] y down [E,H,P], con
    // P las columnas fisicas de I. Sincroniza y lee indices en la CPU: no entra
    // en un CUDA Graph.
    // Con caché de expertos, tres más: los de la caché (gate_up y down) y su mapa.
    info = OpTypeInfo{}; info.name = "moe_experts"; info.category = "moe";
    info.min_inputs = 5; info.max_inputs = 8;
    register_op(info);

    // Las mismas entradas para un token, mas tres scratch: [K,2I], [K,P] y [K,H].
    // Con caché de expertos, cuatro más: los de la caché, su mapa y el registro del token.
    info = OpTypeInfo{}; info.name = "moe_experts_decode"; info.category = "moe";
    info.min_inputs = 8; info.max_inputs = 12;
    register_op(info);

    info = OpTypeInfo{}; info.name = "pad_columns"; info.category = "moe";
    info.min_inputs = 1; info.max_inputs = 1;
    register_op(info);
}

OpTypeID OpTypeRegistry::register_op(const OpTypeInfo& info) {
    if (info.name.empty()) {
        throw std::runtime_error("Op name cannot be empty");
    }
    
    // Check for duplicate name
    if (by_name_.count(info.name)) {
        throw std::runtime_error("Op already registered: " + info.name);
    }
    
    OpTypeID id = next_id_++;
    
    OpTypeInfo stored = info;
    stored.id = id;
    
    by_id_[id] = stored;
    by_name_[info.name] = id;
    
    return id;
}

const OpTypeInfo* OpTypeRegistry::get(OpTypeID id) const {
    auto it = by_id_.find(id);
    return (it != by_id_.end()) ? &it->second : nullptr;
}

const OpTypeInfo* OpTypeRegistry::get(const std::string& name) const {
    auto it = by_name_.find(name);
    if (it == by_name_.end()) return nullptr;
    return get(it->second);
}

OpTypeID OpTypeRegistry::get_id(const std::string& name) const {
    auto it = by_name_.find(name);
    return (it != by_name_.end()) ? it->second : OP_INVALID;
}

bool OpTypeRegistry::exists(const std::string& name) const {
    return by_name_.count(name) > 0;
}

bool OpTypeRegistry::exists(OpTypeID id) const {
    return by_id_.count(id) > 0;
}

} // namespace helios
