// hnf_model_config.hpp
// Configuración genérica de un bloque (pares clave-valor) y entrada del manifiesto
// de tensores de un HNF.

#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace helios {

// ============================================================================
// MODEL CONFIG (from execution_hints)
// ============================================================================

// ============================================================================
// CONFIG VALUE - Generic value holder for execution hints
// ============================================================================


using ConfigValue = std::variant<int64_t, double, std::string, bool>;

// ============================================================================
// MODEL CONFIG - Generic parameter storage
// ============================================================================
// El motor NO asume qué parámetros existen - HEXOS/HERA definen.
// Cada arquitectura (Transformer, SSM, RWKV, etc.) usa sus propios parámetros.

struct ModelConfig {
    // Generic parameter storage
    std::unordered_map<std::string, ConfigValue> params;
    
    // ========================================
    // TYPED ACCESSORS (convenience, not hardcoding)
    // ========================================
    
    template<typename T>
    T get(const std::string& key, T default_val) const {
        auto it = params.find(key);
        if (it == params.end()) return default_val;
        
        if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, int> || 
                      std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>) {
            if (auto* v = std::get_if<int64_t>(&it->second)) 
                return static_cast<T>(*v);
        } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
            if (auto* v = std::get_if<double>(&it->second)) 
                return static_cast<T>(*v);
            if (auto* v = std::get_if<int64_t>(&it->second)) 
                return static_cast<T>(*v);
        } else if constexpr (std::is_same_v<T, std::string>) {
            if (auto* v = std::get_if<std::string>(&it->second)) 
                return *v;
        } else if constexpr (std::is_same_v<T, bool>) {
            if (auto* v = std::get_if<bool>(&it->second)) 
                return *v;
            if (auto* v = std::get_if<int64_t>(&it->second)) 
                return *v != 0;
        }
        return default_val;
    }
    
    bool has(const std::string& key) const {
        return params.find(key) != params.end();
    }
    
    void set(const std::string& key, ConfigValue value) {
        params[key] = std::move(value);
    }
    
    // ========================================
    // COMMON ACCESSORS (for readability, NOT hardcoding)
    // These just call get() with standard names
    // ========================================
    
    // Dimensions
    uint32_t num_hidden_layers() const { return get<uint32_t>("num_hidden_layers", 0); }
    uint32_t hidden_size() const { return get<uint32_t>("hidden_size", 0); }
    uint32_t intermediate_size() const { return get<uint32_t>("intermediate_size", 0); }
    uint32_t vocab_size() const { return get<uint32_t>("vocab_size", 0); }
    
    // Attention
    uint32_t num_attention_heads() const { return get<uint32_t>("num_attention_heads", 0); }
    uint32_t num_key_value_heads() const { return get<uint32_t>("num_key_value_heads", 0); }
    uint32_t head_dim() const { return get<uint32_t>("head_dim", 128); }
    std::string attention_type() const { return get<std::string>("attention_type", "gqa"); }
    
    // Normalization
    std::string norm_type() const { return get<std::string>("norm_type", "rmsnorm"); }
    float rms_norm_eps() const { return get<float>("rms_norm_eps", 1e-6f); }
    
    // RoPE
    float rope_theta() const { return get<float>("rope_theta", 10000.0f); }
    
    // Identity
    std::string arch() const { return get<std::string>("arch", "unknown"); }
};

// ============================================================================
// TENSOR ENTRY (from manifest)
// ============================================================================

struct TensorEntry {
    std::string name;
    std::string dtype;              // "fp16", "bf16", "hq4k", "hq5k"
    std::string block;              // "text_model", "vision", etc.
    std::vector<uint32_t> shape;
    uint64_t offset;                // Offset within block
    uint64_t size;                  // Size in bytes
};
} // namespace helios
