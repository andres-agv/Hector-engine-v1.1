// src/graph_qwen4.hpp
// ============================================================================
// Qwen4GraphBuilder: la capa y la cabeza del Qwen4 sobre GraphBuilder
// ============================================================================
//
// El Qwen4 es el Qwen3.6 con hyper-connections y PLE de n-gramas (ver graph_qwen4.cpp). Sus
// bloques (atención, lineal, MLP) son los del camino general; lo que cambia es cómo se componen:
// en vez de norma, bloque y residual, un mezclador de corrientes deja la entrada del bloque y su
// salida se inyecta en cada corriente. Esto es una vista sobre un GraphBuilder (como
// Gemma4GraphBuilder): GraphBuilder::build_layer y la norma final le pasan el Qwen4.
#pragma once

#include "graph_builder.hpp"

namespace helios {

class Qwen4GraphBuilder {
public:
    explicit Qwen4GraphBuilder(GraphBuilder& base) : b_(base) {}

    // Lo que traen las propiedades del HNF y las formas de los tensores (en detect_architecture).
    static void detect(const TensorLookup& tensors, const std::string& prefix, const ModelConfig& config,
                       ArchDescriptor& arch);
    static void detect_qsa(const TensorLookup& tensors, const std::string& prefix, const ModelConfig& config,
                           ArchDescriptor& arch);
    // Las corrientes y la PLE (en allocate_scratch).
    void allocate_scratch(Engine& engine, const ArchDescriptor& arch, uint32_t batch, uint32_t seq);

    // Una capa: la PLE si es su capa, mezclador, bloque, inyección, mezclador, MLP, inyección.
    void build_layer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                     uint32_t batch_size, uint32_t seq_len, uint32_t position_offset, const KVCacheParams* cache);
    // La capa MTP sobre las corrientes de `hc` y el token de `mtp_tokens`: deja la propuesta en
    // `logits` y sus corrientes en `hc` (ver graph_qwen4.cpp).
    void build_mtp(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t seq_len,
                   uint32_t position_offset, const KVCacheParams* cache);
    // El último mezclador, que hace de norma final: deja `normed` para la cabeza.
    void build_final_mixer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                           uint32_t seq_len);

    // El estado de la PLE de su capa en una sesión: la convolución y la historia de los n-gramas.
    static std::string ple_conv_name(const std::string& kv_prefix, uint32_t layer);
    static std::string ple_history_name(const std::string& kv_prefix, uint32_t layer);

private:
    // Un mezclador de las corrientes de `hc` con los pesos `base` + norm, down, up (e inject).
    // Deja la entrada del bloque en `normed` y, con `inject`, el peso de cada corriente en `hc_inj`.
    void build_mixer(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch,
                     const std::string& base, bool inject, uint32_t seq_len);
    // Suma a cada corriente de `hc` la salida `block` del bloque por su peso.
    void build_inject(CommandBuffer& cb, const ArchDescriptor& arch, const std::string& block);
    // La PLE de n-gramas de su capa, sumada a `hc` antes del primer mezclador.
    void build_ple(CommandBuffer& cb, const ModelConfig& config, const ArchDescriptor& arch, uint32_t layer_idx,
                   uint32_t batch_size, uint32_t seq_len, const KVCacheParams* cache);

    static std::string S(const std::string& name) { return GraphBuilder::S(name); }
    std::string W(const ArchDescriptor& arch, uint32_t layer, const std::string& component) const {
        return b_.W(arch, layer, component);
    }

    GraphBuilder& b_;
};

}  // namespace helios
