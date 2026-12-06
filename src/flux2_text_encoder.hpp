// Codificador de texto de FLUX.2 [klein]: un Qwen3 del que se toman los estados ocultos de varias
// capas y se concatenan por canal. Es lo que el DiT recibe como contexto.
//
// El prompt llega ya con la plantilla del chat (turno de usuario, sin razonar) y se rellena hasta
// `text_max_tokens` con `text_pad_token_id`, como el pipeline de diffusers. Los rellenos también
// entran al DiT, así que se calculan igual que en transformers: cada uno solo ve las claves del
// prompt real (su máscara de relleno), con el RoPE de su posición. Lo hace el límite de claves de
// la atención de prefill (`KVCacheParams::key_limit`).
//
// El bloque de texto del HNF tiene que estar cargado (load_block(BLOCK_TEXT_MODEL)).
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class Flux2TextEncoder {
public:
    // Lee de la configuración las capas, los tokens y el relleno; reserva la caché, la entrada y
    // la salida. Lanza si el HNF no es de FLUX.2.
    void prepare(Engine& engine, const ModelConfig& config);

    // Codifica `ids` (ya con la plantilla; se cortan a `tokens()` si son más). Deja en
    // `output()` [tokens, capas × hidden] FP16 en la GPU. Devuelve cuántos tokens son reales.
    uint32_t encode(Engine& engine, const ModelConfig& config, const std::vector<int32_t>& ids);

    static constexpr const char* kOutput = "_f2.prompt_embeds";
    const char* output() const { return kOutput; }
    uint32_t tokens() const { return tokens_; }
    uint32_t width() const { return uint32_t(layers_.size()) * hidden_; }
    const std::vector<uint32_t>& layers() const { return layers_; }

private:
    GraphBuilder graph_;
    ArchDescriptor arch_;
    std::vector<uint32_t> layers_;   // hidden_states[k] de transformers: salida de k capas
    uint32_t tokens_ = 0;
    uint32_t hidden_ = 0;
    int32_t pad_ = 0;
};

}  // namespace helios
