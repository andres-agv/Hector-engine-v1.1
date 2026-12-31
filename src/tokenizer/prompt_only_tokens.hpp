// src/tokenizer/prompt_only_tokens.hpp
// Los tokens que solo puede escribir el prompt: las marcas que rodean una imagen o un
// audio y su relleno. El modelo los ve al leer un adjunto, pero no forman parte de
// ninguna respuesta, así que el muestreo los veta (`Sampler::set_banned_tokens`).
// Sin el veto, el Gemma 4 12B soltó un `<image|>` en mitad de una frase
// («¿En qué puedo<image|>ayudarte?», 2026-12-13): el motor lo pasó al texto y quedó
// también en el KV.
//
// Todo sale del HNF, sin listas por familia:
// - las claves de ids de adjuntos de cada bloque (Qwen las trae en el de texto; Gemma,
//   en los de visión y audio);
// - lo que el prompt escribe en el sitio de cada adjunto (`chat_image`, `chat_audio`),
//   solo si son tokens añadidos del tokenizer: si fuera texto normal, vetarlo
//   prohibiría palabras.
// Nunca se vetan las marcas que el modelo sí escribe (fin, turno, razonamiento).
#pragma once

#include "hnf_model_config.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace helios {

inline const std::vector<std::string>& prompt_only_token_keys() {
    static const std::vector<std::string> keys = {
        "image_token_id", "image_start_token_id", "image_end_token_id", "boi_token_id", "eoi_token_id",
        "audio_token_id", "boa_token_id", "eoa_token_id",
        "video_token_id", "vision_start_token_id", "vision_end_token_id",
    };
    return keys;
}

inline std::vector<int32_t> prompt_only_tokens(
        const std::vector<const ModelConfig*>& configs,
        const std::vector<std::string>& markers,
        const std::function<std::vector<int32_t>(const std::string&)>& encode,
        const std::function<bool(int32_t)>& is_added,
        const std::vector<int32_t>& model_writes) {
    std::vector<int32_t> out;
    for (const ModelConfig* config : configs) {
        if (!config) continue;
        for (const std::string& key : prompt_only_token_keys()) {
            const int64_t id = config->get<int64_t>(key, -1);
            if (id >= 0) out.push_back(static_cast<int32_t>(id));
        }
    }
    for (const std::string& marker : markers) {
        if (marker.empty()) continue;
        const std::vector<int32_t> ids = encode(marker);
        if (!ids.empty() && std::all_of(ids.begin(), ids.end(), is_added))
            out.insert(out.end(), ids.begin(), ids.end());
    }
    out.erase(std::remove_if(out.begin(), out.end(), [&](int32_t id) {
        return std::find(model_writes.begin(), model_writes.end(), id) != model_writes.end();
    }), out.end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace helios
