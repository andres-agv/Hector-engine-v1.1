// Modo imagen de helios_runtime: HNF con `image_family` (FLUX.2, hex-image).
#pragma once

#include <string>

namespace helios::runtime {

// Lo que genera el HNF: su familia de imagen o de vídeo. Las dos vacías si es un modelo de chat.
struct FamiliaVisual { std::string imagen, video; };
FamiliaVisual familia_visual(const std::string& hnf);

// Anuncia `ready` con `kind: "image"` y atiende peticiones `image` hasta el fin.
int modo_imagen(const std::string& hnf, const std::string& familia);

}  // namespace helios::runtime
