// Modo imagen de helios_runtime: HNF con `image_family` (FLUX.2, hex-image).
#pragma once

#include <string>

namespace helios::runtime {

// La familia de imagen que declara el HNF, o vacío si es un modelo de chat.
std::string familia_de_imagen(const std::string& hnf);

// Anuncia `ready` con `kind: "image"` y atiende peticiones `image` hasta el fin.
int modo_imagen(const std::string& hnf, const std::string& familia);

}  // namespace helios::runtime
