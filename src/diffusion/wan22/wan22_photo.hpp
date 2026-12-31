// La foto de la que parte un vídeo de Wan 2.2 I2V: qué tamaño le toca al vídeo y cómo se encaja en él.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace helios {

struct Wan22Photo {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;   // RGB de 8 bits, fila a fila, sin relleno
    bool empty() const { return rgb.empty(); }
};

// El tamaño (ancho, alto) con el área `area` y la proporción de la foto, en múltiplos de `multiple`, como hace la
// referencia. Con uno de los dos lados dado (el otro, 0), sale el que falta. Las proporciones van de 1:3 a 3:1.
std::pair<uint32_t, uint32_t> wan22_size_for(const Wan22Photo& photo, uint64_t area, uint32_t multiple, uint32_t width = 0, uint32_t height = 0);

// La foto a width × height: recortada al centro a esa proporción y con Lanczos. [3, height, width], de −1 a 1.
std::vector<float> wan22_fit_photo(const Wan22Photo& photo, uint32_t width, uint32_t height);

}  // namespace helios
