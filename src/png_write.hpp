// PNG RGB de 8 bits sin comprimir (bloques deflate «stored»): sin zlib, igual en Linux y Windows.
// Un 1024×1024 ocupa unos 3 MB; comprimir es trabajo pendiente si hace falta.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

// `rgb`: alto × ancho × 3 bytes, fila a fila. Devuelve el fichero PNG entero.
std::vector<uint8_t> encode_png_rgb(const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height);
bool write_png_rgb(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height);

}  // namespace helios
