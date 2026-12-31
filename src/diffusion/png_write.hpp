// PNG de 8 bits, RGB o RGBA, comprimido con un deflate propio: sin zlib, igual en Linux y Windows.
// Cada fila lleva el filtro que menos suma (como libpng), y el flujo va en bloques con códigos de
// Huffman propios y LZ77 con cadenas de hash. Un 1024² fotográfico ocupa en torno a la mitad que sin
// comprimir; lo que importa es no mandar 3 MB por imagen, no ganar a zlib -9.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

// `pixels`: alto × ancho × `channels` bytes (3: RGB, 4: RGBA), fila a fila. Devuelve el fichero entero.
std::vector<uint8_t> encode_png(const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height, uint32_t channels);
bool write_png(const std::string& path, const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height, uint32_t channels);

inline std::vector<uint8_t> encode_png_rgb(const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height) {
    return encode_png(rgb, width, height, 3);
}
inline bool write_png_rgb(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height) {
    return write_png(path, rgb, width, height, 3);
}

// Flujo zlib (RFC 1950) con `data` comprimido; está aparte para probarlo solo.
std::vector<uint8_t> zlib_compress(const std::vector<uint8_t>& data);

}  // namespace helios
