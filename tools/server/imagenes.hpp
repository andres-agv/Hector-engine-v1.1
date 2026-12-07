// Imágenes de los mensajes de helios_server: URLs `data:` a píxeles RGB8.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace helios::server {

struct Image {
    uint32_t width = 0, height = 0;
    std::string rgb;
};

// data:image/png;base64,... | data:image/jpeg;base64,... |
// data:image/x-rgb8;width=W;height=H;base64,...
bool parse_image_url(const std::string& url, Image* image, std::string* error);

// FNV-1a de 64 bits encadenado: identifica las imágenes de un turno.
uint64_t fnv1a(uint64_t h, const void* data, size_t size);

}  // namespace helios::server
