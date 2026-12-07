#include "imagenes.hpp"

#include <climits>
#include <cstdlib>
#include <cstring>

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y,
                                     int* channels_in_file, int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

namespace helios::server {

namespace {

bool base64_decode(const char* data, size_t size, std::string* out) {
    out->clear();
    out->reserve(size / 4 * 3);
    uint32_t bits = 0;
    int count = 0;
    for (size_t i = 0; i < size; ++i) {
        const char c = data[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == '\n' || c == '\r') continue;
        else return false;
        bits = (bits << 6) | static_cast<uint32_t>(v);
        if (++count == 4) {
            *out += static_cast<char>(bits >> 16);
            *out += static_cast<char>(bits >> 8);
            *out += static_cast<char>(bits);
            bits = 0;
            count = 0;
        }
    }
    if (count == 3) { *out += static_cast<char>(bits >> 10); *out += static_cast<char>(bits >> 2); }
    else if (count == 2) *out += static_cast<char>(bits >> 4);
    else if (count == 1) return false;
    return true;
}

// PNG o JPEG ya en memoria -> RGB8. El alfa se descarta; stb no aplica la
// orientación EXIF de los JPEG.
bool decode_png_jpeg(const std::string& bytes, Image* image, std::string* error) {
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = bytes.size() > size_t(INT_MAX) ? nullptr
        : stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()),
                                static_cast<int>(bytes.size()), &width, &height, &channels, 3);
    if (!pixels) {
        *error = "no se pudo decodificar la imagen (se admiten PNG y JPEG de hasta 8192 px de lado)";
        return false;
    }
    image->width = static_cast<uint32_t>(width);
    image->height = static_cast<uint32_t>(height);
    image->rgb.assign(reinterpret_cast<const char*>(pixels), size_t(width) * height * 3);
    stbi_image_free(pixels);
    return true;
}

}  // namespace

// data:image/png;base64,... | data:image/jpeg;base64,... |
// data:image/x-rgb8;width=W;height=H;base64,...
bool parse_image_url(const std::string& url, Image* image, std::string* error) {
    const std::string prefix = "data:image/x-rgb8;";
    const size_t comma = url.find(',');
    if (url.compare(0, 5, "data:") != 0 || comma == std::string::npos) {
        *error = "la imagen debe venir en una URL data: (PNG, JPEG o image/x-rgb8 en base64); "
                 "no se descargan URLs http";
        return false;
    }
    if (url.compare(0, prefix.size(), prefix) != 0) {
        std::string bytes;
        if (url.compare(0, comma, "data:image/png;base64") != 0 &&
            url.compare(0, comma, "data:image/jpeg;base64") != 0 &&
            url.compare(0, comma, "data:image/jpg;base64") != 0) {
            *error = "tipo de imagen no admitido: " + url.substr(0, comma < 64 ? comma : 64) +
                     " (se admiten image/png, image/jpeg e image/x-rgb8, en base64)";
            return false;
        }
        if (!base64_decode(url.data() + comma + 1, url.size() - comma - 1, &bytes)) {
            *error = "la imagen no es base64 válido";
            return false;
        }
        return decode_png_jpeg(bytes, image, error);
    }
    const std::string params = url.substr(prefix.size(), comma - prefix.size());
    const auto number = [&](const char* key) -> uint32_t {
        const size_t at = params.find(key);
        return at == std::string::npos ? 0u
            : static_cast<uint32_t>(std::strtoul(params.c_str() + at + std::strlen(key), nullptr, 10));
    };
    image->width = number("width=");
    image->height = number("height=");
    if (params.find("base64") == std::string::npos ||
        !base64_decode(url.data() + comma + 1, url.size() - comma - 1, &image->rgb)) {
        *error = "la imagen no es base64 válido";
        return false;
    }
    if (image->width == 0 || image->height == 0 || image->width > 8192 || image->height > 8192 ||
        image->rgb.size() != size_t(image->width) * image->height * 3) {
        *error = "la imagen RGB8 no mide width*height*3 bytes";
        return false;
    }
    return true;
}

uint64_t fnv1a(uint64_t h, const void* data, size_t size) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

}  // namespace helios::server
