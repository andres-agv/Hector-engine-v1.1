// El PNG propio (PngWriteTest): RGB y RGBA de varias clases (degradados, ruido, plano, una imagen de
// una fila o una columna, más de 64 K símbolos por bloque) vuelven idénticos al leerlos con stb_image,
// y lo que tiene estructura sale bastante más pequeño que sin comprimir.
#include "png_write.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file,
                                     int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

using namespace helios;

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

std::vector<uint8_t> picture(uint32_t width, uint32_t height, uint32_t channels, int kind) {
    std::vector<uint8_t> p(size_t(width) * height * channels);
    std::mt19937 rng(uint32_t(kind * 7919 + width));
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x)
            for (uint32_t c = 0; c < channels; ++c) {
                uint8_t v = 0;
                switch (kind) {
                    case 0: v = uint8_t(std::lround(127.5 + 120 * std::sin(x * 0.013 + c) * std::cos(y * 0.021 - c))); break;
                    case 1: v = uint8_t(rng()); break;
                    case 2: v = uint8_t(c == 3 ? 0 : 200); break;
                    default: v = uint8_t((x / 37 + y / 23 + c) % 5 * 60 + (rng() & 3)); break;   // bloques con algo de grano
                }
                p[(size_t(y) * width + x) * channels + c] = v;
            }
    return p;
}

size_t round_trip(const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height, uint32_t channels, const std::string& name) {
    const std::vector<uint8_t> png = encode_png(pixels, width, height, channels);
    int w = 0, h = 0, n = 0;
    unsigned char* back = stbi_load_from_memory(png.data(), int(png.size()), &w, &h, &n, 0);
    require(back != nullptr, name + ": stb_image no lo lee");
    const bool same = w == int(width) && h == int(height) && n == int(channels) &&
                      std::equal(pixels.begin(), pixels.end(), back);
    stbi_image_free(back);
    require(same, name + ": no vuelve igual");
    return png.size();
}

}  // namespace

int main() {
    try {
        for (uint32_t channels : {3u, 4u}) {
            for (int kind = 0; kind < 4; ++kind) {
                const std::string name = std::to_string(channels) + " canales, clase " + std::to_string(kind);
                const size_t raw = size_t(512) * 384 * channels;
                const size_t size = round_trip(picture(512, 384, channels, kind), 512, 384, channels, name);
                std::printf("%s: %zu → %zu bytes (%.0f %%)\n", name.c_str(), raw, size, 100.0 * double(size) / double(raw));
                if (kind == 0 || kind == 2) require(size < raw / 3, name + ": apenas comprime");
                if (kind == 1) require(size < raw + raw / 50, name + ": el ruido crece demasiado");
            }
            round_trip(picture(1, 1, channels, 1), 1, 1, channels, "1×1");
            round_trip(picture(1000, 1, channels, 0), 1000, 1, channels, "una fila");
            round_trip(picture(1, 1000, channels, 3), 1, 1000, channels, "una columna");
        }
        // Un 1024² fotográfico: varios bloques y la ventana entera.
        const std::vector<uint8_t> big = picture(1024, 1024, 3, 0);
        require(round_trip(big, 1024, 1024, 3, "1024²") < big.size() / 3, "1024²: apenas comprime");
        std::printf("PASS: PNG RGB y RGBA comprimidos, idénticos al leerlos\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
