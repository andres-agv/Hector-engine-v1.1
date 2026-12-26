// Genera un vídeo con Wan 2.2 A14B (4 pasos) en el motor, de principio a fin: desde texto o, con un HNF I2V, desde una foto y texto.
//
//     wan22_generate <modelo.hnf> "<prompt>" <salida.mp4> [--foto foto.png] [--width W --height H] [--frames N] [--seed N]
//                    [--quality N] [--repite N] [--lora <high>[,<low>][,<fuerza>]]...
//
// --lora se puede repetir. La pareja de ficheros de la LoRA (high_noise y low_noise), o uno solo si trae
// los dos modelos; "-" en lugar de uno deja ese modelo sin ella. Fuerza 1 si no se dice.
//
// --foto (PNG o JPEG) es el primer cuadro: la piden los modelos I2V y los T2V no la admiten. El tamaño sale de su
// proporción, con el área de 832×480; con otro, se recorta al centro.
//
// Por defecto 832×480, 81 cuadros a 16 por segundo (5 s) y semilla 0. Tamaños múltiplos de 16; cuadros,
// 4n + 1. --quality es la del H.264 (0-51, menos es mejor; 19).
#include "engine.hpp"
#include "kernels.hpp"
#include "wan22_pipeline.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file, int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

using namespace helios;

namespace {

// Lo transparente, sobre blanco.
Wan22Photo read_photo(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = bytes.empty() || bytes.size() > size_t(INT_MAX) ? nullptr
        : stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()), &width, &height, &channels, 4);
    if (!pixels) throw std::runtime_error("no puedo leer " + path + " (PNG o JPEG)");
    Wan22Photo photo;
    photo.width = uint32_t(width);
    photo.height = uint32_t(height);
    photo.rgb.resize(size_t(width) * height * 3);
    for (size_t i = 0; i < photo.rgb.size(); ++i) {
        const uint32_t a = pixels[i / 3 * 4 + 3];
        photo.rgb[i] = uint8_t((pixels[i / 3 * 4 + i % 3] * a + 255 * (255 - a) + 127) / 255);
    }
    stbi_image_free(pixels);
    return photo;
}

Wan22LoraSpec parse_lora(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream in(text);
    for (std::string part; std::getline(in, part, ',');) parts.push_back(part);
    Wan22LoraSpec out;
    if (parts.size() > 1) {   // ¿la última es la fuerza?
        char* end = nullptr;
        const float strength = std::strtof(parts.back().c_str(), &end);
        if (end != parts.back().c_str() && !*end) { out.strength = strength; parts.pop_back(); }
    }
    if (parts.empty() || parts.size() > 2) throw std::runtime_error("--lora <high>[,<low>][,<fuerza>]");
    out.high = parts[0];
    if (parts.size() == 2) out.low = parts[1];
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> \"<prompt>\" <salida.mp4> [--foto foto.png] [--width W --height H] [--frames N] [--seed N]"
                  << " [--quality N] [--repite N] [--lora <high>[,<low>][,<fuerza>]]..." << std::endl;
        return 1;
    }
    try {
        Wan22Request request;
        request.prompt = argv[2];
        const std::string out = argv[3];
        uint32_t repeat = 1;
        for (int i = 4; i < argc; i += 2) {
            const std::string key = argv[i];
            if (i + 1 >= argc) throw std::runtime_error("falta el valor de " + key);
            const unsigned long long value = std::strtoull(argv[i + 1], nullptr, 10);
            if (key == "--width") request.width = uint32_t(value);
            else if (key == "--height") request.height = uint32_t(value);
            else if (key == "--frames") request.frames = uint32_t(value);
            else if (key == "--seed") request.seed = value;
            else if (key == "--quality") request.quality = uint32_t(value);
            else if (key == "--foto") request.photo = read_photo(argv[i + 1]);
            else if (key == "--lora") request.loras.push_back(parse_lora(argv[i + 1]));
            else if (key == "--repite") repeat = uint32_t(value);
            else throw std::runtime_error("opción desconocida: " + key);
        }
        request.progress = [](const char* phase, uint32_t done, uint32_t total) {
            if (std::string(phase) == "denoise") std::fprintf(stderr, "paso %u de %u\n", done, total);
            return true;
        };
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        Wan22Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        for (uint32_t r = 0; r < repeat; ++r) {
            const Wan22Video video = pipeline.generate(engine, request);
            std::printf("%ux%u, %u cuadros a %u por segundo, %u pasos, %u tokens de prompt: foto %.1f s, codificador %.1f s, cargas del DiT %.1f s,"
                        " pasos %.1f s, VAE y H.264 %.1f s; %.1f MB\n",
                        video.width, video.height, video.frames, video.fps, video.steps, video.prompt_tokens, video.photo_ms / 1000, video.encode_ms / 1000,
                        video.load_ms / 1000, video.steps_ms / 1000, video.decode_ms / 1000, video.mp4.size() / 1e6);
            if (video.encoder_from_ram) std::printf("el codificador va por capas desde la RAM (no cabe en la VRAM)\n");
            if (!video.both_in_ram) std::printf("los dos modelos no caben a la vez en la RAM: se leen del disco en cada vídeo\n");
            if (video.spilled_bytes > (uint64_t(64) << 20))
                std::printf("AVISO: la tarjeta se quedó sin VRAM y Windows puso %llu MiB en la RAM del sistema; ha tardado mucho más de lo"
                            " normal. Cierra lo que esté usando la tarjeta.\n", (unsigned long long)(video.spilled_bytes >> 20));
            std::ofstream file(out, std::ios::binary);
            file.write(reinterpret_cast<const char*>(video.mp4.data()), std::streamsize(video.mp4.size()));
            if (!file) throw std::runtime_error("no escribo " + out);
        }
        std::printf("vídeo en %s\n", out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
