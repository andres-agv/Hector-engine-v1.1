// Genera una imagen con Qwen-Image-2.1 (hex-image) en el motor, de principio a fin.
//
//     qimage21_generate <modelo.hnf> "<prompt>" <salida.png> [--size N | --width W --height H] [--seed N]
//                       [--ref foto.png|jpg]... [--repite N]
//
// Por defecto 1024×1024 (múltiplos de 32), los pasos del HNF (8 en el Turbo) y semilla 0. Con
// --ref se edita a partir de las fotos (PNG o JPEG; el tamaño por defecto es el de la última con
// 1024² de área; un PNG con transparencia la conserva). Si la imagen sale con transparencia (se
// pide en el prompt: «transparent background»), el PNG va en RGBA. Con --repite N se ve lo que
// cuesta cada imagen con lo que ya esté cargado.
#include "engine.hpp"
#include "kernels.hpp"
#include "png_write.hpp"
#include "qimage21_pipeline.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file,
                                     int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

using namespace helios;

namespace {

QImage21Picture read_picture(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = bytes.empty() || bytes.size() > size_t(INT_MAX) ? nullptr
        : stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()), &width, &height, &channels, 4);
    if (!pixels) throw std::runtime_error("no puedo leer " + path + " (PNG o JPEG)");
    QImage21Picture picture;
    picture.width = uint32_t(width);
    picture.height = uint32_t(height);
    const size_t n = size_t(width) * height;
    picture.rgb.resize(n * 3);
    picture.alpha.resize(n);
    for (size_t p = 0; p < n; ++p) {
        for (int c = 0; c < 3; ++c) picture.rgb[3 * p + c] = pixels[4 * p + c];
        picture.alpha[p] = pixels[4 * p + 3];
    }
    stbi_image_free(pixels);
    if (std::all_of(picture.alpha.begin(), picture.alpha.end(), [](uint8_t a) { return a == 255; })) picture.alpha.clear();
    return picture;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> \"<prompt>\" <salida.png> [--size N | --width W --height H] [--seed N]"
                  << " [--ref foto]... [--repite N]" << std::endl;
        return 1;
    }
    try {
        QImage21Request request;
        request.prompt = argv[2];
        const std::string out = argv[3];
        uint32_t repeat = 1;
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string key = argv[i];
            if (key == "--ref") { request.references.push_back(read_picture(argv[i + 1])); continue; }
            const unsigned long value = std::strtoul(argv[i + 1], nullptr, 10);
            if (key == "--size") request.width = request.height = uint32_t(value);
            else if (key == "--width") request.width = uint32_t(value);
            else if (key == "--height") request.height = uint32_t(value);
            else if (key == "--seed") request.seed = value;
            else if (key == "--repite") repeat = uint32_t(value);
            else throw std::runtime_error("opción desconocida: " + key);
        }
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        QImage21Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        for (uint32_t r = 0; r < repeat; ++r) {
            const QImage21Image image = pipeline.generate(engine, request);
            std::printf("%ux%u, %u pasos, %u puestos de prompt, %u latentes de referencia: referencias %.0f ms, codificador %.0f ms,"
                        " DiT %.0f ms (pasos %.0f), VAE %.0f ms; %u cargas\n", image.width, image.height, image.steps, image.prompt_tokens,
                        image.reference_tokens, image.reference_ms, image.encode_ms, image.denoise_ms, image.steps_ms, image.decode_ms,
                        image.loads);
            if (image.encoder_from_ram) std::printf("el codificador va por capas desde la RAM (no cabe junto al DiT)\n");
            if (image.vae_tile) std::printf("el VAE va por trozos de %u px (entero no cabe)\n", image.vae_tile);
            if (image.dit_from_ram) std::printf("el DiT va por bloques desde la RAM (no cabe junto al VAE)\n");
            if (image.spilled_bytes > (uint64_t(64) << 20))
                std::printf("AVISO: la tarjeta se quedó sin VRAM y Windows puso %llu MiB en la RAM del sistema; la imagen ha tardado"
                            " mucho más de lo normal. Cierra lo que esté usando la tarjeta.\n",
                            (unsigned long long)(image.spilled_bytes >> 20));
            if (r + 1 == repeat) {
                // Con transparencia, RGBA; si no, el alfa es ruido (252-255) y se guarda RGB.
                std::vector<uint8_t> pixels = image.rgb;
                if (image.transparent) {
                    pixels.resize(image.alpha.size() * 4);
                    for (size_t p = 0; p < image.alpha.size(); ++p) {
                        for (int c = 0; c < 3; ++c) pixels[4 * p + c] = image.rgb[3 * p + c];
                        pixels[4 * p + 3] = image.alpha[p];
                    }
                    std::printf("con transparencia: se guarda RGBA\n");
                }
                if (!write_png(out, pixels, image.width, image.height, image.transparent ? 4 : 3)) throw std::runtime_error("no escribo " + out);
            }
        }
        std::printf("imagen en %s\n", out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
