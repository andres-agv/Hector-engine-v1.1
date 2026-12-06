// Genera una imagen con FLUX.2 [klein] en el motor, de principio a fin.
//
//     flux2_generate <modelo.hnf> "<prompt>" <salida.png> [--size N | --width W --height H]
//                    [--steps N] [--seed N] [--ref foto.png|jpg]... [--repite N]
//
// Por defecto 1024×1024 (con --ref, el tamaño de la primera foto), los pasos del HNF (4 en el
// klein) y semilla 0. Con --ref se edita a partir de las fotos (PNG o JPEG): el prompt dice qué
// hacer con ellas. Con varias imágenes en la misma llamada (--repite N) se ve lo que cuesta cada
// una con el modelo ya cargado.
#include "engine.hpp"
#include "flux2_pipeline.hpp"
#include "kernels.hpp"
#include "png_write.hpp"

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

Flux2Picture read_picture(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    int width = 0, height = 0, channels = 0;
    unsigned char* pixels = bytes.empty() || bytes.size() > size_t(INT_MAX) ? nullptr
        : stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()), &width, &height, &channels, 3);
    if (!pixels) throw std::runtime_error("no puedo leer " + path + " (PNG o JPEG)");
    Flux2Picture picture;
    picture.width = uint32_t(width);
    picture.height = uint32_t(height);
    picture.rgb.assign(pixels, pixels + size_t(width) * height * 3);
    stbi_image_free(pixels);
    return picture;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> \"<prompt>\" <salida.png> [--size N | --width W --height H]"
                  << " [--steps N] [--seed N] [--ref foto]... [--repite N]" << std::endl;
        return 1;
    }
    try {
        Flux2Request request;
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
            else if (key == "--steps") request.steps = uint32_t(value);
            else if (key == "--seed") request.seed = value;
            else if (key == "--repite") repeat = uint32_t(value);
            else throw std::runtime_error("opción desconocida: " + key);
        }
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        Flux2Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        for (uint32_t r = 0; r < repeat; ++r) {
            const Flux2Image image = pipeline.generate(engine, request);
            std::printf("%ux%u, %u pasos, %u tokens de prompt, %u de referencia: codificador %.0f ms, referencias %.0f ms,"
                        " DiT %.0f ms (pasos %.0f), VAE %.0f ms; %u cargas\n", image.width, image.height, image.steps,
                        image.prompt_tokens, image.reference_tokens, image.encode_ms, image.reference_ms, image.denoise_ms,
                        image.steps_ms, image.decode_ms, image.loads);
            if (image.spilled_bytes > (uint64_t(64) << 20))
                std::printf("AVISO: la tarjeta se quedó sin VRAM y Windows puso %llu MiB en la RAM del sistema: va mucho más lento\n",
                            (unsigned long long)(image.spilled_bytes >> 20));
            if (r + 1 == repeat && !write_png_rgb(out, image.rgb, image.width, image.height)) throw std::runtime_error("no escribo " + out);
        }
        std::printf("imagen en %s\n", out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
