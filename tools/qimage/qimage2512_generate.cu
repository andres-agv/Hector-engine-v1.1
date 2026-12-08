// Genera una imagen con Qwen-Image-2512 Lightning en el motor, de principio a fin.
//
//     qimage2512_generate <modelo.hnf> "<prompt>" <salida.png> [--size N | --width W --height H] [--seed N] [--repite N]
//
// Por defecto 1024×1024 (múltiplos de 16), los 8 pasos del HNF y semilla 0. Con --repite N se ve
// lo que cuesta cada imagen con lo que ya esté cargado.
#include "engine.hpp"
#include "kernels.hpp"
#include "png_write.hpp"
#include "qimage2512_pipeline.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace helios;

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> \"<prompt>\" <salida.png> [--size N | --width W --height H] [--seed N]"
                  << " [--repite N]" << std::endl;
        return 1;
    }
    try {
        QImage21Request request;
        request.prompt = argv[2];
        const std::string out = argv[3];
        uint32_t repeat = 1;
        for (int i = 4; i + 1 < argc; i += 2) {
            const std::string key = argv[i];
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
        QImage2512Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        for (uint32_t r = 0; r < repeat; ++r) {
            const QImage21Image image = pipeline.generate(engine, request);
            std::printf("%ux%u, %u pasos, %u puestos de prompt: codificador %.0f ms, DiT %.0f ms (pasos %.0f), VAE %.0f ms; %u cargas\n",
                        image.width, image.height, image.steps, image.prompt_tokens, image.encode_ms, image.denoise_ms, image.steps_ms,
                        image.decode_ms, image.loads);
            if (image.encoder_from_ram) std::printf("el codificador va por capas desde la RAM (no cabe junto al DiT)\n");
            if (image.vae_tile) std::printf("el VAE va por trozos de %u px (entero no cabe)\n", image.vae_tile);
            if (image.dit_from_ram) std::printf("el DiT va por bloques desde la RAM (no cabe junto al VAE)\n");
            if (image.spilled_bytes > (uint64_t(64) << 20))
                std::printf("AVISO: la tarjeta se quedó sin VRAM y Windows puso %llu MiB en la RAM del sistema; la imagen ha tardado"
                            " mucho más de lo normal. Cierra lo que esté usando la tarjeta.\n",
                            (unsigned long long)(image.spilled_bytes >> 20));
            if (r + 1 == repeat && !write_png(out, image.rgb, image.width, image.height, 3)) throw std::runtime_error("no escribo " + out);
        }
        std::printf("imagen en %s\n", out.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
