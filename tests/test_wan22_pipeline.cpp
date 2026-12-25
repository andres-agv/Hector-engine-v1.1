// Wan 2.2 A14B de principio a fin con un HNF real (Wan22PipelineTest), en pequeño (320×192, 17 cuadros):
// el vídeo tiene contenido y se mueve sin saltos; la misma semilla da los mismos bytes, también leyendo
// los modelos del disco de uno en uno y el codificador por capas; otra semilla da otro vídeo; y tras
// cancelar a medias se puede seguir.
//
//     test_wan22_pipeline <wan2.2.hnf>
#include "engine.hpp"
#include "kernels.hpp"
#include "wan22_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0;
    for (size_t i = 0; i < a.size(); ++i) mse += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    return 10.0 * std::log10(255.0 * 255.0 / std::max(mse / double(a.size()), 1e-12));
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "uso: %s <wan2.2.hnf>\n", argv[0]);
        return 2;
    }
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);

        std::vector<std::vector<uint8_t>> frames;
        Wan22Request request;
        request.prompt = "A red fox walks through a snowy forest at sunrise, photograph";
        request.width = 330;    // baja a 320
        request.height = 192;
        request.frames = 19;    // baja a 17
        request.seed = 1;
        request.on_frame = [&](uint32_t f, const std::vector<uint8_t>& rgb) {
            require(f == frames.size(), "los cuadros no salen en orden");
            frames.push_back(rgb);
        };
        std::vector<uint8_t> first_file;
        std::vector<std::vector<uint8_t>> first;
        {
            Wan22Pipeline pipeline;
            pipeline.open(engine, argv[1]);
            const Wan22Video video = pipeline.generate(engine, request);
            require(video.width == 320 && video.height == 192 && video.frames == 17 && frames.size() == 17 && video.steps == 4, "tamaño del vídeo");
            for (size_t f = 0; f < frames.size(); ++f) {
                double mean = 0, var = 0;
                for (uint8_t v : frames[f]) mean += v;
                mean /= double(frames[f].size());
                for (uint8_t v : frames[f]) var += (v - mean) * (v - mean);
                const double spread = std::sqrt(var / double(frames[f].size()));
                require(mean > 15 && mean < 240 && spread > 20, "el cuadro " + std::to_string(f) + " no tiene contenido");
                if (!f) continue;
                const double step = psnr(frames[f], frames[f - 1]);
                require(step > 14 && step < 60, "del cuadro " + std::to_string(f - 1) + " al siguiente hay " + std::to_string(step) + " dB: salta o no se mueve");
            }
            first = frames;
            first_file = video.mp4;

            request.progress = [](const char* phase, uint32_t done, uint32_t) { return !(std::string(phase) == "denoise" && done == 1); };
            bool cancelled = false;
            try { pipeline.generate(engine, request); } catch (const std::exception&) { cancelled = true; }
            require(cancelled, "no se canceló en el paso 1");
            request.progress = {};

            frames.clear();
            request.seed = 2;
            pipeline.generate(engine, request);
            const double seeds = psnr(frames[8], first[8]);
            std::printf("otra semilla: %.1f dB con la primera\n", seeds);
            require(seeds < 25, "otra semilla da casi el mismo vídeo");
        }
        // Como en un equipo con poca RAM: un modelo cada vez.
        for (const std::string& name : engine.tensors().names()) engine.tensors().remove(name);
        set_env("HELIOS_RAM_DISPONIBLE_MB", "13000");
        frames.clear();
        request.seed = 1;
        Wan22Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        const Wan22Video again = pipeline.generate(engine, request);
        set_env("HELIOS_RAM_DISPONIBLE_MB", "");
        require(!again.both_in_ram, "tenía que cargar los modelos de uno en uno");
        require(frames == first, "la misma semilla no da los mismos cuadros");
        require(again.mp4 == first_file, "los mismos cuadros no dan el mismo MP4");
        std::printf("PASS: Wan 2.2 de principio a fin\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
