// Wan 2.2 A14B de principio a fin con un HNF real (Wan22PipelineTest con el T2V, Wan22PhotoPipelineTest con el I2V), en pequeño (320×192, 17 cuadros):
// el vídeo tiene contenido y se mueve sin saltos; la misma semilla da los mismos bytes, también leyendo
// los modelos del disco de uno en uno y el codificador por capas; otra semilla da otro vídeo; y tras
// cancelar a medias se puede seguir. En I2V, además, el primer cuadro es la foto, sin foto se niega y otra da otro vídeo.
// Con una LoRA sintética sale otro vídeo, y al quitarla, el de antes.
//
//     test_wan22_pipeline <wan2.2.hnf>
#include "engine.hpp"
#include "kernels.hpp"
#include "safetensors_write.hpp"
#include "wan22_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace helios;

namespace {

void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0;
    for (size_t i = 0; i < a.size(); ++i) mse += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    return 10.0 * std::log10(255.0 * 255.0 / std::max(mse / double(a.size()), 1e-12));
}

// Un sol sobre un prado, con el sol en `sun` (de 0 a 1).
Wan22Photo fake_photo(double sun) {
    Wan22Photo photo;
    photo.width = 640;
    photo.height = 384;
    photo.rgb.resize(size_t(640) * 384 * 3);
    for (uint32_t y = 0; y < 384; ++y)
        for (uint32_t x = 0; x < 640; ++x) {
            uint8_t* p = photo.rgb.data() + (size_t(y) * 640 + x) * 3;
            const double dx = x - sun * 640, dy = double(y) - 100;
            if (dx * dx + dy * dy < 50 * 50) p[0] = 255, p[1] = 220, p[2] = 90;
            else if (y < 240) p[0] = uint8_t(60 + y / 3), p[1] = uint8_t(110 + y / 3), p[2] = 210;
            else p[0] = 50, p[1] = uint8_t(170 - (y - 240) / 2), p[2] = 40;
        }
    return photo;
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// Una LoRA de mentira para los dos modelos, en un fichero (diffusers), que toca una matriz de cada clase.
std::string fake_lora(const std::string& path) {
    std::vector<safetensors_test::T> tensors;
    for (const std::string model : {"transformer.", "transformer_2."})
        for (const uint32_t block : {3u, 21u})
            for (const auto& [name, in, out] : {std::tuple<const char*, uint32_t, uint32_t>{"attn1.to_v", 5120, 5120}, {"attn2.to_q", 5120, 5120}, {"ffn.net.2", 13824, 5120}}) {
                const std::string base = model + "blocks." + std::to_string(block) + "." + name;
                tensors.push_back(safetensors_test::tensor(base + ".lora_A.weight", "BF16", {4, in}, 0.02f));
                tensors.push_back(safetensors_test::tensor(base + ".lora_B.weight", "BF16", {out, 4}, 0.02f));
            }
    return safetensors_test::save(path, tensors);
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
        bool from_photo = false;
        std::vector<std::vector<uint8_t>> first, with_lora;
        const std::filesystem::path lora_file = std::filesystem::temp_directory_path() / "helios_wan22_lora_prueba.safetensors";
        const std::string lora = fake_lora(lora_file.string());
        {
            Wan22Pipeline pipeline;
            pipeline.open(engine, argv[1]);
            if ((from_photo = pipeline.from_photo())) {
                bool refused = false;
                try { pipeline.generate(engine, request); } catch (const std::exception&) { refused = true; }
                require(refused && frames.empty(), "sin foto no se negó");
                request.prompt = "The sun moves across the sky over a meadow, clouds drift by";
                request.photo = fake_photo(0.3);
            }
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
            if (from_photo) {
                const std::vector<float> want = wan22_fit_photo(request.photo, 320, 192);
                std::vector<uint8_t> shown(frames[0].size());
                for (size_t i = 0; i < shown.size(); ++i) shown[i] = uint8_t(std::lround((want[(i % 3) * 320 * 192 + i / 3] + 1) * 127.5f));
                const double same = psnr(frames[0], shown);
                std::printf("el primer cuadro, a %.1f dB de la foto\n", same);
                require(same > 22, "el primer cuadro no es la foto");
            }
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
            // Desde una foto, las semillas se parecen más: comparten la escena.
            require(seeds < (from_photo ? 40 : 25), "otra semilla da casi el mismo vídeo");
            if (from_photo) {
                frames.clear();
                request.photo = fake_photo(0.7);
                pipeline.generate(engine, request);
                require(psnr(frames[8], first[8]) < 25, "otra foto da casi el mismo vídeo");
                request.photo = fake_photo(0.3);
            }

            frames.clear();
            request.seed = 1;
            request.loras = {{lora, "", 1.0f}};
            const Wan22Video styled = pipeline.generate(engine, request);
            // La LoRA de mentira es pequeña y, desde una foto, hay cuadros que casi no cambian: el que más.
            double moved = psnr(frames[8], first[8]);
            if (from_photo) for (size_t f = 1; f < frames.size(); ++f) moved = std::min(moved, psnr(frames[f], first[f]));
            std::printf("con la LoRA: %.1f dB con el vídeo sin ella\n", moved);
            require(styled.both_in_ram == video.both_in_ram && moved < 40 && moved > 8, "la LoRA no cambia el vídeo, o lo rompe");
            with_lora = frames;
            frames.clear();
            request.loras[0].strength = 0.0f;
            pipeline.generate(engine, request);
            require(frames == first, "una LoRA con fuerza 0 cambia el vídeo");
            frames.clear();
            request.loras.clear();
            require(pipeline.generate(engine, request).mp4 == first_file, "al quitar la LoRA no vuelve el vídeo de antes");
        }
        // Como en un equipo con poca RAM: un modelo cada vez.
        for (const std::string& name : engine.tensors().names()) engine.tensors().remove(name);
        set_env("HELIOS_RAM_DISPONIBLE_MB", "13000");
        frames.clear();
        request.seed = 1;
        Wan22Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        const Wan22Video again = pipeline.generate(engine, request);
        require(frames == first, "la misma semilla no da los mismos cuadros");
        frames.clear();
        request.loras = {{lora, "", 1.0f}};
        require(!pipeline.generate(engine, request).both_in_ram && frames == with_lora, "la LoRA da otro vídeo cargando los modelos de uno en uno");
        std::filesystem::remove(lora_file);
        set_env("HELIOS_RAM_DISPONIBLE_MB", "");
        require(!again.both_in_ram, "tenía que cargar los modelos de uno en uno");
        require(again.mp4 == first_file, "los mismos cuadros no dan el mismo MP4");
        std::printf("PASS: Wan 2.2 de principio a fin\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
