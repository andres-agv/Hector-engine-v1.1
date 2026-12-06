// FLUX.2 [klein] de principio a fin con un HNF real (Flux2PipelineTest):
//
//   1. la preparación de las fotos de referencia: recorte al centro a múltiplos de 16 sin
//      redimensionar, y reducción a 1024² de área cuando pasa;
//   2. el VAE solo: una imagen sintética pasa por el codificador y el decodificador y vuelve casi
//      igual;
//   3. texto a imagen a 512²: la imagen tiene contenido, la misma semilla da los mismos bytes y
//      otra semilla da otra imagen;
//   4. edición: con la imagen anterior como referencia y «pásala a blanco y negro», la salida
//      conserva su estructura (correlación de la luminancia) y pierde el color.
//
//     test_flux2_pipeline <flux2.hnf>
#include "engine.hpp"
#include "flux2_pipeline.hpp"
#include "flux2_vae.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

Flux2Picture synthetic(uint32_t width, uint32_t height) {
    Flux2Picture p;
    p.width = width;
    p.height = height;
    p.rgb.resize(size_t(width) * height * 3);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* px = &p.rgb[(size_t(y) * width + x) * 3];
            const double cx = x - width * 0.6, cy = y - height * 0.4;
            const bool disc = cx * cx + cy * cy < double(width) * height * 0.04;
            px[0] = uint8_t(disc ? 220 : 40 + 150.0 * x / width);
            px[1] = uint8_t(disc ? 60 : 30 + 180.0 * y / height);
            px[2] = uint8_t(disc ? 40 : 120 + 100.0 * std::sin(x * 0.02));
        }
    }
    return p;
}

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0;
    for (size_t i = 0; i < a.size(); ++i) mse += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    mse /= double(a.size());
    return 10.0 * std::log10(255.0 * 255.0 / std::max(mse, 1e-12));
}

std::vector<double> luma(const std::vector<uint8_t>& rgb) {
    std::vector<double> y(rgb.size() / 3);
    for (size_t i = 0; i < y.size(); ++i) y[i] = 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
    return y;
}

double correlation(const std::vector<double>& a, const std::vector<double>& b) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ma += a[i]; mb += b[i]; }
    ma /= double(a.size());
    mb /= double(b.size());
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); }
    return ab / std::sqrt(std::max(aa * bb, 1e-30));
}

// Color medio: |R − G| + |G − B| por píxel.
double colorfulness(const std::vector<uint8_t>& rgb) {
    double sum = 0;
    for (size_t i = 0; i + 2 < rgb.size(); i += 3) sum += std::abs(int(rgb[i]) - rgb[i + 1]) + std::abs(int(rgb[i + 1]) - rgb[i + 2]);
    return sum / double(rgb.size() / 3);
}

double stddev(const std::vector<double>& v) {
    double m = 0, s = 0;
    for (double x : v) m += x;
    m /= double(v.size());
    for (double x : v) s += (x - m) * (x - m);
    return std::sqrt(s / double(v.size()));
}

void preparation() {
    // Cabe en 1024²: recorte al centro, los mismos píxeles.
    const Flux2Picture small = synthetic(530, 500);
    const Flux2Picture a = Flux2Pipeline::prepare_reference(small);
    require(a.width == 528 && a.height == 496, "recorte a múltiplos de 16");
    for (uint32_t y = 0; y < a.height; ++y)
        for (uint32_t x = 0; x < a.width * 3; ++x)
            require(a.rgb[size_t(y) * a.width * 3 + x] == small.rgb[(size_t(y + 2) * small.width + 1) * 3 + x], "recorte al centro");
    // Pasa de 1024²: se reduce a esa área (truncando) y luego se recorta.
    const Flux2Picture b = Flux2Pipeline::prepare_reference(synthetic(1500, 1000));
    const double scale = std::sqrt(1024.0 * 1024.0 / (1500.0 * 1000.0));
    require(b.width == uint32_t(1500 * scale) / 16 * 16 && b.height == uint32_t(1000 * scale) / 16 * 16, "reducción a 1024² de área");
    std::printf("PASS preparación de referencias: 530x500 → %ux%u, 1500x1000 → %ux%u\n", a.width, a.height, b.width, b.height);
}

void vae_round_trip(Engine& engine, const std::string& path) {
    HnfLoader loader;
    require(loader.open(path), "no abro el HNF: " + loader.last_error());
    require(loader.load_block(BLOCK_AUTOENCODER, engine), "no cargo el VAE: " + loader.last_error());
    Flux2Vae vae;
    vae.prepare(engine, loader.config());
    const Flux2Picture image = synthetic(512, 384);
    const std::vector<float> packed = vae.encode(engine, Flux2Vae::from_rgb8(image.rgb, image.height, image.width), image.height, image.width);
    require(packed.size() == size_t(384 / 16) * (512 / 16) * 128, "latentes empaquetados de otro tamaño");
    const std::vector<uint8_t> back =
        Flux2Vae::to_rgb8(vae.decode(engine, vae.unpack(packed, image.height, image.width), image.height, image.width), image.height,
                          image.width);
    vae.release_work(engine);
    require(loader.unload_block(BLOCK_AUTOENCODER, engine), "no libero el VAE");
    const double db = psnr(back, image.rgb);
    require(db > 30.0, "el VAE no devuelve la imagen: " + std::to_string(db) + " dB");
    std::printf("PASS VAE ida y vuelta: %.1f dB\n", db);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "uso: %s <flux2.hnf>\n", argv[0]);
        return 2;
    }
    try {
        preparation();
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        vae_round_trip(engine, argv[1]);

        Flux2Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        Flux2Request request;
        request.prompt = "A red fox sitting in a snowy forest at sunrise, photograph";
        request.width = request.height = 512;
        request.seed = 1;
        const Flux2Image first = pipeline.generate(engine, request);
        require(first.width == 512 && first.height == 512 && first.rgb.size() == 512u * 512u * 3, "imagen de otro tamaño");
        require(first.prompt_tokens > 10 && first.steps == 4 && first.reference_tokens == 0, "estadísticas de la imagen");
        const double spread = stddev(luma(first.rgb));
        require(spread > 20.0, "la imagen no tiene contenido (desviación " + std::to_string(spread) + ")");
        const Flux2Image again = pipeline.generate(engine, request);
        require(again.rgb == first.rgb, "la misma semilla no da los mismos bytes");
        require(again.loads == 0 || again.loads < first.loads, "la segunda imagen recarga lo mismo que la primera");
        request.seed = 2;
        const Flux2Image other = pipeline.generate(engine, request);
        const double seeds = psnr(other.rgb, first.rgb);
        require(seeds < 20.0, "otra semilla da casi la misma imagen: " + std::to_string(seeds) + " dB");
        std::printf("PASS texto a imagen 512²: desviación %.1f, misma semilla idéntica (%u cargas la segunda vez), otra semilla a %.1f dB"
                    " (pasos %.0f ms)\n", spread, again.loads, seeds, again.steps_ms);

        Flux2Request edit;
        edit.prompt = "Make this photo black and white";
        edit.seed = 1;
        Flux2Picture reference;
        reference.width = first.width;
        reference.height = first.height;
        reference.rgb = first.rgb;
        edit.references.push_back(reference);
        const Flux2Image gray = pipeline.generate(engine, edit);
        require(gray.width == 512 && gray.height == 512, "la edición no toma el tamaño de la referencia");
        require(gray.reference_tokens == 32 * 32, "tokens de referencia");
        const double corr = correlation(luma(gray.rgb), luma(first.rgb));
        const double before = colorfulness(first.rgb), after = colorfulness(gray.rgb);
        require(corr > 0.6, "la edición no conserva la foto: correlación " + std::to_string(corr));
        require(after < 0.3 * before, "la edición no quita el color: " + std::to_string(after) + " de " + std::to_string(before));
        std::printf("PASS edición: correlación de luminancia %.2f, color %.1f → %.1f\n", corr, before, after);

        bool refused = false;
        try {
            Flux2Request odd = request;
            odd.width = 500;
            pipeline.generate(engine, odd);
        } catch (const std::exception&) {
            refused = true;
        }
        require(refused, "un ancho que no es múltiplo de 16 no se rechaza");
        std::printf("PASS: FLUX.2 de principio a fin\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
