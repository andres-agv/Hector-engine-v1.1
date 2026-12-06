// Qwen-Image-2.1 (hex-image) de principio a fin con un HNF real (QImage21PipelineTest): texto a
// imagen a 512², con contenido y opaca; la misma semilla da los mismos bytes y otra semilla, otra imagen;
// editar esa imagen («pásala a blanco y negro») conserva su estructura y le quita el color; un
// tamaño por debajo de 32 se rechaza.
//
//     test_qimage21_pipeline <hex-image.hnf>
#include "engine.hpp"
#include "kernels.hpp"
#include "qimage21_pipeline.hpp"

#include <algorithm>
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

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double mse = 0;
    for (size_t i = 0; i < a.size(); ++i) mse += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
    return 10.0 * std::log10(255.0 * 255.0 / std::max(mse / double(a.size()), 1e-12));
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

double colorfulness(const std::vector<uint8_t>& rgb) {
    double sum = 0;
    for (size_t i = 0; i + 2 < rgb.size(); i += 3) sum += std::abs(int(rgb[i]) - rgb[i + 1]) + std::abs(int(rgb[i + 1]) - rgb[i + 2]);
    return sum / double(rgb.size() / 3);
}

double luma_stddev(const std::vector<uint8_t>& rgb) {
    const size_t n = rgb.size() / 3;
    double mean = 0, var = 0;
    for (size_t i = 0; i < n; ++i) mean += 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
    mean /= double(n);
    for (size_t i = 0; i < n; ++i) {
        const double y = 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
        var += (y - mean) * (y - mean);
    }
    return std::sqrt(var / double(n));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "uso: %s <hex-image.hnf>\n", argv[0]);
        return 2;
    }
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        QImage21Pipeline pipeline;
        pipeline.open(engine, argv[1]);
        QImage21Request request;
        request.prompt = "A red fox sitting in a snowy forest at sunrise, photograph";
        request.width = request.height = 512;
        request.seed = 1;
        const QImage21Image first = pipeline.generate(engine, request);
        require(first.width == 512 && first.height == 512 && first.rgb.size() == 512u * 512u * 3, "imagen de otro tamaño");
        require(first.prompt_tokens > 5 && first.steps == 8, "estadísticas de la imagen");
        require(first.alpha.size() == 512u * 512u && !first.transparent, "una foto opaca no sale transparente");
        const double spread = luma_stddev(first.rgb);
        require(spread > 20.0, "la imagen no tiene contenido (desviación " + std::to_string(spread) + ")");
        const QImage21Image again = pipeline.generate(engine, request);
        require(again.rgb == first.rgb, "la misma semilla no da los mismos bytes");
        request.seed = 2;
        const QImage21Image other = pipeline.generate(engine, request);
        const double seeds = psnr(other.rgb, first.rgb);
        require(seeds < 20.0, "otra semilla da casi la misma imagen: " + std::to_string(seeds) + " dB");
        std::printf("PASS texto a imagen 512²: desviación %.1f, misma semilla idéntica, otra semilla a %.1f dB (pasos %.0f ms)\n", spread,
                    seeds, again.steps_ms);
        // Editar: la primera imagen como referencia. El pipeline la lleva a 1024² de área y la salida
        // toma ese tamaño (con otro distinto, el modelo recompone la escena); se reduce 2×2 para
        // compararla con la de 512².
        QImage21Request edit;
        edit.prompt = "Make this photo black and white";
        edit.seed = 1;
        QImage21Picture reference;
        reference.width = first.width;
        reference.height = first.height;
        reference.rgb = first.rgb;
        edit.references.push_back(reference);
        const QImage21Image gray = pipeline.generate(engine, edit);
        require(gray.width == 1024 && gray.height == 1024 && gray.reference_tokens == 64 * 64, "la edición no toma el tamaño de la referencia");
        std::vector<uint8_t> small(first.rgb.size());
        for (uint32_t y = 0; y < 512; ++y)
            for (uint32_t x = 0; x < 512; ++x)
                for (int c = 0; c < 3; ++c) {
                    int sum = 0;
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx) sum += gray.rgb[((size_t(2 * y + dy) * 1024) + 2 * x + dx) * 3 + c];
                    small[(size_t(y) * 512 + x) * 3 + c] = uint8_t((sum + 2) / 4);
                }
        const double corr = correlation(luma(small), luma(first.rgb));
        const double before = colorfulness(first.rgb), after = colorfulness(small);
        require(corr > 0.6, "la edición no conserva la foto: correlación " + std::to_string(corr));
        require(after < 0.3 * before, "la edición no quita el color: " + std::to_string(after) + " de " + std::to_string(before));
        std::printf("PASS edición: %u latentes de referencia, correlación de luminancia %.2f, color %.1f → %.1f\n", gray.reference_tokens,
                    corr, before, after);
        bool refused = false;
        try {
            request.width = 16;
            pipeline.generate(engine, request);
        } catch (const std::exception&) {
            refused = true;
        }
        require(refused, "un ancho por debajo de 32 no se rechaza");
        std::printf("PASS: Qwen-Image-2.1 de principio a fin\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
