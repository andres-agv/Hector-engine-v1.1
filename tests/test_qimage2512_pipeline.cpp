// Qwen-Image-2512 (Lightning, 8 pasos) de principio a fin con un HNF real (QImage2512PipelineTest):
// texto a imagen a 512², con contenido y sin quedarse en negro; la misma semilla da los mismos bytes y
// otra semilla, otra imagen. La indicación larga del retrato desbordaba FP16 en el paso 6 (la capa
// oculta de la MLP de la corriente de texto, bloque 33) y la imagen salía negra: queda como prueba.
//
//     test_qimage2512_pipeline <qwen-image-2512.hnf>
#include "engine.hpp"
#include "kernels.hpp"
#include "qimage2512_pipeline.hpp"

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

// Media y desviación de la luminancia.
std::pair<double, double> luma_stats(const std::vector<uint8_t>& rgb) {
    const size_t n = rgb.size() / 3;
    double mean = 0, var = 0;
    for (size_t i = 0; i < n; ++i) mean += 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
    mean /= double(n);
    for (size_t i = 0; i < n; ++i) {
        const double y = 0.299 * rgb[3 * i] + 0.587 * rgb[3 * i + 1] + 0.114 * rgb[3 * i + 2];
        var += (y - mean) * (y - mean);
    }
    return {mean, std::sqrt(var / double(n))};
}

void check_content(const QImage21Image& image, const char* what) {
    require(image.width == 512 && image.height == 512 && image.rgb.size() == 512u * 512u * 3, std::string(what) + ": imagen de otro tamaño");
    const auto [mean, spread] = luma_stats(image.rgb);
    std::printf("%s: luminancia media %.1f, desviación %.1f\n", what, mean, spread);
    require(mean > 20 && mean < 235, std::string(what) + ": la imagen es casi toda negra o blanca (¿NaN o infinitos en el DiT?)");
    require(spread > 20, std::string(what) + ": la imagen no tiene contenido");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "uso: %s <qwen-image-2512.hnf>\n", argv[0]);
        return 2;
    }
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        QImage2512Pipeline pipeline;
        pipeline.open(engine, argv[1]);

        QImage21Request request;
        request.prompt = "A red fox sitting in a snowy forest at sunrise, photograph";
        request.width = request.height = 512;
        request.seed = 1;
        const QImage21Image first = pipeline.generate(engine, request);
        require(first.steps == 8, "no son los 8 pasos de Lightning");
        check_content(first, "zorro");
        const QImage21Image again = pipeline.generate(engine, request);
        require(again.rgb == first.rgb, "la misma semilla no da los mismos bytes");
        request.seed = 2;
        const QImage21Image other = pipeline.generate(engine, request);
        const double seeds = psnr(other.rgb, first.rgb);
        std::printf("otra semilla: %.1f dB con la primera\n", seeds);
        require(seeds < 25, "otra semilla da casi la misma imagen");

        request.prompt = "Close-up portrait photo of an elderly fisherman with a weathered face and a grey beard, wearing a yellow "
                         "raincoat, standing in a harbor at dawn, soft natural light, shallow depth of field, 85mm lens, highly "
                         "detailed skin texture";
        request.seed = 42;
        check_content(pipeline.generate(engine, request), "retrato");
        std::printf("PASS: Qwen-Image-2512 de principio a fin\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
