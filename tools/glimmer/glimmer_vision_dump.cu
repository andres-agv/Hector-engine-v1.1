// Compara la torre de visión de Muse Glimmer 1.5 del motor con los volcados de tools/glimmer/glimmer_vision_ref.py.
//
//     glimmer_vision_dump <modelo.hnf> <carpeta de volcados> <foto>
//
// La preparación de la foto (la rejilla y los parches), el error relativo tras cada capa y el de los vectores que van al
// texto. GLIM_GPU elige la tarjeta; GLIM_PARCHES=1 da a la torre los parches de la referencia en vez de los propios.
#include "glimmer_vision.hpp"
#include "npy.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace helios;

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file, int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "uso: %s <modelo.hnf> <carpeta de volcados> <foto>\n", argv[0]);
        return 2;
    }
    try {
        const std::string ref = std::string(argv[2]) + "/";
        cudaSetDevice(std::getenv("GLIM_GPU") ? std::atoi(std::getenv("GLIM_GPU")) : 0);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no pude abrir el HNF");
        GlimmerVisionConfig config;
        if (!config.read(loader.config())) throw std::runtime_error("el HNF no trae visión");
        int width = 0, height = 0, channels = 0;
        std::ifstream file(argv[3], std::ios::binary);
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
        unsigned char* rgb = stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()), &width, &height, &channels, 3);
        if (!rgb) throw std::runtime_error("no pude leer la foto");
        GlimmerVisionInput input = glimmer_vision_prepare({rgb, uint32_t(width), uint32_t(height), 0}, config);
        stbi_image_free(rgb);
        const std::vector<int32_t> grid = Npy(ref + "vision_rejilla.npy").ids();
        std::printf("foto de %dx%d: %ux%u parches (referencia, %dx%d)\n", width, height, input.rows, input.columns, grid[0], grid[1]);
        if (grid[0] != int32_t(input.rows) || grid[1] != int32_t(input.columns)) throw std::runtime_error("la rejilla no es la misma");
        const size_t n = size_t(input.rows) * input.columns;
        const std::vector<float> patches = Npy(ref + "vision_parches.npy").floats(0, input.values.size());
        float worst = 0;
        for (size_t i = 0; i < patches.size(); ++i) worst = std::max(worst, std::fabs(patches[i] - __half2float(input.values[i])));
        std::printf("parches: el que más se aparta, %.4f (un nivel de color es 0,0078)\n", worst);
        if (std::getenv("GLIM_PARCHES")) for (size_t i = 0; i < patches.size(); ++i) input.values[i] = __float2half(patches[i]);

        GlimmerVisionRunner runner(loader, config);
        runner.on_layer = [&](int layer, const std::vector<float>& got) {
            Error error;
            error.add(got, Npy(ref + (layer < 0 ? "vision_entrada" : "vision_capa" + std::to_string(layer)) + ".npy").floats(0, n * config.hidden));
            std::printf("%s%.4f%s", layer < 0 ? "entrada " : ("capa " + std::to_string(layer) + " ").c_str(), error.value(), layer % 5 == 4 ? "\n" : "   ");
        };
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        std::vector<half> vectors = runner.run(input, stream);
        runner.on_layer = nullptr;
        for (int round = 0; round < 2; ++round) {
            const auto start = std::chrono::steady_clock::now();
            const std::vector<half> again = runner.run(input, stream);
            size_t same = 0;
            for (size_t i = 0; i < again.size(); ++i) same += __half_as_ushort(again[i]) == __half_as_ushort(vectors[i]);
            std::printf("otra vez: %.2f s, %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
                        same == again.size() ? "igual bit a bit" : "distinta");
        }

        const size_t W = config.out_hidden, tokens = vectors.size() / W;
        const std::vector<float> want = Npy(ref + "imagen_vectores.npy").floats(0, vectors.size());
        Error error;
        double worst_row = 0;
        for (size_t t = 0; t < tokens; ++t) {
            double sum = 0;
            std::vector<float> row(W);
            for (size_t i = 0; i < W; ++i) { row[i] = __half2float(vectors[t * W + i]); sum += double(row[i]) * row[i]; }
            for (float& v : row) v = float(v / std::sqrt(sum / double(W)));
            const std::vector<float> wanted(want.begin() + t * W, want.begin() + (t + 1) * W);
            Error one;
            one.add(row, wanted);
            error.add(row, wanted);
            worst_row = std::max(worst_row, one.value());
        }
        std::printf("%zu vectores: error %.4f, el peor %.4f; memoria de trabajo prevista para la imagen mayor, %.0f MiB\n", tokens, error.value(),
                    worst_row, double(config.working_bytes()) / (1 << 20));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
