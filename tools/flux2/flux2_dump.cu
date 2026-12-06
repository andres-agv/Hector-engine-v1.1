// FLUX.2 [klein] en el motor frente a la referencia de tools/flux2/flux2_ref.py.
//
//     flux2_dump <modelo.hnf> <carpeta de la referencia> [texto | dit | vae | ref]
//
// texto (por defecto): toma los ids del prompt de la referencia (input_ids.npy con
// attention_mask.npy), los pasa por el codificador del motor y compara cada capa que se concatena
// (text_layerK.npy) y el resultado (prompt_embeds.npy): error relativo ‖motor − ref‖ / ‖ref‖ en los
// tokens reales y en los de relleno por separado, y el máximo absoluto. Deja lo del motor en
// <carpeta>/motor/.
//
// dit: el DiT con los embeddings y el ruido de la referencia. Compara los sigmas, el residuo tras
// cada bloque del paso 0 (step0_double*_img/_txt, step0_single*, si la referencia se hizo con
// --bloques), la velocidad de cada paso (stepN_out) con su entrada (stepN_in) y los latentes finales.
// Si la referencia editaba (--imagen), sus latentes de referencia (ref_latents.npy) entran detrás
// de la imagen, como en el pipeline, y solo se comparan las filas de la imagen.
//
// vae: decodifica los latentes de la referencia (latents_vae.npy) y compara la imagen (image.npy):
// PSNR y máximo; deja motor/vae.png. Con motor/latents_final.npy (de `dit`), decodifica también
// esos latentes empaquetados y deja motor/imagen.png: la imagen entera del DiT y el VAE del motor.
//
// ref: el codificador del VAE con cada referencia tal como entró al de diffusers (ref_image{n}.npy)
// frente a sus latentes (ref_latents.npy), y la preparación de la foto del motor (Lanczos y recorte,
// Flux2Pipeline::prepare_reference) frente a ref_image{n}, leyendo la foto de ref.json.
#include "engine.hpp"
#include "flux2_dit.hpp"
#include "flux2_pipeline.hpp"
#include "flux2_text_encoder.hpp"
#include "flux2_vae.hpp"
#include "png_write.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

// third_party/stb_image.h, compilado en tools/stb_image_impl.cpp.
extern "C" {
unsigned char* stbi_load_from_memory(const unsigned char* buffer, int len, int* x, int* y, int* channels_in_file,
                                     int desired_channels);
void stbi_image_free(void* retval_from_stbi_load);
}

using namespace helios;
namespace fs = std::filesystem;

namespace {

// npy de numpy, little-endian, C-order: float32 o int64. rows es la primera dimensión y cols el
// producto de las demás.
struct Npy { std::vector<double> data; size_t rows = 0, cols = 1; std::vector<size_t> shape; };

Npy read_npy(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no abro " + path.string());
    char magic[8];
    in.read(magic, 8);
    uint16_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 2);
    std::string header(header_len, ' ');
    in.read(header.data(), header_len);
    const bool f4 = header.find("'<f4'") != std::string::npos, i8 = header.find("'<i8'") != std::string::npos;
    if (!f4 && !i8) throw std::runtime_error(path.string() + ": npy no admitido");
    // numpy guarda en orden de columnas lo que ya estaba traspuesto (los latentes empaquetados).
    const bool fortran = header.find("'fortran_order': True") != std::string::npos;
    const size_t open = header.find('(', header.find("shape")), close = header.find(')', open);
    std::vector<size_t> shape;
    std::string dims = header.substr(open + 1, close - open - 1);
    for (size_t at = 0; at < dims.size();) {
        const size_t comma = dims.find(',', at);
        const std::string item = dims.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (item.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoull(item));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    Npy out;
    out.shape = shape;
    out.rows = shape.empty() ? 1 : shape[0];
    for (size_t i = 1; i < shape.size(); ++i) out.cols *= shape[i];
    const size_t count = out.rows * out.cols;
    out.data.resize(count);
    if (f4) {
        std::vector<float> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 4);
        for (size_t i = 0; i < count; ++i) out.data[i] = raw[i];
    } else {
        std::vector<int64_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 8);
        for (size_t i = 0; i < count; ++i) out.data[i] = double(raw[i]);
    }
    if (!in) throw std::runtime_error(path.string() + ": corto");
    if (fortran && shape.size() == 2) {
        std::vector<double> c_order(count);
        for (size_t r = 0; r < out.rows; ++r)
            for (size_t c = 0; c < out.cols; ++c) c_order[r * out.cols + c] = out.data[c * out.rows + r];
        out.data.swap(c_order);
    } else if (fortran && shape.size() > 2) {
        throw std::runtime_error(path.string() + ": npy en orden de columnas de más de dos dimensiones");
    }
    return out;
}

void write_npy(const fs::path& path, const std::vector<float>& data, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t len = uint16_t(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * 4);
}

// Error relativo y máximo absoluto de las filas [from, to) de las columnas [c0, c0 + width).
void compare(const char* what, const std::vector<float>& mine, size_t mine_cols, size_t c0, const Npy& ref, size_t real) {
    for (int part = 0; part < 2; ++part) {
        const size_t from = part == 0 ? 0 : real, to = part == 0 ? real : ref.rows;
        if (from == to) continue;
        double diff = 0, norm = 0, worst = 0;
        for (size_t r = from; r < to; ++r) {
            for (size_t c = 0; c < ref.cols; ++c) {
                const double a = mine[r * mine_cols + c0 + c], b = ref.data[r * ref.cols + c];
                diff += (a - b) * (a - b);
                norm += b * b;
                worst = std::max(worst, std::fabs(a - b));
            }
        }
        std::printf("  %-16s %-8s %4zu filas: error relativo %.5f, máximo absoluto %.4g\n", what, part == 0 ? "reales" : "relleno",
                    to - from, std::sqrt(diff / std::max(norm, 1e-30)), worst);
    }
}

// Un número o una cadena de ref.json (sin un lector de JSON: el formato lo escribe flux2_ref.py).
std::string json_field(const fs::path& ref, const std::string& key) {
    std::ifstream json(ref / "ref.json");
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    const size_t at = text.find("\"" + key + "\": ");
    if (at == std::string::npos) return "";
    size_t from = at + key.size() + 4;
    if (text[from] == '"') return text.substr(from + 1, text.find('"', from + 1) - from - 1);
    if (text[from] == '[') {   // el primer elemento de una lista de cadenas
        from = text.find('"', from);
        return from == std::string::npos ? "" : text.substr(from + 1, text.find('"', from + 1) - from - 1);
    }
    return text.substr(from, text.find_first_of(",\n}", from) - from);
}

// Las rejillas (alto, ancho) de las referencias del volcado: ref_image{n}.npy es 3 × H × W.
std::vector<std::pair<uint32_t, uint32_t>> reference_grids(const fs::path& ref) {
    std::vector<std::pair<uint32_t, uint32_t>> grids;
    for (int n = 0; fs::exists(ref / ("ref_image" + std::to_string(n) + ".npy")); ++n) {
        const Npy image = read_npy(ref / ("ref_image" + std::to_string(n) + ".npy"));
        if (image.shape.size() != 3) throw std::runtime_error("ref_image con otra forma");
        grids.push_back({uint32_t(image.shape[1] / 16), uint32_t(image.shape[2] / 16)});
    }
    return grids;
}

}  // namespace

// Una tabla FP32 o FP16 de la GPU, a float.
std::vector<float> grab(Engine& engine, const std::string& name) {
    engine.sync();
    TensorInfo* t = engine.tensors().get(name);
    std::vector<float> out(t->numel());
    if (t->dtype == dtype::FP32()) {
        cudaMemcpy(out.data(), t->ptr, out.size() * 4, cudaMemcpyDeviceToHost);
    } else {
        std::vector<half> raw(out.size());
        cudaMemcpy(raw.data(), t->ptr, raw.size() * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < raw.size(); ++i) out[i] = __half2float(raw[i]);
    }
    return out;
}

double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < b.size(); ++i) { diff += (a[i] - b[i]) * (a[i] - b[i]); norm += b[i] * b[i]; }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

int run_dit(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_DIFFUSION, engine)) throw std::runtime_error("no cargo el DiT: " + loader.last_error());
    const ModelConfig config = loader.config();
    const Npy prompt = read_npy(ref / "prompt_embeds.npy"), noise = read_npy(ref / "noise.npy");
    const std::vector<std::pair<uint32_t, uint32_t>> refs = reference_grids(ref);
    uint32_t grid_h = 0, grid_w = 0;
    if (!json_field(ref, "width").empty()) {
        grid_w = uint32_t(std::stoul(json_field(ref, "width"))) / 16;
        grid_h = uint32_t(std::stoul(json_field(ref, "height"))) / 16;
    } else {
        grid_h = grid_w = uint32_t(std::lround(std::sqrt(double(noise.rows))));
    }
    const size_t image_rows = size_t(grid_h) * grid_w;
    // Con referencias, la entrada y la salida del DiT de la referencia llevan sus filas detrás.
    const auto image_part = [&](const std::vector<double>& all) {
        return std::vector<double>(all.begin(), all.begin() + std::min(all.size(), image_rows * noise.cols));
    };
    {
        std::vector<half> low(prompt.data.size());
        for (size_t i = 0; i < low.size(); ++i) low[i] = __float2half(float(prompt.data[i]));
        engine.tensors().allocate_and_register("_f2.prompt_embeds", {uint32_t(prompt.rows), uint32_t(prompt.cols)}, dtype::FP16());
        cudaMemcpy(engine.tensors().get("_f2.prompt_embeds")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice);
    }
    Flux2Dit dit;
    dit.prepare(engine, config, grid_h, grid_w, refs);
    dit.set_prompt(engine, "_f2.prompt_embeds");
    if (!refs.empty()) {
        const Npy latents = read_npy(ref / "ref_latents.npy");
        dit.set_references(engine, std::vector<float>(latents.data.begin(), latents.data.end()));
    }
    const Npy ref_sigmas = read_npy(ref / "sigmas.npy");
    const uint32_t steps = uint32_t(ref_sigmas.rows - 1);
    const std::vector<float> sigmas = Flux2Dit::sigmas(steps, dit.image_tokens());
    std::printf("DiT: %u tokens de texto, %u de imagen y %u de referencia, %u pasos. sigmas:", dit.text_tokens(), dit.image_tokens(),
                dit.reference_tokens(), steps);
    double worst = 0;
    for (uint32_t i = 0; i <= steps; ++i) { std::printf(" %.6f", sigmas[i]); worst = std::max(worst, std::fabs(sigmas[i] - ref_sigmas.data[i])); }
    std::printf(" (máxima diferencia con la referencia %.2g)\n", worst);

    std::vector<float> start(noise.data.begin(), noise.data.begin() + image_rows * noise.cols);
    dit.set_latents(engine, start);
    const size_t T = dit.text_tokens(), D = size_t(config.get<int64_t>("dit_heads", 0)) * config.get<int64_t>("dit_head_dim", 0);
    const uint32_t doubles = uint32_t(config.get<int64_t>("dit_double_layers", 0));
    const bool blocks = fs::exists(ref / "step0_double0_img.npy");   // la referencia se hizo con --bloques
    for (uint32_t i = 0; i < steps; ++i) {
        const std::vector<double> in = image_part(read_npy(ref / ("step" + std::to_string(i) + "_in.npy")).data);
        std::printf("paso %u (sigma %.4f): entrada %.5f", i, sigmas[i], rel(dit.latents(engine), in));
        std::vector<CommandBuffer> commands = dit.step(engine, sigmas[i]);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t b = 0; b < commands.size(); ++b) {
            engine.execute(commands[b]);
            if (i != 0 || b == 0 || b + 1 == commands.size() || !blocks) continue;
            const std::vector<float> h = grab(engine, "_dit.h");
            const uint32_t block = uint32_t(b - 1);
            if (block < doubles) {
                const std::string base = "step0_double" + std::to_string(block);
                const std::vector<float> txt(h.begin(), h.begin() + T * D), img(h.begin() + T * D, h.end());
                std::printf("%s  doble %2u: texto %.5f, imagen %.5f", block == 0 ? "\n" : "", block,
                            rel(txt, read_npy(ref / (base + "_txt.npy")).data), rel(img, read_npy(ref / (base + "_img.npy")).data));
                std::printf("\n");
            } else {
                std::printf("  simple %2u: %.5f\n", block - doubles,
                            rel(h, read_npy(ref / ("step0_single" + std::to_string(block - doubles) + ".npy")).data));
            }
        }
        engine.sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const std::vector<double> v = image_part(read_npy(ref / ("step" + std::to_string(i) + "_out.npy")).data);
        std::printf("%s velocidad %.5f", i == 0 ? "  →" : ",", rel(grab(engine, dit.velocity()), v));
        if (i > 0) std::printf(" (%.0f ms)", ms);   // el paso 0 sincroniza en cada bloque para volcar
        std::printf("\n");
        engine.execute(dit.euler(sigmas[i + 1] - sigmas[i]));
    }
    // Los latentes finales de la referencia: la entrada del último paso más su paso de Euler.
    const std::vector<double> last = image_part(read_npy(ref / ("step" + std::to_string(steps - 1) + "_in.npy")).data);
    const std::vector<double> last_v = image_part(read_npy(ref / ("step" + std::to_string(steps - 1) + "_out.npy")).data);
    std::vector<double> final(last.size());
    for (size_t i = 0; i < final.size(); ++i) final[i] = last[i] + (ref_sigmas.data[steps] - ref_sigmas.data[steps - 1]) * last_v[i];
    const std::vector<float> mine = dit.latents(engine);
    std::printf("latentes finales: %.5f\n", rel(mine, final));
    fs::create_directories(ref / "motor");
    write_npy(ref / "motor" / "latents_final.npy", mine, dit.image_tokens(), dit.in_channels());
    return 0;
}

// PSNR de dos imágenes [H, W, 3] en [0, 1] (la de referencia es H×W×3; la del motor, [3, H, W]).
void compare_image(const std::vector<float>& planar, const Npy& ref, size_t H, size_t W, const char* what) {
    double mse = 0, worst = 0;
    for (size_t p = 0; p < H * W; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double mine = std::clamp(planar[c * H * W + p] * 0.5 + 0.5, 0.0, 1.0);
            const double d = mine - ref.data[p * 3 + c];
            mse += d * d;
            worst = std::max(worst, std::fabs(d));
        }
    }
    mse /= double(H * W * 3);
    std::printf("%s: PSNR %.1f dB, máximo %.4f (en 0-1)\n", what, 10.0 * std::log10(1.0 / std::max(mse, 1e-20)), worst);
}

int run_vae(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    const ModelConfig config = loader.config();
    const Npy latents = read_npy(ref / "latents_vae.npy"), image = read_npy(ref / "image.npy");
    const size_t H = image.rows, W = image.cols / 3;
    Flux2Vae vae;
    vae.prepare(engine, config);
    std::printf("VAE: arena y espacio de trabajo %.0f MB para decodificar\n", vae.decode_bytes(uint32_t(H), uint32_t(W)) / 1048576.0);
    const std::vector<float> lat(latents.data.begin(), latents.data.end());
    std::vector<float> decoded;
    for (int i = 0; i < 2; ++i) {   // la segunda, ya con los pesos en FP32 y el arena reservado
        const auto t0 = std::chrono::steady_clock::now();
        decoded = vae.decode(engine, lat, uint32_t(H), uint32_t(W));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("VAE: %zux%zu en %.0f ms\n", W, H, ms);
    }
    compare_image(decoded, image, H, W, "latentes de la referencia");
    fs::create_directories(ref / "motor");
    write_png_rgb((ref / "motor" / "vae.png").string(), Flux2Vae::to_rgb8(decoded, uint32_t(H), uint32_t(W)), uint32_t(W), uint32_t(H));
    if (fs::exists(ref / "motor" / "latents_final.npy")) {
        const Npy packed = read_npy(ref / "motor" / "latents_final.npy");
        const std::vector<float> own = vae.decode(engine, vae.unpack(std::vector<float>(packed.data.begin(), packed.data.end()),
                                                                     uint32_t(H), uint32_t(W)), uint32_t(H), uint32_t(W));
        compare_image(own, image, H, W, "DiT y VAE del motor");
        write_png_rgb((ref / "motor" / "imagen.png").string(), Flux2Vae::to_rgb8(own, uint32_t(H), uint32_t(W)), uint32_t(W), uint32_t(H));
    }
    return 0;
}

int run_ref(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    const ModelConfig config = loader.config();
    Flux2Vae vae;
    vae.prepare(engine, config);
    const Npy latents = read_npy(ref / "ref_latents.npy");
    size_t row = 0;
    for (int n = 0; fs::exists(ref / ("ref_image" + std::to_string(n) + ".npy")); ++n) {
        const Npy image = read_npy(ref / ("ref_image" + std::to_string(n) + ".npy"));
        const uint32_t H = uint32_t(image.shape[1]), W = uint32_t(image.shape[2]);
        std::printf("referencia %d: %ux%u, %.0f MB para codificar\n", n, W, H, vae.encode_bytes(H, W) / 1048576.0);
        const std::vector<float> pixels(image.data.begin(), image.data.end());
        std::vector<float> mine;
        for (int i = 0; i < 2; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            mine = vae.encode(engine, pixels, H, W);
            std::printf("  codificada en %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const std::vector<double> want(latents.data.begin() + row * latents.cols, latents.data.begin() + (row + mine.size() / latents.cols) * latents.cols);
        std::printf("  latentes: error relativo %.5f\n", rel(mine, want));
        row += mine.size() / latents.cols;

        // La preparación de la foto: la del motor frente a la que entró al VAE de diffusers.
        const std::string path = n == 0 ? json_field(ref, "references") : "";
        if (!path.empty() && fs::exists(path)) {
            std::ifstream in(path, std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            int w = 0, h = 0, c = 0;
            unsigned char* rgb = stbi_load_from_memory(reinterpret_cast<const unsigned char*>(bytes.data()), int(bytes.size()), &w, &h, &c, 3);
            if (!rgb) throw std::runtime_error("no leo " + path);
            Flux2Picture picture;
            picture.width = uint32_t(w);
            picture.height = uint32_t(h);
            picture.rgb.assign(rgb, rgb + size_t(w) * h * 3);
            stbi_image_free(rgb);
            const Flux2Picture prepared = Flux2Pipeline::prepare_reference(picture);
            if (prepared.width != W || prepared.height != H) {
                std::printf("  foto preparada de otro tamaño: %ux%u\n", prepared.width, prepared.height);
                continue;
            }
            fs::create_directories(ref / "motor");
            write_png_rgb((ref / "motor" / "referencia.png").string(), prepared.rgb, W, H);
            const std::vector<float> planar = Flux2Vae::from_rgb8(prepared.rgb, H, W);
            double mse = 0, worst = 0;
            for (size_t i = 0; i < planar.size(); ++i) {
                const double d = (planar[i] - image.data[i]) * 0.5;   // en 0-1
                mse += d * d;
                worst = std::max(worst, std::fabs(d));
            }
            mse /= double(planar.size());
            std::printf("  foto preparada (%dx%d → %ux%u): PSNR %.1f dB, máximo %.4f\n", w, h, W, H,
                        10.0 * std::log10(1.0 / std::max(mse, 1e-20)), worst);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc == 4 ? argv[3] : "texto";
    if ((argc != 3 && argc != 4) || (mode != "texto" && mode != "dit" && mode != "vae" && mode != "ref")) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> <carpeta de flux2_ref.py> [texto | dit | vae | ref]" << std::endl;
        return 1;
    }
    try {
        const fs::path ref = argv[2];
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no abro el HNF: " + loader.last_error());
        if (mode == "dit") return run_dit(engine, loader, ref);
        if (mode == "vae") return run_vae(engine, loader, ref);
        if (mode == "ref") return run_ref(engine, loader, ref);
        if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error("no cargo el codificador: " + loader.last_error());
        const ModelConfig config = loader.config();

        const Npy ids_npy = read_npy(ref / "input_ids.npy"), mask = read_npy(ref / "attention_mask.npy");
        size_t real = 0;
        for (double m : mask.data) real += m != 0;
        std::vector<int32_t> ids;
        for (size_t i = 0; i < real; ++i) ids.push_back(int32_t(ids_npy.data[i]));

        // Los ids del motor (tokenizer del HNF y la plantilla de Flux2Pipeline) frente a los de la referencia.
        if (fs::exists(ref / "ref.json")) {
            std::ifstream json(ref / "ref.json");
            const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
            const size_t at = text.find("\"prompt\": \"");
            if (at != std::string::npos) {
                const size_t from = at + 11, to = text.find('"', from);
                Flux2Pipeline pipeline;
                pipeline.open(engine, argv[1]);
                const std::vector<int32_t> mine = loader.tokenizer()->encode(pipeline.templated(text.substr(from, to - from)));
                std::printf("ids del motor: %zu, %s a los de la referencia\n", mine.size(), mine == ids ? "iguales" : "DISTINTOS");
            }
        }
        Flux2TextEncoder encoder;
        encoder.prepare(engine, config);
        if (ids_npy.rows != encoder.tokens()) throw std::runtime_error("la referencia no tiene text_max_tokens tokens");
        const uint32_t used = encoder.encode(engine, config, ids);
        // El relleno de la referencia tiene que ser el mismo que pone el motor.
        for (size_t i = real; i < ids_npy.rows; ++i) {
            if (int64_t(ids_npy.data[i]) != config.get<int64_t>("text_pad_token_id", -1)) throw std::runtime_error("la referencia rellena con otro token");
        }

        const size_t rows = encoder.tokens(), cols = encoder.width(), hidden = cols / encoder.layers().size();
        std::vector<half> raw(rows * cols);
        cudaMemcpy(raw.data(), engine.tensors().get(encoder.output())->ptr, raw.size() * sizeof(half), cudaMemcpyDeviceToHost);
        std::vector<float> mine(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) mine[i] = __half2float(raw[i]);
        std::printf("codificador: %u tokens reales de %zu, capas", used, rows);
        for (uint32_t l : encoder.layers()) std::printf(" %u", l);
        std::printf("\n");
        for (size_t k = 0; k < encoder.layers().size(); ++k) {
            const std::string name = "text_layer" + std::to_string(encoder.layers()[k]);
            compare(name.c_str(), mine, cols, k * hidden, read_npy(ref / (name + ".npy")), used);
        }
        compare("prompt_embeds", mine, cols, 0, read_npy(ref / "prompt_embeds.npy"), used);
        fs::create_directories(ref / "motor");
        write_npy(ref / "motor" / "prompt_embeds.npy", mine, rows, cols);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
