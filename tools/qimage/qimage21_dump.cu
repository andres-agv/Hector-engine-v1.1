// Qwen-Image-2.1 (hex-image) en el motor frente a la referencia de tools/qimage/qimage21_ref.py.
//
//     qimage21_dump <modelo.hnf> <carpeta de la referencia> [texto | dit | vae | ref]
//
// texto (por defecto): tokeniza el prompt de ref.json con la plantilla del HNF y compara los ids
// con input_ids.npy; pasa los ids de la referencia por el codificador del motor y compara las
// capas volcadas (text_layerK.npy, si la referencia se hizo con --bloques) y prompt_embeds.npy:
// error relativo ‖motor − ref‖ / ‖ref‖ y máximo absoluto. Deja lo del motor en <carpeta>/motor/.
//
// dit: el DiT con los embeddings y el ruido de la referencia. Compara los sigmas, la imagen tras
// cada bloque en el paso 0 (step0_blockN, si la referencia se hizo con --bloques; son las últimas
// filas de la secuencia conjunta), la velocidad de cada paso (stepN_out) con su entrada (stepN_in)
// y los latentes finales; deja motor/latents_final.npy.
//
// vae: decodifica los latentes de la referencia (latents_vae.npy) y compara la salida RGBA
// (image_rgba.npy): PSNR de los cuatro canales en [0, 1]; deja motor/vae.png. Con
// motor/latents_final.npy (de `dit`), decodifica también esos y deja motor/imagen.png: la imagen
// entera del DiT y el VAE del motor, con su PSNR frente a la de la referencia.
//
// ref (referencias de edición): el codificador del VAE con cada referencia tal como entró al de
// diffusers (vae_input{n}.npy) frente a sus latentes (ref_latents.npy), y la torre de visión con
// la misma foto (sus tres primeros canales a 8 bits, que es lo que vio el procesador) frente a
// vision_embeds.npy y vision_deepstack{j}.npy.
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"
#include "qimage21_dit.hpp"
#include "qimage21_text_encoder.hpp"
#include "qimage21_vae.hpp"
#include "qwen35_vision.hpp"
#include "png_write.hpp"
#include "../npy.hpp"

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

using namespace helios;
namespace fs = std::filesystem;
using npy::Npy;
using npy::read_npy;

namespace {

// El prompt de ref.json (lo escribe qimage21_ref.py).
std::string json_prompt(const fs::path& ref) {
    std::ifstream json(ref / "ref.json");
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    const size_t at = text.find("\"prompt\": \"");
    if (at == std::string::npos) return "";
    return text.substr(at + 11, text.find('"', at + 11) - at - 11);
}

// La plantilla del HNF (de texto a imagen, o de edición con una foto) con el prompt en `{}`.
std::string templated(const ModelConfig& config, const std::string& prompt, bool edit) {
    std::string tpl = config.get<std::string>(edit ? "image_prompt_ti2i" : "image_prompt_t2i", "");
    const size_t at = tpl.find("{}");
    if (at == std::string::npos) throw std::runtime_error("el HNF no trae la plantilla del prompt");
    return tpl.replace(at, 2, prompt);
}

// La foto RGB8 que vio el procesador: los tres primeros canales de la entrada del VAE.
std::vector<uint8_t> reference_rgb(const Npy& image) {
    const size_t P = image.shape[1] * image.shape[2];
    std::vector<uint8_t> rgb(P * 3);
    for (size_t p = 0; p < P; ++p)
        for (int c = 0; c < 3; ++c) rgb[3 * p + c] = uint8_t(std::lround((image.data[c * P + p] + 1.0) * 127.5));
    return rgb;
}

void compare(const char* what, const std::vector<float>& mine, const std::vector<double>& ref) {
    double diff = 0, norm = 0, worst = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = mine[i] - ref[i];
        diff += d * d;
        norm += ref[i] * ref[i];
        worst = std::max(worst, std::fabs(d));
    }
    std::printf("  %-18s error relativo %.5f, máximo absoluto %.4g\n", what, std::sqrt(diff / std::max(norm, 1e-30)), worst);
}

int run_text(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    const ModelConfig config = loader.config();
    const Npy ids_npy = read_npy(ref / "input_ids.npy");
    std::vector<int32_t> ids(ids_npy.data.begin(), ids_npy.data.end());
    const HTFTokenizer* tokenizer = loader.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const uint32_t drop = uint32_t(tokenizer->encode(config.get<std::string>("image_prompt_system", "")).size());
    // Con foto: la torre sobre ella, y los <|image_pad|> repetidos tantas veces como vectores da.
    const bool edit = fs::exists(ref / "vae_input0.npy");
    std::vector<QImage21PromptImage> images;
    half* vision = nullptr;
    uint32_t vision_tokens = 0;
    if (edit) {
        Qwen35VisionConfig vc;
        if (!vc.read(config)) throw std::runtime_error("el HNF no trae la torre de visión");
        const Npy image = read_npy(ref / "vae_input0.npy");
        std::vector<uint8_t> rgb = reference_rgb(image);
        Qwen35VisionRunner runner(loader, vc);
        const size_t most = size_t(vc.max_tokens()) * vc.out_hidden;
        cudaMalloc(&vision, most * 2 * (1 + vc.deepstack.size()));
        std::vector<half*> stacks;
        for (size_t j = 0; j < vc.deepstack.size(); ++j) stacks.push_back(vision + (j + 1) * most);
        Gemma4RgbView view;
        view.data = rgb.data();
        view.width = uint32_t(image.shape[2]);
        view.height = uint32_t(image.shape[1]);
        Qwen35ImageGrid grid;
        std::string why;
        if (!runner.run(view, vision, grid, engine.config().stream, &why, stacks)) throw std::runtime_error("la torre: " + why);
        vision_tokens = grid.tokens();
        QImage21PromptImage pi;
        pi.rows = grid.rows;
        pi.columns = grid.columns;
        pi.embeds = vision;
        for (half* d : stacks) pi.deepstack.push_back(d);
        for (uint32_t i = 0; i < ids.size(); ++i)
            if (ids[i] == vc.image_token) { pi.start = i; break; }
        images.push_back(pi);
    }
    const std::string prompt = json_prompt(ref);
    if (!prompt.empty()) {
        std::vector<int32_t> mine = tokenizer->encode(templated(config, prompt, edit));
        if (edit) {
            const int32_t pad = int32_t(config.get<int64_t>("text_image_token_id", -1));
            std::vector<int32_t> expanded;
            for (int32_t id : mine) {
                if (id == pad) expanded.insert(expanded.end(), vision_tokens, pad);
                else expanded.push_back(id);
            }
            mine.swap(expanded);
        }
        std::printf("ids del motor: %zu, %s a los de la referencia; system: %u tokens\n", mine.size(),
                    mine == ids ? "iguales" : "DISTINTOS", drop);
    }
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error("no cargo el codificador: " + loader.last_error());
    QImage21TextEncoder encoder;
    encoder.prepare(engine, config, uint32_t(ids.size()));
    std::vector<uint32_t> probes;
    for (uint32_t k : {0u, 17u, 35u}) if (fs::exists(ref / ("text_layer" + std::to_string(k) + ".npy"))) probes.push_back(k);
    std::vector<std::vector<float>> captured;
    const uint32_t rows = encoder.encode(engine, config, ids, drop, probes, &captured, images);
    if (vision) cudaFree(vision);
    for (size_t i = 0; i < probes.size(); ++i)
        compare(("capa " + std::to_string(probes[i])).c_str(), captured[i], read_npy(ref / ("text_layer" + std::to_string(probes[i]) + ".npy")).data);
    const Npy want = read_npy(ref / "prompt_embeds.npy");
    if (want.rows != rows) throw std::runtime_error("la referencia tiene " + std::to_string(want.rows) + " filas y el motor " + std::to_string(rows));
    std::vector<float> mine = npy::grab(engine, encoder.output());
    mine.resize(size_t(rows) * encoder.hidden());
    std::printf("codificador: %zu tokens, %u filas para el DiT\n", ids.size(), rows);
    compare("prompt_embeds", mine, want.data);
    fs::create_directories(ref / "motor");
    npy::write_npy(ref / "motor" / "prompt_embeds.npy", mine, rows, encoder.hidden());
    return 0;
}

// Un número de ref.json.
uint32_t json_int(const fs::path& ref, const std::string& key) {
    std::ifstream json(ref / "ref.json");
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    const size_t at = text.find("\"" + key + "\": ");
    if (at == std::string::npos) throw std::runtime_error("ref.json no trae " + key);
    return uint32_t(std::stoul(text.substr(at + key.size() + 4)));
}

int run_dit(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_DIFFUSION, engine)) throw std::runtime_error("no cargo el DiT: " + loader.last_error());
    const ModelConfig config = loader.config();
    const Npy prompt = read_npy(ref / "prompt_embeds.npy"), noise = read_npy(ref / "noise.npy");
    {
        std::vector<half> low(prompt.data.size());
        for (size_t i = 0; i < low.size(); ++i) low[i] = __float2half(float(prompt.data[i]));
        engine.tensors().allocate_and_register("_dump.prompt", {uint32_t(prompt.rows), uint32_t(prompt.cols)}, dtype::FP16());
        cudaMemcpy(engine.tensors().get("_dump.prompt")->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice);
    }
    const uint32_t gh = json_int(ref, "height") / 16, gw = json_int(ref, "width") / 16;
    // Los tramos del prefijo: las rachas de image_pad_mask son las fotos (su rejilla, la de su
    // entrada del VAE entre 16), y lo demás, texto.
    std::vector<QImage21Segment> segments;
    std::vector<float> references;
    {
        const Npy mask = read_npy(ref / "image_pad_mask.npy");
        int photo = 0;
        for (size_t i = 0; i < mask.data.size();) {
            const bool image = mask.data[i] != 0;
            size_t j = i;
            while (j < mask.data.size() && (mask.data[j] != 0) == image) ++j;
            QImage21Segment segment;
            segment.image = image;
            if (image) {
                const Npy input = read_npy(ref / ("vae_input" + std::to_string(photo++) + ".npy"));
                segment.grid_h = uint32_t(input.shape[1] / 16);
                segment.grid_w = uint32_t(input.shape[2] / 16);
                if (segment.encoder_rows() != j - i) throw std::runtime_error("la foto no ocupa los puestos que dice su rejilla");
            } else {
                segment.rows = uint32_t(j - i);
            }
            segments.push_back(segment);
            i = j;
        }
        if (photo) {
            const Npy latents = read_npy(ref / "ref_latents.npy");
            references.assign(latents.data.begin(), latents.data.end());
        }
    }
    QImage21Dit dit;
    dit.prepare(engine, config, segments, gh, gw);
    const auto t_prompt = std::chrono::steady_clock::now();
    dit.set_prompt(engine, "_dump.prompt", references);
    std::printf("DiT: prefijo de %u filas en %.0f ms, %u tokens de imagen\n", dit.prefix_tokens(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prompt).count(), dit.image_tokens());
    const std::vector<float> sigmas = QImage21Dit::sigmas(config);
    const Npy ref_sigmas = read_npy(ref / "sigmas.npy");
    double worst = 0;
    for (size_t i = 0; i < sigmas.size() && i < ref_sigmas.data.size(); ++i) worst = std::max(worst, std::fabs(sigmas[i] - ref_sigmas.data[i]));
    std::printf("sigmas: %zu, máxima diferencia con la referencia %.2g\n", sigmas.size(), worst);
    dit.set_latents(engine, std::vector<float>(noise.data.begin(), noise.data.end()));
    const size_t D = size_t(config.get<int64_t>("dit_heads", 0)) * config.get<int64_t>("dit_head_dim", 0), N = dit.image_tokens();
    const bool blocks = fs::exists(ref / "step0_block0.npy");
    const uint32_t steps = uint32_t(sigmas.size() - 1);
    for (uint32_t i = 0; i < steps; ++i) {
        const std::vector<double> in = read_npy(ref / ("step" + std::to_string(i) + "_in.npy")).data;
        std::printf("paso %u (sigma %.4f): entrada %.5f", i, sigmas[i], npy::rel(dit.latents(engine), in));
        std::vector<CommandBuffer> commands = dit.step(engine, sigmas[i]);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t b = 0; b < commands.size(); ++b) {
            engine.execute(commands[b]);
            if (i != 0 || b == 0 || b + 1 == commands.size() || !blocks) continue;
            std::vector<float> h = npy::grab(engine, "_q21d.h");
            h.resize(N * D);
            const Npy want = read_npy(ref / ("step0_block" + std::to_string(b - 1) + ".npy"));
            const std::vector<double> tail(want.data.end() - N * D, want.data.end());
            std::printf("%s  bloque %2zu: %.5f\n", b == 1 ? "\n" : "", b - 1, npy::rel(h, tail));
        }
        engine.sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const std::vector<double> v = read_npy(ref / ("step" + std::to_string(i) + "_out.npy")).data;
        std::printf("%s velocidad %.5f", i == 0 && blocks ? "  →" : ",", npy::rel(npy::grab(engine, dit.velocity()), v));
        if (i > 0 || !blocks) std::printf(" (%.0f ms)", ms);
        std::printf("\n");
        engine.execute(dit.euler(sigmas[i + 1] - sigmas[i]));
    }
    const std::vector<float> mine = dit.latents(engine);
    std::printf("latentes finales: %.5f\n", npy::rel(mine, read_npy(ref / "latents_final.npy").data));
    fs::create_directories(ref / "motor");
    npy::write_npy(ref / "motor" / "latents_final.npy", mine, N, dit.in_channels());
    return 0;
}

// PSNR en [0, 1] de dos imágenes planas [canales, H, W] en [−1, 1].
double psnr(const std::vector<float>& mine, const std::vector<double>& ref, size_t count) {
    double mse = 0;
    for (size_t i = 0; i < count; ++i) {
        const double a = std::clamp(mine[i] * 0.5 + 0.5, 0.0, 1.0), b = std::clamp(ref[i] * 0.5 + 0.5, 0.0, 1.0);
        mse += (a - b) * (a - b);
    }
    return 10.0 * std::log10(1.0 / std::max(mse / double(count), 1e-20));
}

int run_vae(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    const ModelConfig config = loader.config();
    const Npy latents = read_npy(ref / "latents_vae.npy"), rgba = read_npy(ref / "image_rgba.npy");
    const uint32_t H = uint32_t(rgba.shape[1]), W = uint32_t(rgba.shape[2]);
    QImage21Vae vae;
    vae.prepare(engine, config);
    std::printf("VAE: %.0f MB para decodificar %ux%u\n", vae.decode_bytes(H, W) / 1048576.0, W, H);
    const std::vector<float> lat(latents.data.begin(), latents.data.end());
    std::vector<float> image;
    for (int i = 0; i < 2; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        image = vae.decode(engine, lat, H, W);
        std::printf("VAE: %ux%u en %.0f ms\n", W, H, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("latentes de la referencia: PSNR %.1f dB (RGBA)\n", psnr(image, rgba.data, rgba.data.size()));
    fs::create_directories(ref / "motor");
    write_png_rgb((ref / "motor" / "vae.png").string(), QImage21Vae::to_rgb8(image, H, W), W, H);
    if (fs::exists(ref / "motor" / "latents_final.npy")) {
        const Npy packed = read_npy(ref / "motor" / "latents_final.npy");
        const std::vector<float> own = vae.decode(engine, vae.unpack(std::vector<float>(packed.data.begin(), packed.data.end()), H, W), H, W);
        std::printf("DiT y VAE del motor: PSNR %.1f dB frente a la imagen de la referencia\n", psnr(own, rgba.data, size_t(3) * H * W));
        write_png_rgb((ref / "motor" / "imagen.png").string(), QImage21Vae::to_rgb8(own, H, W), W, H);
    }
    return 0;
}

std::vector<float> download_half(const half* data, size_t count) {
    std::vector<half> raw(count);
    cudaMemcpy(raw.data(), data, count * 2, cudaMemcpyDeviceToHost);
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = __half2float(raw[i]);
    return out;
}

int run_ref(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    const ModelConfig config = loader.config();
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    QImage21Vae vae;
    vae.prepare(engine, config);
    const Npy latents = read_npy(ref / "ref_latents.npy");
    size_t row = 0;
    for (int n = 0; fs::exists(ref / ("vae_input" + std::to_string(n) + ".npy")); ++n) {
        const Npy image = read_npy(ref / ("vae_input" + std::to_string(n) + ".npy"));
        const uint32_t H = uint32_t(image.shape[1]), W = uint32_t(image.shape[2]);
        const std::vector<float> pixels(image.data.begin(), image.data.end());
        std::vector<float> mine;
        for (int i = 0; i < 2; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            mine = vae.encode(engine, pixels, H, W);
            std::printf("referencia %d (%ux%u): codificada en %.0f ms\n", n, W, H,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const std::vector<double> want(latents.data.begin() + row * latents.cols,
                                       latents.data.begin() + (row + mine.size() / latents.cols) * latents.cols);
        std::printf("  latentes del VAE: error relativo %.5f\n", npy::rel(mine, want));
        row += mine.size() / latents.cols;

        // La torre con la misma foto: los tres primeros canales a 8 bits.
        if (n != 0 || !fs::exists(ref / "vision_embeds.npy")) continue;
        Qwen35VisionConfig vc;
        if (!vc.read(config)) throw std::runtime_error("el HNF no trae la torre de visión");
        std::vector<uint8_t> rgb(size_t(H) * W * 3);
        for (size_t p = 0; p < size_t(H) * W; ++p)
            for (int c = 0; c < 3; ++c) rgb[3 * p + c] = uint8_t(std::lround((image.data[c * size_t(H) * W + p] + 1.0) * 127.5));
        Qwen35VisionRunner runner(loader, vc);
        const Npy embeds = read_npy(ref / "vision_embeds.npy");
        const size_t count = embeds.data.size();
        half* out = nullptr;
        cudaMalloc(&out, count * 2 * (1 + vc.deepstack.size()));
        std::vector<half*> stacks;
        for (size_t j = 0; j < vc.deepstack.size(); ++j) stacks.push_back(out + (j + 1) * count);
        Gemma4RgbView view;
        view.data = rgb.data();
        view.width = W;
        view.height = H;
        Qwen35ImageGrid grid;
        std::string why;
        const auto t0 = std::chrono::steady_clock::now();
        if (!runner.run(view, out, grid, engine.config().stream, &why, stacks)) throw std::runtime_error("la torre: " + why);
        std::printf("torre: %ux%u vectores en %.0f ms\n", grid.rows, grid.columns,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        if (size_t(grid.tokens()) * vc.out_hidden != count) throw std::runtime_error("la torre da otro número de vectores");
        compare("vision_embeds", download_half(out, count), embeds.data);
        for (size_t j = 0; j < stacks.size(); ++j)
            compare(("deepstack " + std::to_string(j)).c_str(), download_half(stacks[j], count),
                    read_npy(ref / ("vision_deepstack" + std::to_string(j) + ".npy")).data);
        cudaFree(out);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc == 4 ? argv[3] : "texto";
    if ((argc != 3 && argc != 4) || (mode != "texto" && mode != "dit" && mode != "vae" && mode != "ref")) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> <carpeta de qimage21_ref.py> [texto | dit | vae | ref]" << std::endl;
        return 1;
    }
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no abro el HNF: " + loader.last_error());
        if (mode == "dit") return run_dit(engine, loader, argv[2]);
        if (mode == "vae") return run_vae(engine, loader, argv[2]);
        if (mode == "ref") return run_ref(engine, loader, argv[2]);
        return run_text(engine, loader, argv[2]);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
