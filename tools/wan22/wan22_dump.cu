// Wan 2.2 en el motor frente a la referencia de tools/wan22/wan22_ref.py.
//
//     wan22_dump <modelo.hnf> <carpeta de la referencia> [texto | dit | vae | foto] [motor]
//
// texto (por defecto): los ids de la referencia (input_ids.npy) por el UMT5 del motor; compara las
// capas volcadas (text_layerK.npy) y el resultado (prompt_embeds.npy): ‖motor − ref‖ / ‖ref‖. Deja el suyo en <carpeta>/motor/prompt_embeds.npy.
//
// dit: los dos DiT con el texto y el ruido de la referencia. Compara el residuo tras cada bloque de los
// pasos volcados (stepN_blockK.npy, si se hizo con --bloques), la velocidad de cada paso y los latentes
// finales, que deja en <carpeta>/motor/latents_final.npy. Los bloques van en la RAM y suben a la VRAM
// según tocan. WAN_LORA=high,low[,fuerza] suma esa pareja. Con WAN_FORZAR=1 cada paso parte de la entrada de la referencia, no de la del motor. Con
// «motor» detrás, el texto es el que dejó `texto`: así se ve lo que pone la cuantización del UMT5.
// vae: decodifica los latentes de la referencia (latents_final.npy) y compara cada cuadro con los suyos
// (video.npy): PSNR. Con «motor» detrás, los de motor/latents_final.npy (lo que dejó `dit`). Deja los
// cuadros en <carpeta>/motor/video.rgb (RGB de 8 bits seguido).
//
// foto (I2V): la foto ya encajada de la referencia (photo.npy) por el codificador del VAE; compara cada cuadro latente con
// los suyos (los 16 últimos canales de condition.npy). En I2V, `dit` usa condition.npy.
//
// Con un HNF recortado (hnf10 convert --bloques N) solo se miran los bloques.
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "host_weight_streamer.hpp"
#include "kernels.hpp"
#include "wan22_dit.hpp"
#include "wan22_text_encoder.hpp"
#include "wan22_vae.hpp"
#include "../npy.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

using namespace helios;
namespace fs = std::filesystem;
using npy::grab;
using npy::Npy;
using npy::read_npy;
using npy::rel;
using npy::write_npy;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

int run_text(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error("no cargo el UMT5: " + loader.last_error());
    const Npy ids = read_npy(ref / "input_ids.npy"), embeds = read_npy(ref / "prompt_embeds.npy");
    Wan22TextEncoder encoder;
    encoder.prepare(engine, loader.config(), uint32_t(ids.rows * ids.cols));
    encoder.encode(engine, std::vector<int32_t>(ids.data.begin(), ids.data.end()), [&](uint32_t l) {
        const fs::path file = ref / ("text_layer" + std::to_string(l) + ".npy");
        if (fs::exists(file)) std::printf("  capa %2u: %.5f\n", l, rel(grab(engine, "_wt.h"), read_npy(file).data));
    });
    const std::vector<float> mine = grab(engine, encoder.output());
    std::printf("  salida: %.5f\n", rel(mine, embeds.data));
    fs::create_directories(ref / "motor");
    write_npy(ref / "motor" / "prompt_embeds.npy", mine, embeds.rows, embeds.cols);
    return 0;
}

int run_dit(Engine& engine, HnfLoader& loader, const fs::path& ref, bool own_text) {
    const ModelConfig config = loader.config();
    const std::vector<std::string> experts = Wan22Dit::expert_prefixes(config);
    const Npy prompt = read_npy((own_text ? ref / "motor" : ref) / "prompt_embeds.npy"), noise = read_npy(ref / "noise.npy");
    engine.tensors().allocate_and_register(Wan22TextEncoder::kOutput, {uint32_t(prompt.rows), uint32_t(prompt.cols)}, dtype::FP16());
    {
        std::vector<half> low(prompt.data.size());
        for (size_t i = 0; i < low.size(); ++i) low[i] = __float2half(float(prompt.data[i]));
        cudaMemcpy(engine.tensors().get(Wan22TextEncoder::kOutput)->ptr, low.data(), low.size() * 2, cudaMemcpyHostToDevice);
    }
    Wan22LoraSet loras;
    if (const char* text = std::getenv("WAN_LORA")) {
        std::stringstream in(text);
        std::string high, low, strength;
        std::getline(in, high, ',');
        std::getline(in, low, ',');
        std::getline(in, strength);
        loras.open(engine, config, {{high, low, strength.empty() ? 1.0f : std::stof(strength)}});
    }
    Wan22Dit dit;
    dit.set_loras(&loras);
    dit.prepare(engine, config, uint32_t(noise.shape.at(1)), uint32_t(noise.shape.at(2)), uint32_t(noise.shape.at(3)));
    dit.set_latents(engine, std::vector<float>(noise.data.begin(), noise.data.end()));
    if (Wan22Dit::condition_channels(config)) {
        const Npy condition = read_npy(ref / "condition.npy");
        dit.set_condition(engine, std::vector<float>(condition.data.begin(), condition.data.end()));
    }
    const std::vector<float> sigmas = Wan22Dit::sigmas(config);
    std::printf("DiT: %u puestos, %u pasos\n", dit.tokens(), dit.steps());
    const bool forced = std::getenv("WAN_FORZAR") != nullptr;
    std::unique_ptr<HostWeightStreamer> streamer;
    for (uint32_t i = 0; i < dit.steps(); ++i) {
        if (i == 0 || dit.expert(i) != dit.expert(i - 1)) {
            const auto t0 = Clock::now();
            dit.set_streamer(nullptr);
            streamer.reset();
            if (i && !loader.unload_block(BLOCK_DIFFUSION, engine)) throw std::runtime_error("no suelto el DiT: " + loader.last_error());
            const std::string prefix = experts[dit.expert(i)];
            loader.set_tensor_filter([prefix](const TensorEntry& e) { return e.name.rfind(prefix, 0) == 0; });
            loader.set_host_ram_filter([prefix](const TensorEntry& e) { return e.name.rfind(prefix + "block", 0) == 0; });
            if (!loader.load_block(BLOCK_DIFFUSION, engine)) throw std::runtime_error("no cargo el DiT: " + loader.last_error());
            loras.unload(engine);
            loras.load(engine, dit.expert(i));
            streamer = std::make_unique<HostWeightStreamer>(engine, Wan22Dit::block_prefixes(config, dit.expert(i)));
            dit.set_streamer(streamer.get());
            dit.set_prompt(engine, Wan22TextEncoder::kOutput, dit.expert(i));
            std::printf("%s cargado en %.1f s\n", prefix.c_str(), ms_since(t0) / 1000);
        }
        const std::string step = "step" + std::to_string(i);
        const Npy in = read_npy(ref / (step + "_in.npy"));
        if (forced) dit.set_latents(engine, std::vector<float>(in.data.begin(), in.data.end()));
        std::printf("paso %u (sigma %.5f): entrada %.5f\n", i, sigmas[i], rel(dit.latents(engine), in.data));
        const std::vector<CommandBuffer> commands = dit.step(i);
        const size_t layers = commands.size() - 2;
        if (fs::exists(ref / (step + "_block0.npy"))) {
            engine.execute(commands[0]);
            for (size_t l = 0; l < layers; ++l) {
                streamer->run(l, commands[l + 1]);
                std::printf("  bloque %2zu: %.5f\n", l, rel(grab(engine, Wan22Dit::kResidual), read_npy(ref / (step + "_block" + std::to_string(l) + ".npy")).data));
            }
            engine.execute(commands.back());
        } else {
            const auto t0 = Clock::now();
            dit.run_step(engine, commands);
            engine.sync();
            std::printf("  %.0f ms\n", ms_since(t0));
        }
        std::printf("  velocidad %.5f\n", rel(dit.velocity(engine), read_npy(ref / (step + "_out.npy")).data));
        engine.execute(dit.euler(sigmas[i + 1] - sigmas[i]));
    }
    const std::vector<float> mine = dit.latents(engine);
    std::printf("latentes finales: %.5f\n", rel(mine, read_npy(ref / "latents_final.npy").data));
    fs::create_directories(ref / "motor");
    write_npy(ref / "motor" / "latents_final.npy", mine, noise.rows, noise.cols);
    return 0;
}

// video.npy: uint8 [cuadros, alto, ancho, 3]; se lee aparte porque npy.hpp no trae ese tipo.
std::vector<uint8_t> read_video(const fs::path& path, size_t bytes) {
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    uint16_t header = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char*>(&header), 2);
    in.seekg(10 + header);
    std::vector<uint8_t> out(bytes);
    in.read(reinterpret_cast<char*>(out.data()), std::streamsize(bytes));
    if (!in) throw std::runtime_error(path.string() + " no tiene ese tamaño");
    return out;
}

int run_vae(Engine& engine, HnfLoader& loader, const fs::path& ref, bool mine) {
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    const Npy shape = read_npy(ref / "latents_final.npy"), latents = mine ? read_npy(ref / "motor" / "latents_final.npy") : shape;
    const uint32_t T = uint32_t(shape.shape.at(1)), h = uint32_t(shape.shape.at(2)), w = uint32_t(shape.shape.at(3));
    Wan22Vae vae;
    vae.prepare(engine, loader.config());
    std::printf("VAE: %.0f MB para decodificar\n", vae.decode_bytes(h, w) / 1048576.0);
    const size_t bytes = size_t(h) * w * 64 * 3, frames = 4 * (T - 1) + 1;
    const std::vector<uint8_t> video = read_video(ref / "video.npy", bytes * frames);
    fs::create_directories(ref / "motor");
    std::ofstream raw(ref / "motor" / "video.rgb", std::ios::binary);
    double worst = 1e9, total = 0;
    const auto t0 = Clock::now();
    vae.decode(engine, std::vector<float>(latents.data.begin(), latents.data.end()), T, h, w, [&](uint32_t f, const std::vector<uint8_t>& rgb) {
        double error = 0;
        for (size_t i = 0; i < bytes; ++i) { const double d = double(rgb[i]) - video[f * bytes + i]; error += d * d; }
        const double psnr = 10 * std::log10(255.0 * 255.0 / std::max(error / bytes, 1e-9));
        std::printf("  cuadro %2u: %.1f dB\n", f, psnr);
        worst = std::min(worst, psnr);
        total += error;
        raw.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(bytes));
    });
    std::printf("%zu cuadros en %.0f ms: %.1f dB, el peor %.1f\n", frames, ms_since(t0),
                10 * std::log10(255.0 * 255.0 / std::max(total / (double(bytes) * frames), 1e-9)), worst);
    return 0;
}

int run_photo(Engine& engine, HnfLoader& loader, const fs::path& ref) {
    if (!loader.load_block(BLOCK_AUTOENCODER, engine)) throw std::runtime_error("no cargo el VAE: " + loader.last_error());
    const Npy photo = read_npy(ref / "photo.npy"), condition = read_npy(ref / "condition.npy");
    const uint32_t T = uint32_t(condition.shape.at(1)), h = uint32_t(condition.shape.at(2)), w = uint32_t(condition.shape.at(3));
    Wan22Vae vae;
    vae.prepare(engine, loader.config());
    std::printf("VAE: %.0f MB para codificar\n", vae.encode_bytes(h, w) / 1048576.0);
    const auto t0 = Clock::now();
    const std::vector<float> mine = vae.encode_photo(engine, std::vector<float>(photo.data.begin(), photo.data.end()), T, h, w);
    const double ms = ms_since(t0);
    const size_t frame = size_t(h) * w, z = mine.size() / (T * frame), skip = condition.data.size() - mine.size();
    for (uint32_t t = 0; t < T; ++t) {
        double error = 0, total = 0;
        for (size_t c = 0; c < z; ++c)
            for (size_t p = 0; p < frame; ++p) {
                const size_t i = (c * T + t) * frame + p;
                const double want = condition.data[skip + i], d = mine[i] - want;
                error += d * d;
                total += want * want;
            }
        std::printf("  cuadro latente %2u: %.5f\n", t, std::sqrt(error / total));
    }
    std::printf("%u cuadros latentes en %.0f ms\n", T, ms);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "uso: wan22_dump <modelo.hnf> <carpeta de la referencia> [texto | dit | vae | foto] [motor]\n");
        return 2;
    }
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no abro el HNF: " + loader.last_error());
        const std::string mode = argc > 3 ? argv[3] : "texto";
        const bool own = argc > 4 && std::string(argv[4]) == "motor";
        if (mode == "texto") return run_text(engine, loader, argv[2]);
        if (mode == "dit") return run_dit(engine, loader, argv[2], own);
        if (mode == "vae") return run_vae(engine, loader, argv[2], own);
        if (mode == "foto") return run_photo(engine, loader, argv[2]);
        throw std::runtime_error("modo desconocido: " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
