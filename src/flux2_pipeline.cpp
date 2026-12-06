#include "flux2_pipeline.hpp"

#include "gemma4_vision_preprocess.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

namespace helios {
namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// ¿Caben `bytes` en la VRAM libre con `margin` de sobra? El margen cubre lo que reservan aparte
// cuBLAS, la descompresión de pesos y la atención por GEMM del VAE (256 MB a 1024², la primera vez).
constexpr uint64_t kMargin = uint64_t(384) << 20;

bool fits(uint64_t bytes, uint64_t margin = kMargin) {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return false;
    return free > bytes + margin;
}

}  // namespace

void Flux2Pipeline::open(Engine& engine, const std::string& path) {
    if (!loader_.open(path)) throw std::runtime_error("no abro " + path + ": " + loader_.last_error());
    config_ = loader_.config();
    if (config_.get<std::string>("image_family", "") != "flux2") throw std::runtime_error(path + " no es un HNF de FLUX.2");
    (void)engine;
}

void Flux2Pipeline::ensure(Engine& engine, BlockID block) {
    if (loader_.is_block_loaded(block)) return;
    ++loads_;
    if (!loader_.load_block(block, engine)) throw std::runtime_error(std::string("no cargo ") + block_name(block) + ": " + loader_.last_error());
}

void Flux2Pipeline::drop(Engine& engine, BlockID block) {
    if (block == BLOCK_DIFFUSION) release_dit(engine);
    if (loader_.is_block_loaded(block) && !loader_.unload_block(block, engine))
        throw std::runtime_error(std::string("no libero ") + block_name(block) + ": " + loader_.last_error());
}

void Flux2Pipeline::release_dit(Engine& engine) {
    if (dit_grids_.empty()) return;
    dit_.release(engine);
    dit_grids_.clear();
}

std::string Flux2Pipeline::templated(const std::string& prompt) const {
    const std::string open = config_.get<std::string>("chat_turn_open", "");
    const std::string close = config_.get<std::string>("chat_turn_close", "");
    if (open.empty() || close.empty()) throw std::runtime_error("el HNF no trae las marcas del chat");
    return open + "user\n" + prompt + close + "\n" + open + "assistant\n" + config_.get<std::string>("chat_assistant_no_thinking", "");
}

Flux2Picture Flux2Pipeline::prepare_reference(const Flux2Picture& picture) {
    if (!picture.width || !picture.height || picture.rgb.size() != size_t(picture.width) * picture.height * 3)
        throw std::runtime_error("foto de referencia vacía o de otro tamaño");
    Flux2Picture image = picture;
    const auto resize = [](const Flux2Picture& from, uint32_t width, uint32_t height) {
        Flux2Picture to;
        to.width = width;
        to.height = height;
        Gemma4RgbView view;
        view.data = from.rgb.data();
        view.width = from.width;
        view.height = from.height;
        if (!resize_rgb_lanczos(view, width, height, to.rgb)) throw std::runtime_error("no puedo redimensionar la referencia");
        return to;
    };
    // _resize_to_target_area: a 1024² de área, truncando.
    constexpr double kArea = 1024.0 * 1024.0;
    if (double(image.width) * image.height > kArea) {
        const double scale = std::sqrt(kArea / (double(image.width) * image.height));
        image = resize(image, uint32_t(image.width * scale), uint32_t(image.height * scale));
    }
    const uint32_t width = image.width / 16 * 16, height = image.height / 16 * 16;
    if (!width || !height) throw std::runtime_error("la referencia mide menos de 16 píxeles");
    // preprocess(resize_mode="crop"): Flux2ImageProcessor._resize_and_crop recorta al centro, sin
    // redimensionar.
    const uint32_t x0 = (image.width - width) / 2, y0 = (image.height - height) / 2, sw = image.width;
    Flux2Picture out;
    out.width = width;
    out.height = height;
    out.rgb.resize(size_t(width) * height * 3);
    for (uint32_t y = 0; y < height; ++y)
        std::copy_n(image.rgb.data() + (size_t(y0 + y) * sw + x0) * 3, size_t(width) * 3, out.rgb.data() + size_t(y) * width * 3);
    return out;
}

Flux2Image Flux2Pipeline::generate(Engine& engine, const Flux2Request& request) {
    std::vector<Flux2Picture> references;
    for (const Flux2Picture& picture : request.references) references.push_back(prepare_reference(picture));
    Flux2Image out;
    loads_ = 0;
    out.width = request.width ? request.width : references.empty() ? 1024 : references[0].width;
    out.height = request.height ? request.height : references.empty() ? 1024 : references[0].height;
    if (out.width % 16 || out.height % 16) throw std::runtime_error("el ancho y el alto tienen que ser múltiplos de 16");
    out.steps = request.steps ? request.steps : uint32_t(config_.get<int64_t>("image_default_steps", 4));
    std::vector<std::pair<uint32_t, uint32_t>> grids = {{out.height / 16, out.width / 16}};
    for (const Flux2Picture& r : references) grids.push_back({r.height / 16, r.width / 16});
    const std::vector<std::pair<uint32_t, uint32_t>> ref_grids(grids.begin() + 1, grids.end());

    // 1. El prompt, por el codificador. Si no cabe con el DiT (FP16 en 12 GB), el DiT se libera.
    auto start = std::chrono::steady_clock::now();
    const HTFTokenizer* tokenizer = loader_.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const std::vector<int32_t> ids = tokenizer->encode(templated(request.prompt));
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !fits(loader_.block_vram_bytes(BLOCK_TEXT_MODEL))) drop(engine, BLOCK_DIFFUSION);
    ensure(engine, BLOCK_TEXT_MODEL);
    if (!encoder_ready_) { encoder_.prepare(engine, config_); encoder_ready_ = true; }
    out.prompt_tokens = encoder_.encode(engine, config_, ids);
    out.encode_ms = ms_since(start);

    // 2. Las referencias, por el codificador del VAE.
    start = std::chrono::steady_clock::now();
    std::vector<float> ref_latents;
    if (!references.empty()) {
        ensure(engine, BLOCK_AUTOENCODER);
        if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
        uint64_t need = 0;
        for (const Flux2Picture& r : references) need = std::max(need, vae_.encode_bytes(r.height, r.width));
        if (!fits(need)) release_dit(engine);
        if (!fits(need)) drop(engine, BLOCK_TEXT_MODEL);
        if (!fits(need)) drop(engine, BLOCK_DIFFUSION);
        for (const Flux2Picture& r : references) {
            const std::vector<float> packed = vae_.encode(engine, Flux2Vae::from_rgb8(r.rgb, r.height, r.width), r.height, r.width);
            ref_latents.insert(ref_latents.end(), packed.begin(), packed.end());
        }
        vae_.release_work(engine);
    }
    out.reference_ms = ms_since(start);

    // 3. El DiT. Si no cabe con el codificador, el codificador se va (vuelve en el próximo prompt).
    start = std::chrono::steady_clock::now();
    if (dit_grids_ != grids) release_dit(engine);
    const uint64_t dit_work = dit_grids_.empty() ? Flux2Dit::working_bytes(config_, grids[0].first, grids[0].second, ref_grids) : 0;
    const uint64_t dit_weights = loader_.is_block_loaded(BLOCK_DIFFUSION) ? 0 : loader_.block_vram_bytes(BLOCK_DIFFUSION);
    if (!fits(dit_weights + dit_work)) drop(engine, BLOCK_TEXT_MODEL);
    ensure(engine, BLOCK_DIFFUSION);
    if (dit_grids_.empty()) {
        dit_.prepare(engine, config_, grids[0].first, grids[0].second, ref_grids);
        dit_grids_ = grids;
    }
    dit_.set_prompt(engine, encoder_.output());
    if (!ref_latents.empty()) dit_.set_references(engine, ref_latents);
    out.reference_tokens = dit_.reference_tokens();
    std::vector<float> noise(size_t(dit_.image_tokens()) * dit_.in_channels());
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& x : noise) x = normal(rng);
    dit_.set_latents(engine, noise);
    const std::vector<float> sigmas = Flux2Dit::sigmas(out.steps, dit_.image_tokens());
    engine.sync();
    const auto steps_start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < out.steps; ++i) {
        for (CommandBuffer& cb : dit_.step(engine, sigmas[i])) engine.execute(cb);
        engine.execute(dit_.euler(sigmas[i + 1] - sigmas[i]));
    }
    const std::vector<float> latents = dit_.latents(engine);
    out.steps_ms = ms_since(steps_start);
    out.denoise_ms = ms_since(start);

    // 4. El VAE, en FP32. Si no cabe, primero se sueltan los búferes del DiT, luego el codificador
    // de texto y por último el DiT.
    start = std::chrono::steady_clock::now();
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t need = vae_.decode_bytes(out.height, out.width);
    if (!fits(need)) release_dit(engine);
    if (!fits(need)) drop(engine, BLOCK_TEXT_MODEL);
    if (!fits(need)) drop(engine, BLOCK_DIFFUSION);
    out.rgb = Flux2Vae::to_rgb8(vae_.decode(engine, vae_.unpack(latents, out.height, out.width), out.height, out.width), out.height,
                                out.width);
    vae_.release_work(engine);
    out.decode_ms = ms_since(start);
    out.loads = loads_;
    return out;
}

}  // namespace helios
