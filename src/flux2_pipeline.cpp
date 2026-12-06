#include "flux2_pipeline.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <random>
#include <stdexcept>

namespace helios {
namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// ¿Caben `bytes` en la VRAM libre con `margin` de sobra? Por defecto, margen para la memoria de
// trabajo de un paso del DiT.
bool fits(uint64_t bytes, uint64_t margin = uint64_t(1536) << 20) {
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
    if (loader_.is_block_loaded(block) && !loader_.unload_block(block, engine))
        throw std::runtime_error(std::string("no libero ") + block_name(block) + ": " + loader_.last_error());
}

std::string Flux2Pipeline::templated(const std::string& prompt) const {
    const std::string open = config_.get<std::string>("chat_turn_open", "");
    const std::string close = config_.get<std::string>("chat_turn_close", "");
    if (open.empty() || close.empty()) throw std::runtime_error("el HNF no trae las marcas del chat");
    return open + "user\n" + prompt + close + "\n" + open + "assistant\n" + config_.get<std::string>("chat_assistant_no_thinking", "");
}

Flux2Image Flux2Pipeline::generate(Engine& engine, const Flux2Request& request) {
    if (request.width % 16 || request.height % 16 || !request.width || !request.height)
        throw std::runtime_error("el ancho y el alto tienen que ser múltiplos de 16");
    Flux2Image out;
    loads_ = 0;
    out.width = request.width;
    out.height = request.height;
    out.steps = request.steps ? request.steps : uint32_t(config_.get<int64_t>("image_default_steps", 4));

    // 1. El prompt, por el codificador.
    auto start = std::chrono::steady_clock::now();
    const HTFTokenizer* tokenizer = loader_.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const std::vector<int32_t> ids = tokenizer->encode(templated(request.prompt));
    // Si el codificador no cabe con el DiT (FP16 en 12 GB), el DiT se libera y vuelve después.
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !fits(loader_.block_vram_bytes(BLOCK_TEXT_MODEL))) drop(engine, BLOCK_DIFFUSION);
    ensure(engine, BLOCK_TEXT_MODEL);
    if (!encoder_ready_) { encoder_.prepare(engine, config_); encoder_ready_ = true; }
    out.prompt_tokens = encoder_.encode(engine, config_, ids);
    out.encode_ms = ms_since(start);

    // 2. El DiT. Si no cabe con el codificador, el codificador se va (vuelve en el próximo prompt).
    start = std::chrono::steady_clock::now();
    if (!loader_.is_block_loaded(BLOCK_DIFFUSION) && !fits(loader_.block_vram_bytes(BLOCK_DIFFUSION))) drop(engine, BLOCK_TEXT_MODEL);
    ensure(engine, BLOCK_DIFFUSION);
    const uint32_t gh = request.height / 16, gw = request.width / 16;
    if (dit_h_ != gh || dit_w_ != gw) {
        if (dit_h_) dit_.release(engine);
        dit_.prepare(engine, config_, gh, gw);
        dit_h_ = gh;
        dit_w_ = gw;
    }
    dit_.set_prompt(engine, encoder_.output());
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

    // 3. El VAE, en FP32. Si no cabe (1024² pide unos 3,5 GB), se suelta el codificador y, si
    // aún falta, el DiT: vuelven a cargarse con el próximo prompt.
    start = std::chrono::steady_clock::now();
    if (vae_h_ != request.height || vae_w_ != request.width) {
        if (vae_h_) { vae_.release(engine); vae_h_ = vae_w_ = 0; }
        const uint64_t need = Flux2Vae::working_bytes(config_, request.height, request.width) +
            (loader_.is_block_loaded(BLOCK_AUTOENCODER) ? 0 : 3 * loader_.block_vram_bytes(BLOCK_AUTOENCODER));
        const uint64_t margin = uint64_t(256) << 20;
        if (!fits(need, margin)) drop(engine, BLOCK_TEXT_MODEL);
        if (!fits(need, margin)) {
            dit_.release(engine);
            dit_h_ = dit_w_ = 0;
            drop(engine, BLOCK_DIFFUSION);
        }
    }
    ensure(engine, BLOCK_AUTOENCODER);
    if (vae_h_ != request.height || vae_w_ != request.width) {
        vae_.prepare(engine, config_, request.height, request.width);
        vae_h_ = request.height;
        vae_w_ = request.width;
    }
    out.rgb = Flux2Vae::to_rgb8(vae_.decode(engine, vae_.unpack(latents)), request.height, request.width);
    out.decode_ms = ms_since(start);
    out.loads = loads_;
    return out;
}

}  // namespace helios
