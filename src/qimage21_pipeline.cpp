#include "qimage21_pipeline.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <random>
#include <stdexcept>

namespace helios {
namespace {

constexpr const char* kContext = "_q21p.ctx";
constexpr uint64_t kMargin = uint64_t(512) << 20;   // cuBLAS, descompresión de pesos y atención

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

bool fits(uint64_t bytes) {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return false;
    return free > bytes + kMargin;
}

}  // namespace

void QImage21Pipeline::open(Engine& engine, const std::string& path) {
    if (!loader_.open(path)) throw std::runtime_error("no abro " + path + ": " + loader_.last_error());
    config_ = loader_.config();
    if (config_.get<std::string>("image_family", "") != "qimage21") throw std::runtime_error(path + " no es un HNF de Qwen-Image-2.1");
    (void)engine;
}

void QImage21Pipeline::ensure(Engine& engine, BlockID block) {
    if (loader_.is_block_loaded(block)) return;
    ++loads_;
    if (!loader_.load_block(block, engine)) throw std::runtime_error(std::string("no cargo ") + block_name(block) + ": " + loader_.last_error());
}

void QImage21Pipeline::drop(Engine& engine, BlockID block) {
    if (block == BLOCK_DIFFUSION) release_dit(engine);
    if (loader_.is_block_loaded(block) && !loader_.unload_block(block, engine))
        throw std::runtime_error(std::string("no libero ") + block_name(block) + ": " + loader_.last_error());
}

void QImage21Pipeline::release_dit(Engine& engine) {
    if (dit_shape_.empty()) return;
    dit_.release(engine);
    dit_shape_.clear();
}

std::string QImage21Pipeline::templated(const std::string& prompt) const {
    std::string tpl = config_.get<std::string>("image_prompt_t2i", "");
    const size_t at = tpl.find("{}");
    if (at == std::string::npos) throw std::runtime_error("el HNF no trae image_prompt_t2i");
    // Sin texto, el codificador no tiene nada que leer: un espacio, como el pipeline.
    return tpl.replace(at, 2, prompt.empty() ? " " : prompt);
}

QImage21Image QImage21Pipeline::generate(Engine& engine, const QImage21Request& request) {
    QImage21Image out;
    loads_ = 0;
    const uint32_t multiple = uint32_t(config_.get<int64_t>("image_size_multiple", 32));
    const uint32_t standard = uint32_t(config_.get<int64_t>("image_output_resolution", 1024));
    out.width = (request.width ? request.width : standard) / multiple * multiple;
    out.height = (request.height ? request.height : standard) / multiple * multiple;
    if (!out.width || !out.height) throw std::runtime_error("imagen demasiado pequeña");
    const uint32_t gh = out.height / 16, gw = out.width / 16;

    // 1. El prompt. El contexto se copia aparte: el codificador puede tener que irse.
    auto start = std::chrono::steady_clock::now();
    const HTFTokenizer* tokenizer = loader_.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const std::vector<int32_t> ids = tokenizer->encode(templated(request.prompt));
    const uint32_t drop_tokens = uint32_t(tokenizer->encode(config_.get<std::string>("image_prompt_system", "")).size());
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !fits(loader_.block_vram_bytes(BLOCK_TEXT_MODEL))) drop(engine, BLOCK_DIFFUSION);
    ensure(engine, BLOCK_TEXT_MODEL);
    encoder_.prepare(engine, config_, uint32_t(ids.size()));
    const uint32_t prefix = encoder_.encode(engine, config_, ids, drop_tokens);
    out.prompt_tokens = prefix;
    if (engine.tensors().exists(kContext)) engine.tensors().remove(kContext);
    engine.tensors().allocate_and_register(kContext, {prefix, encoder_.hidden()}, dtype::FP16());
    if (cudaMemcpy(engine.tensors().get(kContext)->ptr, engine.tensors().get(encoder_.output())->ptr, size_t(prefix) * encoder_.hidden() * 2,
                   cudaMemcpyDeviceToDevice) != cudaSuccess)
        throw std::runtime_error("no copio el contexto del prompt");
    encoder_.release(engine);
    out.encode_ms = ms_since(start);

    // 2. El DiT: el prefijo una vez y los pasos sobre la imagen.
    start = std::chrono::steady_clock::now();
    const std::vector<uint32_t> shape = {prefix, gh, gw};
    if (dit_shape_ != shape) release_dit(engine);
    const uint64_t work = dit_shape_.empty() ? QImage21Dit::working_bytes(config_, prefix, gh, gw) : 0;
    const uint64_t weights = loader_.is_block_loaded(BLOCK_DIFFUSION) ? 0 : loader_.block_vram_bytes(BLOCK_DIFFUSION);
    if (!fits(weights + work)) drop(engine, BLOCK_TEXT_MODEL);
    ensure(engine, BLOCK_DIFFUSION);
    if (dit_shape_.empty()) {
        dit_.prepare(engine, config_, prefix, gh, gw);
        dit_shape_ = shape;
    }
    dit_.set_prompt(engine, kContext);
    std::vector<float> noise(size_t(dit_.image_tokens()) * dit_.in_channels());
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& x : noise) x = normal(rng);
    dit_.set_latents(engine, noise);
    const std::vector<float> sigmas = QImage21Dit::sigmas(config_);
    out.steps = uint32_t(sigmas.size() - 1);
    engine.sync();
    const auto steps_start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < out.steps; ++i) {
        for (CommandBuffer& cb : dit_.step(engine, sigmas[i])) engine.execute(cb);
        engine.execute(dit_.euler(sigmas[i + 1] - sigmas[i]));
    }
    const std::vector<float> latents = dit_.latents(engine);
    out.steps_ms = ms_since(steps_start);
    out.denoise_ms = ms_since(start);

    // 3. El VAE. Si no cabe: los búferes del DiT, el codificador y por último el DiT.
    start = std::chrono::steady_clock::now();
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t need = vae_.decode_bytes(out.height, out.width);
    if (!fits(need)) release_dit(engine);
    if (!fits(need)) drop(engine, BLOCK_TEXT_MODEL);
    if (!fits(need)) drop(engine, BLOCK_DIFFUSION);
    out.rgb = QImage21Vae::to_rgb8(vae_.decode(engine, vae_.unpack(latents, out.height, out.width), out.height, out.width), out.height,
                                   out.width);
    vae_.release_work(engine);
    out.decode_ms = ms_since(start);
    out.loads = loads_;
    return out;
}

}  // namespace helios
