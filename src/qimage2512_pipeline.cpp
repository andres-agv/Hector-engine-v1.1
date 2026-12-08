#include "qimage2512_pipeline.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

namespace helios {
namespace {

constexpr const char* kContext = "_q25p.ctx";
constexpr uint64_t kMargin = uint64_t(512) << 20;        // cuBLAS, descompresión de pesos y atención
constexpr uint64_t kEncoderExtra = uint64_t(512) << 20;  // lo que ocupan de más sobre lo declarado (hex-image)
constexpr uint64_t kDitExtra = uint64_t(256) << 20;
constexpr uint32_t kMinVaeTile = 32;                     // en latentes (256 píxeles con la escala 8)

uint64_t mib(uint64_t bytes) { return (bytes + (1u << 20) - 1) >> 20; }

void require(uint64_t bytes, const char* what, uint64_t droppable = 0) {
    const uint64_t free = free_vram_bytes() + droppable;
    if (free >= bytes + kMargin) return;
    throw std::runtime_error(std::string("Qwen-Image-2512 no cabe en la tarjeta: ") + what + " pide " + std::to_string(mib(bytes + kMargin)) +
                             " MiB de VRAM y hay " + std::to_string(mib(free)) + " libres (otros programas ocupan " +
                             std::to_string(mib(vram_used_by_other_processes())) +
                             "). Prueba un tamaño menor o cierra lo que esté usando la tarjeta.");
}

bool fits(uint64_t bytes) { return free_vram_bytes() > bytes + kMargin; }

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// HELIOS_FLUX_TRAZA=1: VRAM libre en cada fase, para comparar con lo estimado.
void traza(const char* fase, uint64_t estimado = 0) {
    static const bool on = std::getenv("HELIOS_FLUX_TRAZA") != nullptr;
    if (!on) return;
    cudaDeviceSynchronize();
    std::fprintf(stderr, "[TRAZA] %-28s libre %6llu MiB  estimado %6llu MiB\n", fase,
                 (unsigned long long)(free_vram_bytes() >> 20), (unsigned long long)(estimado >> 20));
}

}  // namespace

void QImage2512Pipeline::open(Engine& engine, const std::string& path) {
    if (!loader_.open(path)) throw std::runtime_error("no abro " + path + ": " + loader_.last_error());
    config_ = loader_.config();
    if (config_.get<std::string>("image_family", "") != "qimage2512") throw std::runtime_error(path + " no es un HNF de Qwen-Image-2512");
    (void)engine;
}

void QImage2512Pipeline::ensure(Engine& engine, BlockID block) {
    if (loader_.is_block_loaded(block)) return;
    ++loads_;
    if (!loader_.load_block(block, engine)) throw std::runtime_error(std::string("no cargo ") + block_name(block) + ": " + loader_.last_error());
}

void QImage2512Pipeline::drop(Engine& engine, BlockID block) {
    if (block == BLOCK_DIFFUSION) release_dit(engine);
    if (loader_.is_block_loaded(block) && !loader_.unload_block(block, engine))
        throw std::runtime_error(std::string("no libero ") + block_name(block) + ": " + loader_.last_error());
    if (block == BLOCK_DIFFUSION) dit_streamed_ = false;
    if (block == BLOCK_TEXT_MODEL) encoder_streamed_ = false;
}

void QImage2512Pipeline::load_in_ram(Engine& engine, BlockID block, const std::string& prefix) {
    const uint64_t weights = loader_.block_vram_bytes(block) - loader_.block_working_bytes(block);
    const uint64_t budget = pinned_ram_budget_bytes();
    if (budget && budget < weights + (uint64_t(256) << 20))
        throw std::runtime_error(std::string("Qwen-Image-2512 no cabe: ") + block_name(block) + " no cabe en la VRAM y para tenerlo en RAM hacen falta " +
                                 std::to_string(mib(weights)) + " MiB de RAM anclada, pero el sistema solo deja " +
                                 std::to_string(mib(budget)) + ". Cierra programas o libera la tarjeta.");
    loader_.set_host_ram_filter([prefix](const TensorEntry& entry) { return entry.name.rfind(prefix, 0) == 0; });
    try {
        ensure(engine, block);
    } catch (...) {
        loader_.set_host_ram_filter(nullptr);
        throw;
    }
    loader_.set_host_ram_filter(nullptr);
}

void QImage2512Pipeline::release_dit(Engine& engine) {
    dit_.set_streamer(nullptr);
    streamer_.reset();
    if (dit_shape_.empty()) return;
    dit_.release(engine);
    dit_shape_.clear();
}

uint32_t QImage2512Pipeline::vae_tile(uint32_t height, uint32_t width, uint64_t droppable) {
    const uint32_t full = std::max(height, width) / vae_.scale();
    const uint64_t free = free_vram_bytes() + droppable;
    for (uint32_t t = full;; t -= 8) {
        if (vae_.decode_tiled_bytes(height, width, t) + kMargin <= free) return t;
        if (t < kMinVaeTile + 8) return 0;
    }
}

// El DiT entero si cabe junto al VAE de después; si no, con los bloques en RAM anclada.
void QImage2512Pipeline::load_dit(Engine& engine, uint64_t work, uint64_t vae_work) {
    const bool loaded = loader_.is_block_loaded(BLOCK_DIFFUSION);
    const uint64_t weights = loaded ? 0 : loader_.block_vram_bytes(BLOCK_DIFFUSION) + kDitExtra;
    traza("antes del DiT", weights + work);
    if (!fits(weights + work) && !encoder_streamed_) drop(engine, BLOCK_TEXT_MODEL);
    const char* force = std::getenv("HELIOS_QIMAGE_DIT_RAM");   // pruebas: 1 = por bloques aunque quepa
    if (!loaded && (!fits(weights + work + vae_work) || (force && *force == '1'))) {
        load_in_ram(engine, BLOCK_DIFFUSION, "dit.block");
        dit_streamed_ = true;
    }
    ensure(engine, BLOCK_DIFFUSION);
    traza("DiT cargado", weights);
    if (dit_streamed_ && !streamer_) {
        streamer_ = std::make_unique<HostWeightStreamer>(engine, QImage2512Dit::block_prefixes(config_));
        require(streamer_->vram_bytes() + work, "el DiT por bloques desde la RAM");
        dit_.set_streamer(streamer_.get());
    }
}

std::string QImage2512Pipeline::templated(const std::string& prompt) const {
    std::string tpl = config_.get<std::string>("image_prompt_t2i", "");
    const size_t at = tpl.find("{}");
    if (at == std::string::npos) throw std::runtime_error("el HNF no trae la plantilla del prompt");
    return tpl.replace(at, 2, prompt.empty() ? " " : prompt);
}

uint32_t QImage2512Pipeline::encode(Engine& engine, const std::string& prompt, QImage21Image& out) {
    const HTFTokenizer* tokenizer = loader_.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const uint32_t drop_tokens = uint32_t(config_.get<int64_t>("image_prompt_drop", 0));
    const uint32_t most = uint32_t(config_.get<int64_t>("image_prompt_max_tokens", 1024));
    std::vector<int32_t> ids = tokenizer->encode(templated(prompt));
    // Como el tokenizador del pipeline: truncado a max_tokens más lo que se quita delante.
    if (ids.size() > size_t(most) + drop_tokens) ids.resize(size_t(most) + drop_tokens);
    const uint64_t encoder_bytes = loader_.block_vram_bytes(BLOCK_TEXT_MODEL) + kEncoderExtra;
    traza("inicio, codificador", encoder_bytes);
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL)) {
        const uint64_t dit_room = loader_.is_block_loaded(BLOCK_DIFFUSION) || dit_streamed_ ? 0
            : loader_.block_vram_bytes(BLOCK_DIFFUSION) + kDitExtra;
        const char* force = std::getenv("HELIOS_QIMAGE_ENCODER_RAM");   // pruebas: 1 = por capas aunque quepa
        if (!fits(encoder_bytes + dit_room) || (force && *force == '1')) {
            load_in_ram(engine, BLOCK_TEXT_MODEL, "text.layer");
            encoder_streamed_ = true;
            spill_ = VramSpillWatch();   // la RAM anclada a propósito no es desbordamiento
        }
    }
    ensure(engine, BLOCK_TEXT_MODEL);
    encoder_.prepare(engine, config_, uint32_t(ids.size()));
    if (encoder_streamed_) {
        encoder_streamer_ = std::make_unique<HostWeightStreamer>(engine, encoder_.layer_prefixes());
        require(encoder_streamer_->vram_bytes(), "el codificador por capas desde la RAM");
        encoder_.set_streamer(encoder_streamer_.get());
        out.encoder_from_ram = true;
    }
    const uint32_t text = encoder_.encode(engine, config_, ids, drop_tokens);
    encoder_.set_streamer(nullptr);
    encoder_streamer_.reset();
    // El contexto se copia aparte: el codificador puede tener que irse.
    if (engine.tensors().exists(kContext)) engine.tensors().remove(kContext);
    engine.tensors().allocate_and_register(kContext, {text, encoder_.hidden()}, dtype::FP16());
    if (cudaMemcpy(engine.tensors().get(kContext)->ptr, engine.tensors().get(encoder_.output())->ptr, size_t(text) * encoder_.hidden() * 2,
                   cudaMemcpyDeviceToDevice) != cudaSuccess)
        throw std::runtime_error("no copio el contexto del prompt");
    encoder_.release(engine);
    traza("prompt codificado");
    return text;
}

std::vector<float> QImage2512Pipeline::denoise(Engine& engine, const QImage21Request& request, uint32_t text, uint32_t gh, uint32_t gw,
                                               uint64_t vae_work, QImage21Image& out) {
    const std::vector<uint32_t> shape = {text, gh, gw};
    if (dit_shape_ != shape) release_dit(engine);
    const uint64_t work = dit_shape_.empty() ? QImage2512Dit::working_bytes(config_, text, gh, gw) : 0;
    const bool dit_was_loaded = loader_.is_block_loaded(BLOCK_DIFFUSION);
    load_dit(engine, work, vae_work);
    if (!dit_was_loaded && dit_streamed_) spill_ = VramSpillWatch();
    out.dit_from_ram = dit_streamed_;
    if (dit_shape_.empty()) {
        dit_.prepare(engine, config_, text, gh, gw);
        dit_shape_ = shape;
    }
    traza("DiT preparado", work);
    dit_.set_prompt(engine, kContext);
    // Ruido N(0, 1) ya empaquetado: cada puesto lleva sus 2×2 latentes de cada canal.
    std::vector<float> noise(size_t(dit_.image_tokens()) * dit_.in_channels());
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& x : noise) x = normal(rng);
    dit_.set_latents(engine, noise);
    const std::vector<float> sigmas = QImage2512Dit::sigmas(config_);
    out.steps = uint32_t(sigmas.size() - 1);
    report_progress(request.progress, "denoise", 0, out.steps);
    engine.sync();
    const auto steps_start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < out.steps; ++i) {
        dit_.run_step(engine, dit_.step(i));
        engine.execute(dit_.euler(sigmas[i + 1] - sigmas[i]));
        if (i == 0) {
            engine.sync();
            out.spilled_bytes = spill_.check();
        }
        if (request.progress) {
            engine.sync();
            report_progress(request.progress, "denoise", i + 1, out.steps);
        }
    }
    std::vector<float> latents = dit_.latents(engine);
    out.steps_ms = ms_since(steps_start);
    return latents;
}

void QImage2512Pipeline::decode(Engine& engine, const std::vector<float>& latents, QImage21Image& out) {
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t need = vae_.decode_bytes(out.height, out.width);
    traza("antes del VAE", need);
    if (!fits(need)) release_dit(engine);
    if (!fits(need) && !encoder_streamed_) drop(engine, BLOCK_TEXT_MODEL);
    if (!fits(need) && !dit_streamed_) drop(engine, BLOCK_DIFFUSION);
    const uint32_t full = std::max(out.height, out.width) / vae_.scale();
    uint32_t tile = fits(need) ? full : vae_tile(out.height, out.width, 0);
    if (!tile) {
        drop(engine, BLOCK_TEXT_MODEL);
        drop(engine, BLOCK_DIFFUSION);
        tile = vae_tile(out.height, out.width, 0);
    }
    if (!tile) {
        require(vae_.decode_tiled_bytes(out.height, out.width, kMinVaeTile), "el VAE, aun por trozos,");
        tile = kMinVaeTile;
    }
    // Pruebas: HELIOS_QIMAGE_VAE_TILE=N fuerza trozos de N latentes (8 px cada uno).
    if (const char* forced = std::getenv("HELIOS_QIMAGE_VAE_TILE"); forced && std::atoi(forced) > 0)
        tile = std::min<uint32_t>(tile, uint32_t(std::atoi(forced)));
    if (tile < full) out.vae_tile = tile * vae_.scale();
    traza("VAE", vae_.decode_tiled_bytes(out.height, out.width, tile));
    const std::vector<float> decoded = vae_.decode_tiled(engine, vae_.unpack(latents, out.height, out.width), out.height, out.width, tile);
    out.rgb = QImage21Vae::to_rgb8(decoded, out.height, out.width);
    engine.sync();
    out.spilled_bytes = spill_.check();
    vae_.release_work(engine);
}

QImage21Image QImage2512Pipeline::generate(Engine& engine, const QImage21Request& request) {
    if (!request.references.empty()) throw std::runtime_error("Qwen-Image-2512 solo genera desde texto: no admite fotos de referencia");
    QImage21Image out;
    loads_ = 0;
    const uint32_t multiple = uint32_t(config_.get<int64_t>("image_size_multiple", 16));
    const uint32_t standard = uint32_t(config_.get<int64_t>("image_output_resolution", 1024));
    out.width = (request.width ? request.width : standard) / multiple * multiple;
    out.height = (request.height ? request.height : standard) / multiple * multiple;
    if (!out.width || !out.height) throw std::runtime_error("imagen demasiado pequeña");
    const uint32_t gh = out.height / 16, gw = out.width / 16;
    spill_ = VramSpillWatch();
    // Los búferes del DiT de la imagen anterior se sueltan: dependen del largo del prompt.
    release_dit(engine);

    // El VAE no se puede partir más allá del trozo mínimo: si no cabe ni así, se dice ya.
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t vae_work = vae_.decode_bytes(out.height, out.width);
    {
        uint64_t droppable = 0;
        if (loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !encoder_streamed_) droppable += loader_.block_vram_bytes(BLOCK_TEXT_MODEL);
        if (loader_.is_block_loaded(BLOCK_DIFFUSION) && !dit_streamed_) droppable += loader_.block_vram_bytes(BLOCK_DIFFUSION);
        if (!vae_tile(out.height, out.width, droppable))
            require(vae_.decode_tiled_bytes(out.height, out.width, kMinVaeTile), "el VAE, aun por trozos,", droppable);
    }

    report_progress(request.progress, "encode", 0, 1);
    auto start = std::chrono::steady_clock::now();
    const uint32_t text = encode(engine, request.prompt, out);
    out.prompt_tokens = text;
    out.encode_ms = ms_since(start);

    start = std::chrono::steady_clock::now();
    const std::vector<float> latents = denoise(engine, request, text, gh, gw, vae_work, out);
    out.denoise_ms = ms_since(start);

    report_progress(request.progress, "decode", 0, 1);
    start = std::chrono::steady_clock::now();
    decode(engine, latents, out);
    out.decode_ms = ms_since(start);
    out.loads = loads_;
    return out;
}

}  // namespace helios
