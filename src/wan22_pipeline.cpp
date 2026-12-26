#include "wan22_pipeline.hpp"

#include "host_ram.hpp"
#include "video_h264.hpp"

#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>
#include <tuple>

namespace helios {
namespace {

constexpr uint64_t kMargin = uint64_t(512) << 20;   // cuBLAS y descompresión de pesos
// Las dos mitades del VAE: nunca hacen falta a la vez.
const std::vector<std::string> kEncoder = {"vae.encoder.", "vae.quant_conv."}, kDecoder = {"vae.decoder.", "vae.post_quant_conv."};

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
uint64_t mib(uint64_t bytes) { return (bytes + (1u << 20) - 1) >> 20; }
bool fits(uint64_t bytes) { return free_vram_bytes() > bytes + kMargin; }

void require(uint64_t bytes, const char* what, uint64_t droppable = 0) {
    const uint64_t free = free_vram_bytes() + droppable;
    if (free >= bytes + kMargin) return;
    throw std::runtime_error(std::string("el vídeo no cabe en la tarjeta: ") + what + " pide " + std::to_string(mib(bytes + kMargin)) +
                             " MiB de VRAM y hay " + std::to_string(mib(free)) + " libres (otros programas ocupan " +
                             std::to_string(mib(vram_used_by_other_processes())) +
                             "). Prueba un tamaño menor, menos cuadros o cierra lo que esté usando la tarjeta.");
}

uint64_t weight_bytes(const HnfLoader& loader, const std::string& prefix) {
    uint64_t bytes = 0;
    for (const TensorEntry& t : loader.tensors()) if (t.name.compare(0, prefix.size(), prefix) == 0) bytes += t.size;
    return bytes;
}

// ¿Se pueden anclar esos bytes de RAM?
bool ram_fits(uint64_t bytes) {
    const uint64_t budget = pinned_ram_budget_bytes();
    return host_ram_fits(bytes) && (!budget || budget >= bytes + (uint64_t(256) << 20));
}

template <class F> void as_lora_error(F&& f) {
    try { f(); } catch (const std::exception& e) { throw Wan22LoraError(e.what()); }
}

}  // namespace

void Wan22Pipeline::open(Engine& engine, const std::string& path) {
    if (!loader_.open(path)) throw std::runtime_error("no abro " + path + ": " + loader_.last_error());
    config_ = loader_.config();
    if (config_.get<std::string>("video_family", "") != "wan22") throw std::runtime_error(path + " no es un HNF de Wan 2.2");
    if (!loader_.tokenizer()) throw std::runtime_error("el HNF no trae tokenizer");
    vae_.prepare(engine, config_);
}

void Wan22Pipeline::drop(Engine& engine, BlockID block) {
    if (block == BLOCK_DIFFUSION) {
        dit_.set_streamer(nullptr);
        streamer_.reset();
        loras_.unload(engine);
        loaded_.clear();
    }
    if (loader_.is_block_loaded(block) && !loader_.unload_block(block, engine))
        throw std::runtime_error(std::string("no libero ") + block_name(block) + ": " + loader_.last_error());
}

void Wan22Pipeline::release_work(Engine& engine) {
    dit_.set_streamer(nullptr);
    streamer_.reset();
    encoder_.set_streamer(nullptr);
    encoder_.release(engine);
    dit_.release(engine);
    vae_.release(engine);
    if (engine.tensors().exists(encoder_.output())) engine.tensors().remove(encoder_.output());
}

// Carga un bloque con los tensores de `ram_prefixes` en la RAM; con `only`, solo los que empiezan por alguno.
void Wan22Pipeline::load_in_ram(Engine& engine, BlockID block, const std::vector<std::string>& ram_prefixes, const std::vector<std::string>& only) {
    const auto starts = [](const TensorEntry& e, const std::vector<std::string>& prefixes) {
        return std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string& p) { return e.name.rfind(p, 0) == 0; });
    };
    if (!only.empty()) loader_.set_tensor_filter([=](const TensorEntry& e) { return starts(e, only); });
    loader_.set_host_ram_filter([=](const TensorEntry& e) { return starts(e, ram_prefixes); });
    const bool ok = loader_.load_block(block, engine);
    loader_.set_tensor_filter(nullptr);
    loader_.set_host_ram_filter(nullptr);
    if (!ok) throw std::runtime_error(std::string("no cargo ") + block_name(block) + ": " + loader_.last_error());
}

void Wan22Pipeline::encode(Engine& engine, const std::string& prompt, Wan22Video& out) {
    std::vector<int32_t> ids = loader_.tokenizer()->encode(prompt.empty() ? " " : prompt, false, true);   // con </s> detrás
    const size_t most = size_t(config_.get<int64_t>("video_prompt_max_tokens", 512));
    if (ids.size() > most) {   // como el tokenizador de la referencia: se corta y se conserva el </s>
        ids[most - 1] = ids.back();
        ids.resize(most);
    }
    out.prompt_tokens = uint32_t(ids.size());
    const uint64_t weights = loader_.block_vram_bytes(BLOCK_TEXT_MODEL);
    encoder_.prepare(engine, config_, out.prompt_tokens);
    std::unique_ptr<HostWeightStreamer> streamer;
    if (fits(weights)) {
        load_in_ram(engine, BLOCK_TEXT_MODEL, {}, {});
    } else {
        if (!ram_fits(weights)) throw std::runtime_error("el codificador de texto no cabe ni en la VRAM ni en la RAM: pide " + std::to_string(mib(weights)) + " MiB");
        load_in_ram(engine, BLOCK_TEXT_MODEL, {"text.layer"}, {});
        streamer = std::make_unique<HostWeightStreamer>(engine, Wan22TextEncoder::layer_prefixes(config_));
        encoder_.set_streamer(streamer.get());
        out.encoder_from_ram = true;
        spill_ = VramSpillWatch();   // la RAM anclada a propósito no es desbordamiento
    }
    encoder_.encode(engine, ids);
    encoder_.set_streamer(nullptr);
    streamer.reset();
    encoder_.release(engine);
    drop(engine, BLOCK_TEXT_MODEL);
}

void Wan22Pipeline::load_expert(Engine& engine, uint32_t expert, const ImageProgress& progress, Wan22Video& out) {
    const std::vector<std::string> experts = Wan22Dit::expert_prefixes(config_);
    const std::string& prefix = experts.at(expert);
    dit_.set_streamer(nullptr);
    streamer_.reset();
    uint64_t lora_bytes = 0;   // las que aún no están en la RAM
    for (uint32_t e = 0; e < experts.size(); ++e) if (!loras_.loaded(e)) lora_bytes += loras_.bytes(e);
    // Los DiT ya estaban, pero con las LoRA nuevas no cabe todo: se empieza de cero.
    if (!loaded_.empty() && lora_bytes && !ram_fits(loaded_ == "*" ? lora_bytes : loras_.bytes(expert))) {
        drop(engine, BLOCK_DIFFUSION);
        lora_bytes = 0;
        for (uint32_t e = 0; e < experts.size(); ++e) lora_bytes += loras_.bytes(e);
    }
    if (loaded_ != "*" && loaded_ != prefix) {
        report_progress(progress, "load", 0, 1);
        drop(engine, BLOCK_DIFFUSION);
        const uint64_t all = loader_.block_vram_bytes(BLOCK_DIFFUSION) - loader_.block_working_bytes(BLOCK_DIFFUSION);
        if (ram_fits(all + lora_bytes)) {
            std::vector<std::string> ram;
            for (const std::string& p : experts) ram.push_back(p + "block");
            load_in_ram(engine, BLOCK_DIFFUSION, ram, {});
            loaded_ = "*";
        } else {
            const uint64_t one = weight_bytes(loader_, prefix) + loras_.bytes(expert);
            if (!ram_fits(one))
                throw std::runtime_error(std::string("no hay RAM para el modelo de vídeo") + (loras_.empty() ? "" : " con sus LoRA") + ": pide " + std::to_string(mib(one)) +
                                         " MiB y " + std::to_string(mib(host_ram_margin())) + " de margen, y hay " +
                                         std::to_string(mib(host_ram_available())) + " disponibles");
            load_in_ram(engine, BLOCK_DIFFUSION, {prefix + "block"}, {prefix});
            loaded_ = prefix;
        }
        spill_ = VramSpillWatch();
    }
    for (uint32_t e = 0; e < experts.size(); ++e)
        if (loaded_ == "*" || e == expert) as_lora_error([&] { loras_.load(engine, e); });
    out.both_in_ram = loaded_ == "*";
    streamer_ = std::make_unique<HostWeightStreamer>(engine, Wan22Dit::block_prefixes(config_, expert));
    dit_.set_streamer(streamer_.get());
}

std::vector<float> Wan22Pipeline::encode_photo(Engine& engine, const Wan22Request& request, uint32_t t, uint32_t h, uint32_t w) {
    report_progress(request.progress, "photo", 0, t);
    drop(engine, BLOCK_AUTOENCODER);   // del vídeo anterior queda el decodificador
    load_in_ram(engine, BLOCK_AUTOENCODER, {}, kEncoder);
    require(vae_.encode_bytes(h, w), "leer la foto");
    const std::vector<float> latents = vae_.encode_photo(engine, wan22_fit_photo(request.photo, w * vae_.scale(), h * vae_.scale()), t, h, w,
                                                         [&](uint32_t done) { report_progress(request.progress, "photo", done, t); });
    vae_.release(engine);
    drop(engine, BLOCK_AUTOENCODER);
    // Delante, la máscara: 1 en el cuadro latente de la foto.
    const size_t frame = size_t(h) * w, channels = Wan22Dit::condition_channels(config_), mask = channels - latents.size() / (t * frame);
    std::vector<float> out(channels * t * frame, 0.0f);
    for (size_t c = 0; c < mask; ++c) std::fill_n(out.begin() + std::ptrdiff_t(c * t * frame), frame, 1.0f);
    std::copy(latents.begin(), latents.end(), out.begin() + std::ptrdiff_t(mask * t * frame));
    return out;
}

std::vector<float> Wan22Pipeline::denoise(Engine& engine, const Wan22Request& request, const std::vector<float>& condition, uint32_t t, uint32_t h, uint32_t w, Wan22Video& out) {
    dit_.set_loras(&loras_);
    dit_.prepare(engine, config_, t, h, w);
    std::vector<float> noise(size_t(Wan22Dit::latent_channels(config_)) * t * h * w);
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& x : noise) x = normal(rng);
    dit_.set_latents(engine, noise);
    if (!condition.empty()) dit_.set_condition(engine, condition);
    const std::vector<float> sigmas = Wan22Dit::sigmas(config_);
    out.steps = dit_.steps();
    report_progress(request.progress, "denoise", 0, out.steps);
    for (uint32_t i = 0; i < out.steps; ++i) {
        if (i == 0 || dit_.expert(i) != dit_.expert(i - 1)) {
            const auto start = Clock::now();
            load_expert(engine, dit_.expert(i), request.progress, out);
            dit_.set_prompt(engine, encoder_.output(), dit_.expert(i));
            engine.sync();
            out.load_ms += ms_since(start);
        }
        const auto start = Clock::now();
        if (request.on_block)
            dit_.run_step(engine, dit_.step(i), [&](uint32_t block) {
                if (!request.on_block(i * dit_.layers() + block, out.steps * dit_.layers())) throw ImageCancelled();
            });
        else
            dit_.run_step(engine, dit_.step(i));
        engine.execute(dit_.euler(sigmas[i + 1] - sigmas[i]));
        engine.sync();
        out.steps_ms += ms_since(start);
        out.spilled_bytes = std::max(out.spilled_bytes, spill_.check());
        report_progress(request.progress, "denoise", i + 1, out.steps);
    }
    std::vector<float> latents = dit_.latents(engine);
    dit_.set_streamer(nullptr);
    streamer_.reset();
    dit_.release(engine);
    return latents;
}

void Wan22Pipeline::decode(Engine& engine, const Wan22Request& request, const std::vector<float>& latents, uint32_t t, uint32_t h, uint32_t w,
                           Wan22Video& out) {
    // El codificador de la foto aquí no hace falta: a 1280×720 sus 102 MiB no caben en 8 GB.
    if (!loader_.is_block_loaded(BLOCK_AUTOENCODER)) load_in_ram(engine, BLOCK_AUTOENCODER, {}, kDecoder);
    if (!fits(vae_.decode_bytes(h, w))) drop(engine, BLOCK_DIFFUSION);   // lo que los DiT dejan en la VRAM
    require(vae_.decode_bytes(h, w), "pasar los latentes a imagen");
    H264Encoder video(out.width, out.height, out.fps, request.quality);
    report_progress(request.progress, "decode", 0, out.frames);
    vae_.decode(engine, latents, t, h, w, [&](uint32_t frame, const std::vector<uint8_t>& rgb) {
        video.add(rgb);
        if (request.on_frame) request.on_frame(frame, rgb);
        report_progress(request.progress, "decode", frame + 1, out.frames);
    });
    out.mp4 = mux_mp4(video.finish());
    out.spilled_bytes = std::max(out.spilled_bytes, spill_.check());
    vae_.release(engine);
}

Wan22Video Wan22Pipeline::generate(Engine& engine, const Wan22Request& request) {
    Wan22Video out;
    const auto pick = [&](uint32_t asked, const char* key) { return asked ? asked : uint32_t(config_.get<int64_t>(key, 0)); };
    const uint32_t multiple = std::max<uint32_t>(uint32_t(config_.get<int64_t>("video_size_multiple", 16)), 1), times = vae_.scale_temporal();
    if (from_photo() && request.photo.empty()) throw std::runtime_error("este modelo parte de una foto: falta");
    if (!from_photo() && !request.photo.empty()) throw std::runtime_error("este modelo solo genera desde texto: no admite fotos");
    if (from_photo()) {
        const uint64_t area = uint64_t(pick(0, "video_default_width")) * pick(0, "video_default_height");
        std::tie(out.width, out.height) = wan22_size_for(request.photo, area, multiple, request.width, request.height);
    } else {
        out.width = pick(request.width, "video_default_width");
        out.height = pick(request.height, "video_default_height");
    }
    out.width = out.width / multiple * multiple;
    out.height = out.height / multiple * multiple;
    const uint32_t frames = pick(request.frames, "video_default_frames");
    if (!out.width || !out.height || !frames) throw std::runtime_error("vídeo demasiado pequeño");
    const uint32_t t = (frames - 1) / times + 1, h = out.height / vae_.scale(), w = out.width / vae_.scale();
    out.frames = (t - 1) * times + 1;
    out.fps = uint32_t(config_.get<int64_t>("video_fps", 16));
    release_work(engine);
    // Lo que no va a caber se dice antes de empezar: el vídeo tarda minutos.
    { H264Encoder probe(out.width, out.height, out.fps, request.quality); }
    uint64_t block = 0;   // el más grande: los primeros pueden ir en un formato más fino que los demás
    for (uint32_t expert = 0; expert < Wan22Dit::expert_prefixes(config_).size(); ++expert)
        for (const std::string& prefix : Wan22Dit::block_prefixes(config_, expert)) block = std::max(block, weight_bytes(loader_, prefix));
    as_lora_error([&] { loras_.open(engine, config_, request.loras); });
    const uint64_t rows = std::max<uint64_t>(uint64_t(t) * h * w / 4, 512);   // parches de 2×2
    require(Wan22Dit::working_bytes(config_, t, h, w) + 2 * (block + loras_.largest_block_bytes()) + rows * loras_.max_rank() * 2, "el modelo de difusión");
    const auto weights = [&](const std::vector<std::string>& half) {
        uint64_t bytes = 0;
        if (!loader_.is_block_loaded(BLOCK_AUTOENCODER)) for (const std::string& p : half) bytes += weight_bytes(loader_, p);
        return bytes;
    };
    require(vae_.decode_bytes(h, w) + weights(kDecoder), "pasar los latentes a imagen");
    if (from_photo()) require(vae_.encode_bytes(h, w) + weights(kEncoder), "leer la foto");
    spill_ = VramSpillWatch();
    try {
        std::vector<float> condition;
        if (from_photo()) {
            const auto reading = Clock::now();
            condition = encode_photo(engine, request, t, h, w);
            out.photo_ms = ms_since(reading);
        }
        report_progress(request.progress, "encode", 0, 1);
        const auto start = Clock::now();
        encode(engine, request.prompt, out);
        out.encode_ms = ms_since(start);
        const std::vector<float> latents = denoise(engine, request, condition, t, h, w, out);
        const auto decoding = Clock::now();
        decode(engine, request, latents, t, h, w, out);
        out.decode_ms = ms_since(decoding);
    } catch (...) {   // cancelado o sin memoria: que el siguiente vídeo empiece limpio
        engine.sync();
        release_work(engine);
        throw;
    }
    release_work(engine);
    return out;
}

}  // namespace helios
