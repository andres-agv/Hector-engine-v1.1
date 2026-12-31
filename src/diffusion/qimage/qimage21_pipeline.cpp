#include "qimage21_pipeline.hpp"

#include "gemma4_vision_preprocess.hpp"
#include "qwen35_vision.hpp"
#include "vram_budget.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

namespace helios {

// Alfa que se redondea al extremo al sacar la imagen (ver generate).
constexpr uint8_t kAlphaEmpty = 3, kAlphaFull = 252;
namespace {

constexpr const char* kContext = "_q21p.ctx";
constexpr uint64_t kMargin = uint64_t(512) << 20;   // cuBLAS, descompresión de pesos y atención
// Lo que ocupan de más sobre lo que declara el HNF (medido el 2026-12-06 en una RTX 5070 Laptop:
// el codificador 4,7 GB frente a 4,3 declarados, el DiT 4,3 frente a 4,1).
constexpr uint64_t kEncoderExtra = uint64_t(512) << 20;
constexpr uint64_t kDitExtra = uint64_t(256) << 20;

// El trozo más pequeño del VAE, en latentes (256 píxeles): por debajo, las costuras se notan.
constexpr uint32_t kMinVaeTile = 16;

uint64_t mib(uint64_t bytes) { return (bytes + (1u << 20) - 1) >> 20; }

// Si no cabe ni turnando las piezas, mejor decirlo que dejar que Windows ponga la VRAM que falta
// en la RAM del sistema (cada imagen tardaría diez minutos).
// `droppable`: VRAM propia que se soltaría antes de llegar ahí.
void require(uint64_t bytes, const char* what, uint64_t droppable = 0) {
    const uint64_t free = free_vram_bytes() + droppable;
    if (free >= bytes + kMargin) return;
    throw std::runtime_error(std::string("hex-image no cabe en la tarjeta: ") + what + " pide " + std::to_string(mib(bytes + kMargin)) +
                             " MiB de VRAM y hay " + std::to_string(mib(free)) + " libres (otros programas ocupan " +
                             std::to_string(mib(vram_used_by_other_processes())) +
                             "). Prueba un tamaño menor o cierra lo que esté usando la tarjeta.");
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Con la VRAM libre de verdad: la de otros procesos no la ve cudaMemGetInfo en Windows.
bool fits(uint64_t bytes) { return free_vram_bytes() > bytes + kMargin; }

// HELIOS_FLUX_TRAZA=1: VRAM libre en cada fase, para comparar con lo estimado.
void traza(const char* fase, uint64_t estimado = 0) {
    static const bool on = std::getenv("HELIOS_FLUX_TRAZA") != nullptr;
    if (!on) return;
    cudaDeviceSynchronize();
    std::fprintf(stderr, "[TRAZA] %-28s libre %6llu MiB  estimado %6llu MiB\n", fase,
                 (unsigned long long)(free_vram_bytes() >> 20), (unsigned long long)(estimado >> 20));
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
    if (block == BLOCK_DIFFUSION) dit_streamed_ = false;
    if (block == BLOCK_TEXT_MODEL) encoder_streamed_ = false;
}

void QImage21Pipeline::load_in_ram(Engine& engine, BlockID block, const std::string& prefix) {
    const uint64_t weights = loader_.block_vram_bytes(block) - loader_.block_working_bytes(block);
    const uint64_t budget = pinned_ram_budget_bytes();
    if (budget && budget < weights + (uint64_t(256) << 20))
        throw std::runtime_error(std::string("hex-image no cabe: ") + block_name(block) + " no cabe en la VRAM y para tenerlo en RAM hacen falta " +
                                 std::to_string(mib(weights)) + " MiB de RAM anclada, pero Windows solo deja " +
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

void QImage21Pipeline::release_dit(Engine& engine) {
    // Las ranuras del streamer también son VRAM: se rehacen al volver al DiT.
    dit_.set_streamer(nullptr);
    streamer_.reset();
    if (dit_shape_.empty()) return;
    dit_.release(engine);
    dit_shape_.clear();
}

uint32_t QImage21Pipeline::vae_tile(uint32_t height, uint32_t width, uint64_t droppable) {
    const uint32_t full = std::max(height, width) / vae_.scale();
    const uint64_t free = free_vram_bytes() + droppable;
    for (uint32_t t = full;; t -= 8) {
        if (vae_.decode_tiled_bytes(height, width, t) + kMargin <= free) return t;
        if (t < kMinVaeTile + 8) return 0;
    }
}

// El DiT entero si cabe junto al VAE de después; si no, con los bloques en RAM anclada. Turnarlo
// con el VAE costaría recargarlo del disco en cada imagen (3,7 s); por fases, la copia se esconde
// tras el cálculo (medido: 11 s por imagen por fases frente a 19 turnando).
void QImage21Pipeline::load_dit(Engine& engine, uint64_t work, uint64_t vae_work) {
    const bool loaded = loader_.is_block_loaded(BLOCK_DIFFUSION);
    const uint64_t weights = loaded ? 0 : loader_.block_vram_bytes(BLOCK_DIFFUSION) + kDitExtra;
    traza("antes del DiT", weights + work);
    // Un codificador con las capas en RAM apenas ocupa VRAM: soltarlo no da sitio y recargarlo cuesta 4 s.
    if (!fits(weights + work) && !encoder_streamed_) drop(engine, BLOCK_TEXT_MODEL);
    traza("tras decidir");
    const char* force = std::getenv("HELIOS_QIMAGE_DIT_RAM");   // pruebas: 1 = por bloques aunque quepa
    if (!loaded && (!fits(weights + work + vae_work) || (force && *force == '1'))) {
        load_in_ram(engine, BLOCK_DIFFUSION, "dit.block");
        dit_streamed_ = true;
    }
    ensure(engine, BLOCK_DIFFUSION);
    traza("DiT cargado", weights);
    if (dit_streamed_ && !streamer_) {
        streamer_ = std::make_unique<HostWeightStreamer>(engine, QImage21Dit::block_prefixes(config_));
        require(streamer_->vram_bytes() + work, "el DiT por bloques desde la RAM");
        dit_.set_streamer(streamer_.get());
    }
}

std::string QImage21Pipeline::templated(const std::string& prompt, size_t images) const {
    std::string tpl = config_.get<std::string>(images ? "image_prompt_ti2i" : "image_prompt_t2i", "");
    if (images > 1) {
        // Una marca por foto: «<imageN><|vision_start|><|image_pad|><|vision_end|>» separadas por espacios.
        const std::string mark = "<image1><|vision_start|><|image_pad|><|vision_end|>";
        const size_t at = tpl.find(mark);
        if (at == std::string::npos) throw std::runtime_error("la plantilla de edición no trae la marca de la imagen");
        std::string marks = mark;
        for (size_t i = 2; i <= images; ++i) marks += " <image" + std::to_string(i) + "><|vision_start|><|image_pad|><|vision_end|>";
        tpl.replace(at, mark.size(), marks);
    }
    const size_t at = tpl.find("{}");
    if (at == std::string::npos) throw std::runtime_error("el HNF no trae la plantilla del prompt");
    // Sin texto, el codificador no tiene nada que leer: un espacio, como el pipeline.
    return tpl.replace(at, 2, prompt.empty() ? " " : prompt);
}

void QImage21Pipeline::dimensions(uint32_t resolution, double aspect, uint32_t& width, uint32_t& height) {
    const double area = double(resolution) * resolution;
    const double w = std::sqrt(area * aspect), h = w / aspect;
    width = uint32_t(std::nearbyint(w / 32.0)) * 32;     // nearbyint: al par, como round de Python
    height = uint32_t(std::nearbyint(h / 32.0)) * 32;
    if (!width || !height) throw std::runtime_error("referencia demasiado alargada");
}

namespace {

// a·b/255 con el redondeo de Pillow (MULDIV255).
inline uint8_t mul_div255(uint32_t a, uint32_t b) {
    const uint32_t t = a * b + 128;
    return uint8_t(((t >> 8) + t) >> 8);
}

std::vector<uint8_t> resize_lanczos(const std::vector<uint8_t>& rgb, uint32_t width, uint32_t height, uint32_t to_w, uint32_t to_h) {
    Gemma4RgbView view;
    view.data = rgb.data();
    view.width = width;
    view.height = height;
    std::vector<uint8_t> out;
    if (!resize_rgb_lanczos(view, to_w, to_h, out)) throw std::runtime_error("no puedo redimensionar la referencia");
    return out;
}

}  // namespace

QImage21Picture QImage21Pipeline::prepare_reference(const QImage21Picture& picture) const {
    const size_t pixels = size_t(picture.width) * picture.height;
    if (!picture.width || !picture.height || picture.rgb.size() != pixels * 3 || (!picture.alpha.empty() && picture.alpha.size() != pixels))
        throw std::runtime_error("foto de referencia vacía o de otro tamaño");
    QImage21Picture out;
    dimensions(uint32_t(config_.get<int64_t>("image_output_resolution", 1024)), double(picture.width) / picture.height, out.width,
               out.height);
    const bool opaque = std::all_of(picture.alpha.begin(), picture.alpha.end(), [](uint8_t a) { return a == 255; });
    if (opaque || (out.width == picture.width && out.height == picture.height)) {
        // Pillow devuelve una copia si el tamaño no cambia, y sin alfa no hay nada que premultiplicar.
        out.rgb = resize_lanczos(picture.rgb, picture.width, picture.height, out.width, out.height);
        if (!opaque) out.alpha = picture.alpha;
        return out;
    }
    // Pillow redimensiona RGBA en premultiplicado (RGBa): cada canal por su alfa, el mismo filtro a los
    // cuatro y vuelta, con la división truncada.
    std::vector<uint8_t> premultiplied(pixels * 3), alpha3(pixels * 3);
    for (size_t p = 0; p < pixels; ++p) {
        const uint8_t a = picture.alpha[p];
        for (int c = 0; c < 3; ++c) {
            premultiplied[3 * p + c] = mul_div255(picture.rgb[3 * p + c], a);
            alpha3[3 * p + c] = a;
        }
    }
    const std::vector<uint8_t> color = resize_lanczos(premultiplied, picture.width, picture.height, out.width, out.height);
    const std::vector<uint8_t> alpha = resize_lanczos(alpha3, picture.width, picture.height, out.width, out.height);
    const size_t n = size_t(out.width) * out.height;
    out.rgb.resize(n * 3);
    out.alpha.resize(n);
    for (size_t p = 0; p < n; ++p) {
        const uint32_t a = alpha[3 * p];
        out.alpha[p] = uint8_t(a);
        for (int c = 0; c < 3; ++c) {
            const uint32_t v = color[3 * p + c];
            out.rgb[3 * p + c] = a == 0 || a == 255 ? uint8_t(v) : uint8_t(std::min<uint32_t>(255, 255 * v / a));
        }
    }
    return out;
}

std::vector<uint8_t> QImage21Pipeline::over_white(const QImage21Picture& picture) {
    if (picture.alpha.empty()) return picture.rgb;
    std::vector<uint8_t> rgb(picture.rgb.size());
    for (size_t p = 0; p < picture.alpha.size(); ++p) {
        const uint32_t a = picture.alpha[p];
        for (int c = 0; c < 3; ++c) {
            // Image.paste con máscara: BLEND de Pillow sobre el blanco.
            const uint32_t t = picture.rgb[3 * p + c] * a + 255 * (255 - a) + 128;
            rgb[3 * p + c] = uint8_t(((t >> 8) + t) >> 8);
        }
    }
    return rgb;
}

QImage21Image QImage21Pipeline::generate(Engine& engine, const QImage21Request& request) {
    QImage21Image out;
    loads_ = 0;
    const uint32_t multiple = uint32_t(config_.get<int64_t>("image_size_multiple", 32));
    const uint32_t standard = uint32_t(config_.get<int64_t>("image_output_resolution", 1024));
    std::vector<QImage21Picture> references;
    for (const QImage21Picture& picture : request.references) references.push_back(prepare_reference(picture));
    uint32_t default_w = standard, default_h = standard;
    if (!request.references.empty()) {
        const QImage21Picture& last = request.references.back();
        dimensions(standard, double(last.width) / last.height, default_w, default_h);
    }
    out.width = (request.width ? request.width : default_w) / multiple * multiple;
    out.height = (request.height ? request.height : default_h) / multiple * multiple;
    if (!out.width || !out.height) throw std::runtime_error("imagen demasiado pequeña");
    const uint32_t gh = out.height / 16, gw = out.width / 16;

    // Lo que el proceso tenga ya en memoria compartida (RAM anclada a propósito) no cuenta.
    VramSpillWatch spill;
    // Los búferes del DiT de la imagen anterior se sueltan: su prefijo depende del prompt y se
    // vuelve a calcular igual, y con fotos son grandes (la caché K/V de todo el prefijo).
    release_dit(engine);

    // El VAE no se puede partir: si a este tamaño no cabe ni soltando lo demás, se dice ya.
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t vae_work = vae_.decode_bytes(out.height, out.width);
    {
        uint64_t droppable = 0;
        if (loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !encoder_streamed_) droppable += loader_.block_vram_bytes(BLOCK_TEXT_MODEL);
        if (loader_.is_block_loaded(BLOCK_DIFFUSION) && !dit_streamed_) droppable += loader_.block_vram_bytes(BLOCK_DIFFUSION);
        // El VAE va por trozos si entero no cabe: solo se niega si ni el trozo más pequeño cabe.
        if (!vae_tile(out.height, out.width, droppable))
            require(vae_.decode_tiled_bytes(out.height, out.width, kMinVaeTile), "el VAE, aun por trozos,", droppable);
    }

    // 1. Las referencias, por la torre de visión: sus vectores entran al prompt.
    report_progress(request.progress, "encode", 0, 1);
    auto start = std::chrono::steady_clock::now();
    Qwen35VisionConfig vision;
    std::vector<QImage21PromptImage> images;
    half* vision_out = nullptr;
    if (!references.empty()) {
        if (!vision.read(config_)) throw std::runtime_error("el HNF no trae la torre de visión");
        Qwen35VisionRunner runner(loader_, vision);
        const size_t most = size_t(vision.max_tokens()) * vision.out_hidden, per = most * (1 + vision.deepstack.size());
        if (cudaMalloc(&vision_out, per * references.size() * 2) != cudaSuccess) throw std::runtime_error("sin memoria para la torre");
        for (size_t r = 0; r < references.size(); ++r) {
            half* base = vision_out + r * per;
            std::vector<half*> stacks;
            for (size_t j = 0; j < vision.deepstack.size(); ++j) stacks.push_back(base + (j + 1) * most);
            const std::vector<uint8_t> flat = over_white(references[r]);
            Gemma4RgbView view;
            view.data = flat.data();
            view.width = references[r].width;
            view.height = references[r].height;
            Qwen35ImageGrid grid;
            std::string why;
            if (!runner.run(view, base, grid, engine.config().stream, &why, stacks)) throw std::runtime_error("la torre de visión: " + why);
            QImage21PromptImage image;
            image.rows = grid.rows;
            image.columns = grid.columns;
            image.embeds = base;
            for (half* d : stacks) image.deepstack.push_back(d);
            images.push_back(image);
        }
    }
    out.reference_ms = ms_since(start);

    // 2. El prompt, con cada <|image_pad|> repetido tantas veces como vectores da su foto. El
    // contexto se copia aparte: el codificador puede tener que irse.
    start = std::chrono::steady_clock::now();
    const HTFTokenizer* tokenizer = loader_.tokenizer();
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    std::vector<int32_t> ids;
    {
        const std::vector<int32_t> raw = tokenizer->encode(templated(request.prompt, references.size()));
        size_t next = 0;
        for (int32_t id : raw) {
            if (!images.empty() && id == vision.image_token) {
                if (next >= images.size()) throw std::runtime_error("el prompt trae más marcas de imagen que fotos");
                images[next].start = uint32_t(ids.size());
                ids.insert(ids.end(), images[next].rows * images[next].columns, id);
                ++next;
            } else {
                ids.push_back(id);
            }
        }
        if (next != images.size()) throw std::runtime_error("el prompt trae menos marcas de imagen que fotos");
    }
    const uint64_t encoder_bytes = loader_.block_vram_bytes(BLOCK_TEXT_MODEL) + kEncoderExtra;
    traza("inicio, codificador", encoder_bytes);
    const uint32_t drop_tokens = uint32_t(tokenizer->encode(config_.get<std::string>("image_prompt_system", "")).size());
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL)) {
        // Entero solo si cabe junto al DiT: turnarlos cuesta recargar los dos del disco en cada
        // imagen (7,5 s); por capas desde la RAM, el prompt se codifica en 0,2 s.
        const uint64_t dit_room = loader_.is_block_loaded(BLOCK_DIFFUSION) || dit_streamed_ ? 0
            : loader_.block_vram_bytes(BLOCK_DIFFUSION) + kDitExtra;
        const char* force = std::getenv("HELIOS_QIMAGE_ENCODER_RAM");   // pruebas: 1 = por capas aunque quepa
        if (!fits(encoder_bytes + dit_room) || (force && *force == '1')) {
            load_in_ram(engine, BLOCK_TEXT_MODEL, "text.layer");
            encoder_streamed_ = true;
            spill = VramSpillWatch();   // la RAM anclada a propósito no es desbordamiento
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
    traza("codificador listo");
    const uint32_t prefix = encoder_.encode(engine, config_, ids, drop_tokens, {}, nullptr, images);
    encoder_.set_streamer(nullptr);
    encoder_streamer_.reset();
    if (vision_out) cudaFree(vision_out);
    out.prompt_tokens = prefix;
    // Los tramos del prefijo del DiT: texto y, en cada foto, su rejilla de latentes (2×2 por puesto).
    std::vector<QImage21Segment> segments;
    {
        uint32_t at = drop_tokens;
        for (const QImage21PromptImage& image : images) {
            if (image.start < at) throw std::runtime_error("una foto dentro del system");
            if (image.start > at) { QImage21Segment text; text.rows = image.start - at; segments.push_back(text); }
            QImage21Segment photo;
            photo.image = true;
            photo.grid_h = 2 * image.rows;
            photo.grid_w = 2 * image.columns;
            segments.push_back(photo);
            at = image.start + image.rows * image.columns;
        }
        if (uint32_t(ids.size()) > at) { QImage21Segment text; text.rows = uint32_t(ids.size()) - at; segments.push_back(text); }
    }
    if (engine.tensors().exists(kContext)) engine.tensors().remove(kContext);
    engine.tensors().allocate_and_register(kContext, {prefix, encoder_.hidden()}, dtype::FP16());
    if (cudaMemcpy(engine.tensors().get(kContext)->ptr, engine.tensors().get(encoder_.output())->ptr, size_t(prefix) * encoder_.hidden() * 2,
                   cudaMemcpyDeviceToDevice) != cudaSuccess)
        throw std::runtime_error("no copio el contexto del prompt");
    traza("prompt codificado");
    encoder_.release(engine);
    out.encode_ms = ms_since(start);

    // 3. Las referencias, por el codificador del VAE: sus latentes entran al prefijo del DiT.
    start = std::chrono::steady_clock::now();
    std::vector<float> reference_latents;
    if (!references.empty()) {
        ensure(engine, BLOCK_AUTOENCODER);
        if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
        for (const QImage21Picture& r : references) {
            // El codificador de texto ya ha hecho su parte en esta imagen: es lo primero que se va.
            const uint64_t need = vae_.encode_bytes(r.height, r.width);
            if (!fits(need)) drop(engine, BLOCK_TEXT_MODEL);
            if (!fits(need)) drop(engine, BLOCK_DIFFUSION);
            require(need, "el VAE con esta foto de referencia");
            const std::vector<float> packed = vae_.encode(engine, QImage21Vae::from_rgb8(r.rgb, r.height, r.width, r.alpha), r.height, r.width);
            reference_latents.insert(reference_latents.end(), packed.begin(), packed.end());
        }
        vae_.release_work(engine);
        out.reference_tokens = uint32_t(reference_latents.size() / config_.get<int64_t>("dit_in_channels", 64));
    }
    out.reference_ms += ms_since(start);

    // 4. El DiT: el prefijo una vez y los pasos sobre la imagen.
    start = std::chrono::steady_clock::now();
    // La forma del DiT: los tramos del prefijo y la rejilla de la imagen.
    std::vector<uint32_t> shape = {gh, gw};
    uint32_t dit_prefix = 0;
    for (const QImage21Segment& segment : segments) {
        shape.insert(shape.end(), {segment.image ? 1u : 0u, segment.rows, segment.grid_h, segment.grid_w});
        dit_prefix += segment.dit_rows();
    }
    if (dit_shape_ != shape) release_dit(engine);
    const uint64_t work = dit_shape_.empty() ? QImage21Dit::working_bytes(config_, dit_prefix, gh, gw) : 0;
    const bool dit_was_loaded = loader_.is_block_loaded(BLOCK_DIFFUSION);
    load_dit(engine, work, vae_work);
    // La RAM anclada de los bloques es memoria compartida a propósito: se empieza a vigilar desde aquí.
    if (!dit_was_loaded && dit_streamed_) spill = VramSpillWatch();
    out.dit_from_ram = dit_streamed_;
    if (dit_shape_.empty()) {
        dit_.prepare(engine, config_, segments, gh, gw);
        dit_shape_ = shape;
    }
    traza("DiT preparado", work);
    dit_.set_prompt(engine, kContext, reference_latents);
    traza("prefijo pasado");
    std::vector<float> noise(size_t(dit_.image_tokens()) * dit_.in_channels());
    std::mt19937_64 rng(request.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& x : noise) x = normal(rng);
    dit_.set_latents(engine, noise);
    const std::vector<float> sigmas = QImage21Dit::sigmas(config_);
    out.steps = uint32_t(sigmas.size() - 1);
    report_progress(request.progress, "denoise", 0, out.steps);
    engine.sync();
    const auto steps_start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < out.steps; ++i) {
        dit_.run_step(engine, dit_.step(engine, sigmas[i]));
        engine.execute(dit_.euler(sigmas[i + 1] - sigmas[i]));
        if (i == 0) {
            engine.sync();
            out.spilled_bytes = spill.check();
        }
        if (request.progress) {
            engine.sync();   // el paso hecho de verdad, no solo encolado
            report_progress(request.progress, "denoise", i + 1, out.steps);
        }
    }
    const std::vector<float> latents = dit_.latents(engine);
    out.steps_ms = ms_since(steps_start);
    out.denoise_ms = ms_since(start);

    // 5. El VAE. Si no cabe: los búferes del DiT, el codificador y por último el DiT.
    report_progress(request.progress, "decode", 0, 1);
    start = std::chrono::steady_clock::now();
    ensure(engine, BLOCK_AUTOENCODER);
    if (!vae_ready_) { vae_.prepare(engine, config_); vae_ready_ = true; }
    const uint64_t need = vae_.decode_bytes(out.height, out.width);
    traza("antes del VAE", need);
    if (!fits(need)) release_dit(engine);
    // Lo que está entero en la VRAM primero; lo que va por fases desde la RAM apenas ocupa y
    // recargarlo del disco cuesta segundos, así que solo si aún falta.
    if (!fits(need) && !encoder_streamed_) drop(engine, BLOCK_TEXT_MODEL);
    if (!fits(need) && !dit_streamed_) drop(engine, BLOCK_DIFFUSION);
    // Si aún no cabe entero, por trozos antes que soltar lo que va por fases (recargarlo cuesta
    // segundos); y si ni así, se suelta todo.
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
    // Pruebas: HELIOS_QIMAGE_VAE_TILE=N fuerza trozos de N latentes (16 px cada uno).
    if (const char* forced = std::getenv("HELIOS_QIMAGE_VAE_TILE"); forced && std::atoi(forced) > 0)
        tile = std::min<uint32_t>(tile, uint32_t(std::atoi(forced)));
    if (tile < full) out.vae_tile = tile * vae_.scale();
    traza("VAE", vae_.decode_tiled_bytes(out.height, out.width, tile));
    const std::vector<float> decoded = vae_.decode_tiled(engine, vae_.unpack(latents, out.height, out.width), out.height, out.width, tile);
    out.rgb = QImage21Vae::to_rgb8(decoded, out.height, out.width);
    out.alpha = QImage21Vae::to_alpha8(decoded, out.height, out.width);
    // El VAE no llega a los extremos: el fondo transparente sale a 1 y lo opaco entre 252 y 254
    // (diffusers da lo mismo). Se redondean a 0 y 255, que es lo que mira quien recorta un fondo o
    // comprueba si un píxel está vacío; la diferencia (menos de un 1,2 % de opacidad) no se ve.
    for (uint8_t& a : out.alpha) a = a <= kAlphaEmpty ? 0 : a >= kAlphaFull ? 255 : a;
    // Transparente: más que algún píxel suelto por debajo de lo opaco.
    out.transparent = size_t(std::count_if(out.alpha.begin(), out.alpha.end(), [](uint8_t a) { return a < 250; })) * 1000 > out.alpha.size();
    engine.sync();
    out.spilled_bytes = spill.check();
    vae_.release_work(engine);
    out.decode_ms = ms_since(start);
    out.loads = loads_;
    return out;
}

}  // namespace helios
