#include "qimage21_pipeline.hpp"

#include "gemma4_vision_preprocess.hpp"
#include "qwen35_vision.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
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

QImage21Picture QImage21Pipeline::prepare_reference(const QImage21Picture& picture) const {
    if (!picture.width || !picture.height || picture.rgb.size() != size_t(picture.width) * picture.height * 3)
        throw std::runtime_error("foto de referencia vacía o de otro tamaño");
    QImage21Picture out;
    dimensions(uint32_t(config_.get<int64_t>("image_output_resolution", 1024)), double(picture.width) / picture.height, out.width,
               out.height);
    Gemma4RgbView view;
    view.data = picture.rgb.data();
    view.width = picture.width;
    view.height = picture.height;
    if (!resize_rgb_lanczos(view, out.width, out.height, out.rgb)) throw std::runtime_error("no puedo redimensionar la referencia");
    return out;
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

    // Los búferes del DiT de la imagen anterior se sueltan: su prefijo depende del prompt y se
    // vuelve a calcular igual, y con fotos son grandes (la caché K/V de todo el prefijo).
    release_dit(engine);

    // 1. Las referencias, por la torre de visión: sus vectores entran al prompt.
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
            Gemma4RgbView view;
            view.data = references[r].rgb.data();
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
    const uint32_t drop_tokens = uint32_t(tokenizer->encode(config_.get<std::string>("image_prompt_system", "")).size());
    if (!loader_.is_block_loaded(BLOCK_TEXT_MODEL) && !fits(loader_.block_vram_bytes(BLOCK_TEXT_MODEL))) drop(engine, BLOCK_DIFFUSION);
    ensure(engine, BLOCK_TEXT_MODEL);
    encoder_.prepare(engine, config_, uint32_t(ids.size()));
    const uint32_t prefix = encoder_.encode(engine, config_, ids, drop_tokens, {}, nullptr, images);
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
            const std::vector<float> packed = vae_.encode(engine, QImage21Vae::from_rgb8(r.rgb, r.height, r.width), r.height, r.width);
            reference_latents.insert(reference_latents.end(), packed.begin(), packed.end());
        }
        vae_.release_work(engine);
        out.reference_tokens = uint32_t(reference_latents.size() / config_.get<int64_t>("dit_in_channels", 64));
    }
    out.reference_ms += ms_since(start);

    // 2. El DiT: el prefijo una vez y los pasos sobre la imagen.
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
    const uint64_t weights = loader_.is_block_loaded(BLOCK_DIFFUSION) ? 0 : loader_.block_vram_bytes(BLOCK_DIFFUSION);
    if (!fits(weights + work)) drop(engine, BLOCK_TEXT_MODEL);
    ensure(engine, BLOCK_DIFFUSION);
    if (dit_shape_.empty()) {
        dit_.prepare(engine, config_, segments, gh, gw);
        dit_shape_ = shape;
    }
    dit_.set_prompt(engine, kContext, reference_latents);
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
