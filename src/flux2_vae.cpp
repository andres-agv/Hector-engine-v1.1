#include "flux2_vae.hpp"

#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr float kEps = 1e-6f;          // GroupNorm de los resnets y de la atención del VAE
constexpr int kChunks = 64;            // trozos por grupo al sumar el GroupNorm
constexpr size_t kWorkspaceBytes = size_t(128) << 20;   // el im2col, por franjas
constexpr size_t kWeightBytes = size_t(16) << 20;       // de sobra para los pesos FP32 de una convolución

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("VAE FLUX.2: ") + where + ": " + cudaGetErrorString(error));
}

std::vector<uint32_t> listed(const std::string& text) {
    std::vector<uint32_t> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(uint32_t(std::stoul(item)));
    return values;
}

}  // namespace

const half* Flux2Vae::f16(const std::string& name) const {
    TensorInfo* t = engine_->tensors().get(name);
    if (!t || t->dtype != dtype::FP16()) throw std::runtime_error("VAE FLUX.2: falta " + name + " en FP16");
    return static_cast<const half*>(t->ptr);
}

void Flux2Vae::prepare(Engine& engine, const ModelConfig& config) {
    engine_ = &engine;
    stream_ = engine.config().stream;
    if (config.get<std::string>("image_family", "") != "flux2") throw std::runtime_error("el HNF no es de FLUX.2");
    latent_channels_ = uint32_t(config.get<int64_t>("vae_latent_channels", 0));
    groups_ = uint32_t(config.get<int64_t>("vae_norm_groups", 0));
    layers_ = uint32_t(config.get<int64_t>("vae_layers_per_block", 0));
    patch_ = uint32_t(config.get<int64_t>("vae_patch", 0));
    scale_ = uint32_t(config.get<int64_t>("vae_scale", 0));
    blocks_ = listed(config.get<std::string>("vae_block_channels", ""));
    const double bn_eps = config.get<double>("vae_batch_norm_eps", 0.0);
    if (!latent_channels_ || !groups_ || !layers_ || patch_ != 2 || blocks_.empty() || scale_ != (1u << (blocks_.size() - 1)) ||
        !config.get<bool>("vae_mid_attention", false))
        throw std::runtime_error("la configuración del VAE de FLUX.2 no es la que se conoce");

    // Las estadísticas de la normalización por lotes de los latentes, en el host.
    const auto download = [&](const std::string& name) {
        TensorInfo* t = engine.tensors().get(name);
        if (!t) throw std::runtime_error("VAE FLUX.2: falta " + name);
        std::vector<half> raw(t->numel());
        need(cudaMemcpy(raw.data(), t->ptr, raw.size() * 2, cudaMemcpyDeviceToHost), "bn");
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) out[i] = __half2float(raw[i]);
        return out;
    };
    bn_mean_ = download("vae.bn.running_mean");
    bn_std_ = download("vae.bn.running_var");
    for (float& v : bn_std_) v = float(std::sqrt(double(v) + bn_eps));
    if (bn_mean_.size() != size_t(latent_channels_) * patch_ * patch_) throw std::runtime_error("bn del VAE de otro tamaño");
}

void Flux2Vae::ensure_work(Engine& engine, size_t arena_floats) {
    if (arena_floats > arena_floats_) {
        if (arena_) engine.tensors().remove("_vae.arena");
        arena_ = nullptr;
        arena_floats_ = 0;
        engine.tensors().allocate_and_register("_vae.arena", {uint32_t(arena_floats)}, dtype::FP32());
        arena_ = static_cast<float*>(engine.tensors().get("_vae.arena")->ptr);
        arena_floats_ = arena_floats;
    }
    if (!workspace_) {
        engine.tensors().allocate_and_register("_vae.workspace", {uint32_t(kWorkspaceBytes / 4)}, dtype::FP32());
        workspace_ = engine.tensors().get("_vae.workspace")->ptr;
        engine.tensors().allocate_and_register("_vae.partial", {uint32_t(4 * groups_ * (kChunks + 1))}, dtype::FP32());
        partial_ = static_cast<double*>(engine.tensors().get("_vae.partial")->ptr);
        engine.tensors().allocate_and_register("_vae.affine", {2 * blocks_.back() * 2}, dtype::FP32());
        affine_ = static_cast<float*>(engine.tensors().get("_vae.affine")->ptr);
        // Los pesos de la convolución en curso, en FP32 (la mayor: 512 → 512, 3×3).
        weight_floats_ = 0;
        for (const std::string& name : engine.tensors().names())
            if (name.rfind("vae.", 0) == 0) weight_floats_ = std::max(weight_floats_, engine.tensors().get(name)->numel());
        engine.tensors().allocate_and_register("_vae.weight32", {uint32_t(weight_floats_)}, dtype::FP32());
        weight32_ = static_cast<float*>(engine.tensors().get("_vae.weight32")->ptr);
    }
}

void Flux2Vae::release_work(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_vae.", 0) == 0) engine.tensors().remove(name);
    }
    arena_ = nullptr;
    arena_floats_ = 0;
    workspace_ = nullptr;
    weight32_ = nullptr;
    partial_ = nullptr;
    affine_ = nullptr;
}

Flux2Vae::Act Flux2Vae::place(bool top, size_t offset, size_t floats) const {
    Act a;
    a.floats = floats;
    a.top = top;
    if (!dry_) {
        if (offset + floats > arena_floats_) throw std::runtime_error("VAE FLUX.2: el arena se queda corto");
        a.ptr = top ? arena_ + (arena_floats_ - offset - floats) : arena_ + offset;
    }
    return a;
}

void Flux2Vae::live(size_t floats) { peak_ = std::max(peak_, floats); }

void Flux2Vae::conv(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w,
                    int kernel, int mode, bool accumulate, const std::string& norm, bool silu) {
    if (dry_) return;
    kernels::VaeConvNorm n;
    if (!norm.empty()) {
        n.stats = kernels::launch_vae_group_stats(x.ptr, in_channels, size_t(h) * w, int(groups_), kEps, partial_, kChunks, stream_);
        n.gamma = f16(norm + ".weight");
        n.beta = f16(norm + ".bias");
        n.channels_per_group = in_channels / int(groups_);
        n.affine = affine_;
        n.silu = silu;
    }
    kernels::launch_vae_conv(x.ptr, f16(prefix + ".weight"), f16(prefix + ".bias"), out.ptr, in_channels, out_channels, h, w, kernel,
                             mode, accumulate, workspace_, kWorkspaceBytes, weight32_, stream_, norm.empty() ? nullptr : &n);
}

// ResnetBlock2D: GN + SiLU, conv 3×3, GN + SiLU, conv 3×3, más el atajo (1×1 si cambian los
// canales). Las normas van dentro de las convoluciones.
Flux2Vae::Act Flux2Vae::resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w) {
    const size_t hw = size_t(h) * w, out_floats = size_t(out_channels) * hw;
    if (in_channels != out_channels) {
        if (out_channels < in_channels) {
            // Menos canales: el atajo escribe encima de la entrada ya usada, pegado a su extremo
            // del arena; el pico es la entrada más una salida.
            const Act t = place(!x.top, 0, out_floats);
            Act y = x;
            y.floats = out_floats;
            if (!dry_ && x.top) y.ptr = x.ptr + (x.floats - out_floats);
            live(x.floats + out_floats);
            conv(x, t, prefix + ".conv1", in_channels, out_channels, h, w, 3, 0, false, prefix + ".norm1", true);
            if (!dry_)
                kernels::launch_vae_conv1x1_over(x.ptr, f16(prefix + ".conv_shortcut.weight"), f16(prefix + ".conv_shortcut.bias"), y.ptr,
                                                 in_channels, out_channels, hw, workspace_, kWorkspaceBytes, weight32_, stream_);
            conv(t, y, prefix + ".conv2", out_channels, out_channels, h, w, 3, 0, true, prefix + ".norm2", true);
            return y;
        }
        const Act y = place(!x.top, 0, out_floats), t = place(!x.top, out_floats, out_floats);
        live(x.floats + 2 * out_floats);
        conv(x, y, prefix + ".conv_shortcut", in_channels, out_channels, h, w, 1, 0, false);
        conv(x, t, prefix + ".conv1", in_channels, out_channels, h, w, 3, 0, false, prefix + ".norm1", true);
        conv(t, y, prefix + ".conv2", out_channels, out_channels, h, w, 3, 0, true, prefix + ".norm2", true);
        return y;
    }
    const Act t = place(!x.top, 0, out_floats);
    live(x.floats + out_floats);
    conv(x, t, prefix + ".conv1", in_channels, out_channels, h, w, 3, 0, false, prefix + ".norm1", true);
    conv(t, x, prefix + ".conv2", out_channels, out_channels, h, w, 3, 0, true, prefix + ".norm2", true);
    return x;
}

// Atención de una cabeza sobre los píxeles: GN, q/k/v lineales, atención, salida + residuo.
Flux2Vae::Act Flux2Vae::attention(const Act& x, const std::string& a, int channels, int h, int w) {
    const size_t P = size_t(h) * w, floats = size_t(channels) * P, token_floats = (floats + 1) / 2;
    const Act t = place(!x.top, 0, floats), y = place(!x.top, floats, floats);
    Act tokens[4];
    for (int i = 0; i < 4; ++i) tokens[i] = place(!x.top, 2 * floats + i * token_floats, token_floats);
    live(3 * floats + 4 * token_floats);
    if (dry_) return x;
    const auto tok = [&](int i) { return reinterpret_cast<half*>(tokens[i].ptr); };
    kernels::launch_vae_group_norm(x.ptr, t.ptr, channels, P, int(groups_), f16(a + ".group_norm.weight"), f16(a + ".group_norm.bias"),
                                   kEps, false, partial_, kChunks, stream_);
    const char* parts[3] = {".to_q", ".to_k", ".to_v"};
    for (int i = 0; i < 3; ++i) {
        conv(t, y, a + parts[i], channels, channels, h, w, 1, 0, false);
        kernels::launch_vae_to_tokens(y.ptr, tok(i), channels, P, stream_);
    }
    if (!kernels::launch_attention_prefill_gemm_fp16(tok(0), tok(1), tok(2), tok(3), int(P), 0, 1, 1, channels, int(P),
                                                     1.0f / std::sqrt(float(channels)), 0, stream_, int(P), 0, int(P)))
        throw std::runtime_error("VAE FLUX.2: la atención del bloque medio");
    kernels::launch_vae_from_tokens(tok(3), y.ptr, channels, P, stream_);
    conv(y, x, a + ".to_out", channels, channels, h, w, 1, 0, true);
    return x;
}

Flux2Vae::Act Flux2Vae::run_decoder(const std::vector<float>* latents, uint32_t height, uint32_t width) {
    int h = int(height / scale_), w = int(width / scale_);
    const int C = int(latent_channels_), top = int(blocks_.back());
    Act x = place(false, 0, size_t(C) * h * w);
    live(x.floats);
    if (!dry_) need(cudaMemcpyAsync(x.ptr, latents->data(), x.floats * 4, cudaMemcpyHostToDevice, stream_), "subir latentes");
    Act y = place(true, 0, x.floats);
    live(x.floats + y.floats);
    conv(x, y, "vae.post_quant_conv", C, C, h, w, 1, 0, false);
    x = y;
    y = place(!x.top, 0, size_t(top) * h * w);
    live(x.floats + y.floats);
    conv(x, y, "vae.decoder.conv_in", C, top, h, w, 3, 0, false);
    x = y;

    x = resnet(x, "vae.decoder.mid_block.resnets.0", top, top, h, w);
    x = attention(x, "vae.decoder.mid_block.attentions.0", top, h, w);
    x = resnet(x, "vae.decoder.mid_block.resnets.1", top, top, h, w);

    int in_channels = top;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const int out_channels = int(blocks_[blocks_.size() - 1 - i]);
        const std::string up = "vae.decoder.up_blocks." + std::to_string(i);
        for (uint32_t r = 0; r <= layers_; ++r)
            x = resnet(x, up + ".resnets." + std::to_string(r), r == 0 ? in_channels : out_channels, out_channels, h, w);
        if (i + 1 < blocks_.size()) {
            y = place(!x.top, 0, size_t(out_channels) * 4 * h * w);
            live(x.floats + y.floats);
            conv(x, y, up + ".upsamplers.0.conv", out_channels, out_channels, 2 * h, 2 * w, 3, 1, false);
            x = y;
            h *= 2;
            w *= 2;
        }
        in_channels = out_channels;
    }
    y = place(!x.top, 0, size_t(3) * h * w);
    live(x.floats + y.floats);
    conv(x, y, "vae.decoder.conv_out", in_channels, 3, h, w, 3, 0, false, "vae.decoder.conv_norm_out", true);
    return y;
}

Flux2Vae::Act Flux2Vae::run_encoder(const std::vector<float>* image, uint32_t height, uint32_t width) {
    int h = int(height), w = int(width);
    const int C = int(latent_channels_), top = int(blocks_.back());
    Act x = place(false, 0, size_t(3) * h * w);
    live(x.floats);
    if (!dry_) need(cudaMemcpyAsync(x.ptr, image->data(), x.floats * 4, cudaMemcpyHostToDevice, stream_), "subir imagen");
    Act y = place(true, 0, size_t(blocks_[0]) * h * w);
    live(x.floats + y.floats);
    conv(x, y, "vae.encoder.conv_in", 3, int(blocks_[0]), h, w, 3, 0, false);
    x = y;

    int in_channels = int(blocks_[0]);
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const int out_channels = int(blocks_[i]);
        const std::string down = "vae.encoder.down_blocks." + std::to_string(i);
        for (uint32_t r = 0; r < layers_; ++r)
            x = resnet(x, down + ".resnets." + std::to_string(r), r == 0 ? in_channels : out_channels, out_channels, h, w);
        if (i + 1 < blocks_.size()) {
            y = place(!x.top, 0, size_t(out_channels) * (h / 2) * (w / 2));
            live(x.floats + y.floats);
            conv(x, y, down + ".downsamplers.0.conv", out_channels, out_channels, h / 2, w / 2, 3, 2, false);
            x = y;
            h /= 2;
            w /= 2;
        }
        in_channels = out_channels;
    }
    x = resnet(x, "vae.encoder.mid_block.resnets.0", top, top, h, w);
    x = attention(x, "vae.encoder.mid_block.attentions.0", top, h, w);
    x = resnet(x, "vae.encoder.mid_block.resnets.1", top, top, h, w);
    y = place(!x.top, 0, size_t(2 * C) * h * w);
    live(x.floats + y.floats);
    conv(x, y, "vae.encoder.conv_out", top, 2 * C, h, w, 3, 0, false, "vae.encoder.conv_norm_out", true);
    x = y;
    // quant_conv solo para la media: las primeras C filas de sus pesos dan los primeros C canales.
    y = place(!x.top, 0, size_t(C) * h * w);
    live(x.floats + y.floats);
    conv(x, y, "vae.quant_conv", 2 * C, C, h, w, 1, 0, false);
    return y;
}

uint64_t Flux2Vae::decode_bytes(uint32_t height, uint32_t width) {
    dry_ = true;
    peak_ = 0;
    run_decoder(nullptr, height, width);
    dry_ = false;
    return 4 * uint64_t(peak_) + (workspace_ ? 0 : kWorkspaceBytes + kWeightBytes);
}

uint64_t Flux2Vae::encode_bytes(uint32_t height, uint32_t width) {
    dry_ = true;
    peak_ = 0;
    run_encoder(nullptr, height, width);
    dry_ = false;
    return 4 * uint64_t(peak_) + (workspace_ ? 0 : kWorkspaceBytes + kWeightBytes);
}

std::vector<float> Flux2Vae::unpack(const std::vector<float>& packed, uint32_t height, uint32_t width) const {
    const uint32_t gh = height / (scale_ * patch_), gw = width / (scale_ * patch_), wide = latent_channels_ * patch_ * patch_;
    if (packed.size() != size_t(gh) * gw * wide) throw std::runtime_error("latentes empaquetados de otro tamaño");
    const uint32_t lh = gh * patch_, lw = gw * patch_;
    std::vector<float> out(size_t(latent_channels_) * lh * lw);
    for (uint32_t h = 0; h < gh; ++h) {
        for (uint32_t w = 0; w < gw; ++w) {
            for (uint32_t ch = 0; ch < wide; ++ch) {
                // Canal ch = c·4 + i·2 + j del parche 2×2: a (c, 2h + i, 2w + j), desnormalizado.
                const float v = packed[(size_t(h) * gw + w) * wide + ch] * bn_std_[ch] + bn_mean_[ch];
                const uint32_t c = ch / (patch_ * patch_), i = (ch / patch_) % patch_, j = ch % patch_;
                out[(size_t(c) * lh + h * patch_ + i) * lw + w * patch_ + j] = v;
            }
        }
    }
    return out;
}

std::vector<float> Flux2Vae::decode(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width) {
    if (&engine != engine_) throw std::runtime_error("VAE FLUX.2: otro motor");
    if (height % (scale_ * patch_) || width % (scale_ * patch_)) throw std::runtime_error("el tamaño de imagen tiene que ser múltiplo de 16");
    if (latents.size() != size_t(latent_channels_) * (height / scale_) * (width / scale_))
        throw std::runtime_error("latentes del VAE de otro tamaño");
    dry_ = true;
    peak_ = 0;
    run_decoder(nullptr, height, width);
    dry_ = false;
    ensure_work(engine, peak_);
    const Act out = run_decoder(&latents, height, width);
    std::vector<float> image(out.floats);
    need(cudaMemcpyAsync(image.data(), out.ptr, image.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar imagen");
    need(cudaStreamSynchronize(stream_), "decodificar");
    return image;
}

std::vector<float> Flux2Vae::encode(Engine& engine, const std::vector<float>& image, uint32_t height, uint32_t width) {
    if (&engine != engine_) throw std::runtime_error("VAE FLUX.2: otro motor");
    if (height % (scale_ * patch_) || width % (scale_ * patch_)) throw std::runtime_error("el tamaño de imagen tiene que ser múltiplo de 16");
    if (image.size() != size_t(3) * height * width) throw std::runtime_error("imagen de otro tamaño");
    dry_ = true;
    peak_ = 0;
    run_encoder(nullptr, height, width);
    dry_ = false;
    ensure_work(engine, peak_);
    const Act out = run_encoder(&image, height, width);
    std::vector<float> mean(out.floats);
    need(cudaMemcpyAsync(mean.data(), out.ptr, mean.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar latentes");
    need(cudaStreamSynchronize(stream_), "codificar");

    // Parches 2×2 a canales (c·4 + i·2 + j), normalizados con la norma por lotes, fila a fila.
    const uint32_t lh = height / scale_, lw = width / scale_, gh = lh / patch_, gw = lw / patch_, wide = latent_channels_ * patch_ * patch_;
    std::vector<float> packed(size_t(gh) * gw * wide);
    for (uint32_t gy = 0; gy < gh; ++gy) {
        for (uint32_t gx = 0; gx < gw; ++gx) {
            for (uint32_t ch = 0; ch < wide; ++ch) {
                const uint32_t c = ch / (patch_ * patch_), i = (ch / patch_) % patch_, j = ch % patch_;
                const float v = mean[(size_t(c) * lh + gy * patch_ + i) * lw + gx * patch_ + j];
                packed[(size_t(gy) * gw + gx) * wide + ch] = (v - bn_mean_[ch]) / bn_std_[ch];
            }
        }
    }
    return packed;
}

std::vector<uint8_t> Flux2Vae::to_rgb8(const std::vector<float>& image, uint32_t height, uint32_t width) {
    const size_t P = size_t(height) * width;
    if (image.size() != 3 * P) throw std::runtime_error("imagen de otro tamaño");
    std::vector<uint8_t> rgb(3 * P);
    for (size_t p = 0; p < P; ++p) {
        for (int c = 0; c < 3; ++c) {
            const float v = std::clamp(image[c * P + p] * 0.5f + 0.5f, 0.0f, 1.0f);
            rgb[3 * p + c] = uint8_t(std::lround(v * 255.0f));
        }
    }
    return rgb;
}

std::vector<float> Flux2Vae::from_rgb8(const std::vector<uint8_t>& rgb, uint32_t height, uint32_t width) {
    const size_t P = size_t(height) * width;
    if (rgb.size() != 3 * P) throw std::runtime_error("imagen de otro tamaño");
    std::vector<float> image(3 * P);
    for (size_t p = 0; p < P; ++p)
        for (int c = 0; c < 3; ++c) image[c * P + p] = float(rgb[3 * p + c]) / 127.5f - 1.0f;
    return image;
}

}  // namespace helios
