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
constexpr size_t kWorkspaceFloats = size_t(64) << 20;   // 256 MB para el im2col

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("VAE FLUX.2: ") + where + ": " + cudaGetErrorString(error));
}

std::vector<uint32_t> listed(const std::string& text) {
    std::vector<uint32_t> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(uint32_t(std::stoul(item)));
    return values;
}

// El mayor tamaño de activación (floats): 256 canales a resolución completa tras el aumento del
// tercer bloque; en general, el máximo de canales × píxeles de cada etapa.
size_t largest_activation(const std::vector<uint32_t>& blocks, uint32_t scale, uint32_t height, uint32_t width) {
    size_t largest = size_t(blocks.back()) * (height / scale) * (width / scale);
    for (size_t i = 0, side = scale; i < blocks.size(); ++i, side /= 2) {
        const size_t channels = blocks[blocks.size() - 1 - i];
        const size_t next = side > 1 ? side / 2 : 1;
        largest = std::max(largest, channels * (height / next) * (width / next));
    }
    return largest;
}

}  // namespace

uint64_t Flux2Vae::working_bytes(const ModelConfig& config, uint32_t height, uint32_t width) {
    const std::vector<uint32_t> blocks = listed(config.get<std::string>("vae_block_channels", ""));
    const uint32_t scale = uint32_t(config.get<int64_t>("vae_scale", 8));
    if (blocks.empty()) return 0;
    const uint64_t tokens = uint64_t(height / scale) * (width / scale);
    return 3 * 4 * uint64_t(largest_activation(blocks, scale, height, width)) + 4 * kWorkspaceFloats +
           4 * 2 * tokens * blocks.back();
}

const float* Flux2Vae::f32(const std::string& name) const {
    TensorInfo* t = engine_->tensors().get("_vae32." + name);
    if (!t) throw std::runtime_error("VAE FLUX.2: falta " + name);
    return static_cast<const float*>(t->ptr);
}

const half* Flux2Vae::f16(const std::string& name) const {
    TensorInfo* t = engine_->tensors().get(name);
    if (!t || t->dtype != dtype::FP16()) throw std::runtime_error("VAE FLUX.2: falta " + name + " en FP16");
    return static_cast<const half*>(t->ptr);
}

void Flux2Vae::prepare(Engine& engine, const ModelConfig& config, uint32_t height, uint32_t width) {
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
    if (height % (scale_ * patch_) || width % (scale_ * patch_)) throw std::runtime_error("el tamaño de imagen tiene que ser múltiplo de 16");
    height_ = height;
    width_ = width;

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

    // Los pesos de convoluciones y lineales del decodificador, en FP32 (las normas se leen en FP16).
    const std::vector<std::string> names = engine.tensors().names();   // se registran copias mientras tanto
    for (const std::string& name : names) {
        const bool decoder = name.rfind("vae.decoder.", 0) == 0 || name.rfind("vae.post_quant_conv.", 0) == 0;
        if (!decoder || name.find("norm") != std::string::npos) continue;
        TensorInfo* t = engine.tensors().get(name);
        const std::string copy = "_vae32." + name;
        if (engine.tensors().exists(copy)) continue;
        engine.tensors().allocate_and_register(copy, {uint32_t(t->numel())}, dtype::FP32());
        kernels::launch_vae_half_to_float(static_cast<const half*>(t->ptr), static_cast<float*>(engine.tensors().get(copy)->ptr),
                                          t->numel(), stream_);
    }

    const size_t largest = largest_activation(blocks_, scale_, height, width);
    for (int i = 0; i < 3; ++i) {
        const std::string name = "_vae.buffer" + std::to_string(i);
        engine.tensors().allocate_and_register(name, {uint32_t(largest)}, dtype::FP32());
        buffers_[i] = static_cast<float*>(engine.tensors().get(name)->ptr);
    }
    workspace_floats_ = kWorkspaceFloats;
    engine.tensors().allocate_and_register("_vae.workspace", {uint32_t(workspace_floats_)}, dtype::FP32());
    workspace_ = static_cast<float*>(engine.tensors().get("_vae.workspace")->ptr);
    engine.tensors().allocate_and_register("_vae.partial", {uint32_t(4 * groups_ * (kChunks + 1))}, dtype::FP32());
    partial_ = static_cast<double*>(engine.tensors().get("_vae.partial")->ptr);
    const uint32_t tokens = (height / scale_) * (width / scale_);
    for (int i = 0; i < 4; ++i) {
        const std::string name = "_vae.tokens" + std::to_string(i);
        engine.tensors().allocate_and_register(name, {tokens, blocks_.back()}, dtype::FP16());
        tokens_[i] = static_cast<half*>(engine.tensors().get(name)->ptr);
    }
    need(cudaStreamSynchronize(stream_), "preparar");
}

void Flux2Vae::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_vae.", 0) == 0) engine.tensors().remove(name);
    }
    height_ = width_ = 0;
}

std::vector<float> Flux2Vae::unpack(const std::vector<float>& packed) const {
    const uint32_t gh = height_ / (scale_ * patch_), gw = width_ / (scale_ * patch_), wide = latent_channels_ * patch_ * patch_;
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

void Flux2Vae::group_norm(const float* x, float* out, int channels, size_t hw, const std::string& prefix, bool silu) {
    kernels::launch_vae_group_norm(x, out, channels, hw, int(groups_), f16(prefix + ".weight"), f16(prefix + ".bias"), kEps, silu,
                                   partial_, kChunks, stream_);
}

void Flux2Vae::conv(const float* x, float* out, const std::string& prefix, int in_channels, int out_channels, int h, int w,
                    int kernel, bool upsample, bool accumulate) {
    kernels::launch_vae_conv(x, f32(prefix + ".weight"), f32(prefix + ".bias"), out, in_channels, out_channels, h, w, kernel, upsample,
                             accumulate, workspace_, workspace_floats_, stream_);
}

// ResnetBlock2D: GN + SiLU, conv 3×3, GN + SiLU, conv 3×3, más el atajo (1×1 si cambian los
// canales). Devuelve el búfer con la salida; los otros dos quedan libres.
float* Flux2Vae::resnet(float* x, float* t, float* y, const std::string& prefix, int in_channels, int out_channels, int h, int w) {
    const size_t hw = size_t(h) * w;
    if (in_channels != out_channels) {
        conv(x, y, prefix + ".conv_shortcut", in_channels, out_channels, h, w, 1, false, false);
        group_norm(x, t, in_channels, hw, prefix + ".norm1", true);
        conv(t, x, prefix + ".conv1", in_channels, out_channels, h, w, 3, false, false);
        group_norm(x, t, out_channels, hw, prefix + ".norm2", true);
        conv(t, y, prefix + ".conv2", out_channels, out_channels, h, w, 3, false, true);
        return y;
    }
    group_norm(x, t, in_channels, hw, prefix + ".norm1", true);
    conv(t, y, prefix + ".conv1", in_channels, out_channels, h, w, 3, false, false);
    group_norm(y, t, out_channels, hw, prefix + ".norm2", true);
    conv(t, x, prefix + ".conv2", out_channels, out_channels, h, w, 3, false, true);
    return x;
}

std::vector<float> Flux2Vae::decode(Engine& engine, const std::vector<float>& latents) {
    if (&engine != engine_) throw std::runtime_error("VAE FLUX.2: otro motor");
    int h = int(height_ / scale_), w = int(width_ / scale_);
    if (latents.size() != size_t(latent_channels_) * h * w) throw std::runtime_error("latentes del VAE de otro tamaño");
    float* X = buffers_[0];
    float* T = buffers_[1];
    float* Y = buffers_[2];
    // Tras cada paso, X es el búfer con la salida y T, Y los otros dos.
    const auto rotate = [&](float* out) {
        float* others[2];
        int n = 0;
        for (float* b : buffers_) if (b != out) others[n++] = b;
        X = out; T = others[0]; Y = others[1];
    };
    need(cudaMemcpyAsync(X, latents.data(), latents.size() * 4, cudaMemcpyHostToDevice, stream_), "subir latentes");
    const int C = int(latent_channels_), top = int(blocks_.back());
    conv(X, Y, "vae.post_quant_conv", C, C, h, w, 1, false, false);
    rotate(Y);
    conv(X, Y, "vae.decoder.conv_in", C, top, h, w, 3, false, false);
    rotate(Y);

    rotate(resnet(X, T, Y, "vae.decoder.mid_block.resnets.0", top, top, h, w));
    {
        // Atención de una cabeza sobre los píxeles: GN, q/k/v lineales, atención, salida + residuo.
        const std::string a = "vae.decoder.mid_block.attentions.0";
        const size_t P = size_t(h) * w;
        group_norm(X, T, top, P, a + ".group_norm", false);
        const char* parts[3] = {".to_q", ".to_k", ".to_v"};
        for (int i = 0; i < 3; ++i) {
            conv(T, Y, a + parts[i], top, top, h, w, 1, false, false);
            kernels::launch_vae_to_tokens(Y, tokens_[i], top, P, stream_);
        }
        if (!kernels::launch_attention_prefill_gemm_fp16(tokens_[0], tokens_[1], tokens_[2], tokens_[3], int(P), 0, 1, 1, top,
                                                         int(P), 1.0f / std::sqrt(float(top)), 0, stream_, int(P), 0, int(P)))
            throw std::runtime_error("VAE FLUX.2: la atención del bloque medio");
        kernels::launch_vae_from_tokens(tokens_[3], Y, top, P, stream_);
        conv(Y, X, a + ".to_out", top, top, h, w, 1, false, true);
    }
    rotate(resnet(X, T, Y, "vae.decoder.mid_block.resnets.1", top, top, h, w));

    int in_channels = top;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const int out_channels = int(blocks_[blocks_.size() - 1 - i]);
        const std::string up = "vae.decoder.up_blocks." + std::to_string(i);
        for (uint32_t r = 0; r <= layers_; ++r) {
            rotate(resnet(X, T, Y, up + ".resnets." + std::to_string(r), r == 0 ? in_channels : out_channels, out_channels, h, w));
        }
        if (i + 1 < blocks_.size()) {
            h *= 2;
            w *= 2;
            conv(X, Y, up + ".upsamplers.0.conv", out_channels, out_channels, h, w, 3, true, false);
            rotate(Y);
        }
        in_channels = out_channels;
    }
    group_norm(X, T, in_channels, size_t(h) * w, "vae.decoder.conv_norm_out", true);
    conv(T, Y, "vae.decoder.conv_out", in_channels, 3, h, w, 3, false, false);
    std::vector<float> image(size_t(3) * h * w);
    need(cudaMemcpyAsync(image.data(), Y, image.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar imagen");
    need(cudaStreamSynchronize(stream_), "decodificar");
    return image;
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

}  // namespace helios
