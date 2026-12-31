#include "qimage21_vae.hpp"

#include "kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr size_t kWorkspaceBytes = size_t(128) << 20;   // el im2col, por franjas

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("VAE Qwen-Image: ") + where + ": " + cudaGetErrorString(error));
}

template <typename T> std::vector<T> listed(const std::string& text) {
    std::vector<T> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(T(std::stod(item)));
    return values;
}

}  // namespace

const half* QImage21Vae::f16(const std::string& name) const {
    TensorInfo* t = engine_->tensors().get(name);
    if (!t || t->dtype != dtype::FP16()) throw std::runtime_error("VAE Qwen-Image: falta " + name + " en FP16");
    return static_cast<const half*>(t->ptr);
}

void QImage21Vae::prepare(Engine& engine, const ModelConfig& config) {
    engine_ = &engine;
    stream_ = engine.config().stream;
    const std::string family = config.get<std::string>("image_family", "");
    if (family != "qimage21" && family != "qimage2512") throw std::runtime_error("el HNF no es de Qwen-Image-2.1 ni de 2512");
    wan21_ = family == "qimage2512";
    z_ = uint32_t(config.get<int64_t>("vae_latent_channels", 0));
    encoder_base_ = uint32_t(config.get<int64_t>("vae_base_dim", 0));
    // Wan 2.1: el mismo ancho en las dos mitades, RGB.
    base_ = wan21_ ? encoder_base_ : uint32_t(config.get<int64_t>("vae_decoder_base_dim", 0));
    in_channels_ = wan21_ ? 3 : uint32_t(config.get<int64_t>("vae_in_channels", 0));
    res_blocks_ = uint32_t(config.get<int64_t>("vae_res_blocks", 0));
    scale_ = uint32_t(config.get<int64_t>("vae_scale", 0));
    out_channels_ = wan21_ ? 3 : uint32_t(config.get<int64_t>("vae_out_channels", 0));
    mult_ = listed<uint32_t>(config.get<std::string>("vae_dim_mult", ""));
    temporal_.clear();
    for (int v : listed<int>(config.get<std::string>("vae_temporal_downsample", ""))) temporal_.push_back(v != 0);
    mean_ = listed<float>(config.get<std::string>("vae_latents_mean", ""));
    std_ = listed<float>(config.get<std::string>("vae_latents_std", ""));
    if (!z_ || !base_ || !res_blocks_ || mult_.empty() || temporal_.size() + 1 != mult_.size() || mean_.size() != z_ ||
        std_.size() != z_ || scale_ != (1u << (mult_.size() - 1)) || !out_channels_ || !encoder_base_ || !in_channels_)
        throw std::runtime_error("la configuración del VAE de Qwen-Image-2.1 no es la que se conoce");
}

void QImage21Vae::ensure_work(Engine& engine, size_t arena_floats, size_t pixels, size_t tokens) {
    auto& tensors = engine.tensors();
    const auto grow = [&](const char* name, size_t& have, size_t want, float*& ptr) {
        if (want <= have) return;
        if (ptr) tensors.remove(name);
        tensors.allocate_and_register(name, {uint32_t(want)}, dtype::FP32());
        ptr = static_cast<float*>(tensors.get(name)->ptr);
        have = want;
    };
    grow("_q21v.arena", arena_floats_, arena_floats, arena_);
    grow("_q21v.pixel_scale", pixels_, pixels, pixel_scale_);
    size_t scores = tokens_ * tokens_;
    grow("_q21v.scores", scores, tokens * tokens, scores_);
    tokens_ = std::max(tokens_, tokens);
    if (!workspace_) {
        tensors.allocate_and_register("_q21v.workspace", {uint32_t(kWorkspaceBytes / 4)}, dtype::FP32());
        workspace_ = tensors.get("_q21v.workspace")->ptr;
        size_t largest = 0;
        for (const std::string& name : tensors.names())
            if (name.rfind("vae.", 0) == 0) largest = std::max(largest, tensors.get(name)->numel());
        tensors.allocate_and_register("_q21v.weight32", {uint32_t(largest)}, dtype::FP32());
        weight32_ = static_cast<float*>(tensors.get("_q21v.weight32")->ptr);
        const uint32_t widest = std::max(base_, encoder_base_) * *std::max_element(mult_.begin(), mult_.end());
        tensors.allocate_and_register("_q21v.affine", {2 * widest}, dtype::FP32());
        affine_ = static_cast<float*>(tensors.get("_q21v.affine")->ptr);
    }
}

void QImage21Vae::release_work(Engine& engine) {
    for (const std::string& name : engine.tensors().names()) {
        if (name.rfind("_q21v.", 0) == 0) engine.tensors().remove(name);
    }
    arena_ = pixel_scale_ = scores_ = weight32_ = affine_ = nullptr;
    workspace_ = nullptr;
    arena_floats_ = pixels_ = tokens_ = 0;
}

// Primer hueco libre en el que quepa; si no, encima de todo. La pasada en seco hace las mismas
// colocaciones y el pico de top_ es el tamaño del arena.
QImage21Vae::Act QImage21Vae::alloc(size_t floats) {
    for (auto& hole : free_) {
        if (hole.second < floats) continue;
        const Act a{hole.first, floats};
        hole.first += floats;
        hole.second -= floats;
        if (hole.second == 0) free_.erase(std::find(free_.begin(), free_.end(), hole));
        return a;
    }
    const Act a{top_, floats};
    top_ += floats;
    peak_ = std::max(peak_, top_);
    if (!dry_ && top_ > arena_floats_) throw std::runtime_error("VAE Qwen-Image: el arena se queda corto");
    return a;
}

void QImage21Vae::free(const Act& a) {
    free_.push_back({a.offset, a.floats});
    std::sort(free_.begin(), free_.end());
    // Juntar huecos contiguos y bajar el tope si el último hueco llega a él.
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto& hole : free_) {
        if (!merged.empty() && merged.back().first + merged.back().second == hole.first) merged.back().second += hole.second;
        else merged.push_back(hole);
    }
    while (!merged.empty() && merged.back().first + merged.back().second == top_) {
        top_ = merged.back().first;
        merged.pop_back();
    }
    free_ = merged;
}

void QImage21Vae::conv(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w,
                       int kernel, int mode, bool accumulate, const std::string& norm) {
    if (dry_) return;
    kernels::VaeConvNorm n;
    if (!norm.empty()) {
        // La norma RMS de la entrada (que mide h×w, o la mitad con el aumento).
        const int ih = mode == 1 ? h / 2 : h, iw = mode == 1 ? w / 2 : w;
        kernels::launch_vae_rms_scale(at(x), in_channels, size_t(ih) * iw, pixel_scale_, stream_);
        n.gamma = f16(norm + ".gamma");
        n.affine = affine_;
        n.silu = true;
        n.pixel_scale = pixel_scale_;
    }
    kernels::launch_vae_conv(at(x), f16(prefix + ".weight"), f16(prefix + ".bias"), at(out), in_channels, out_channels, h, w, kernel,
                             mode, accumulate, workspace_, kWorkspaceBytes, weight32_, stream_, norm.empty() ? nullptr : &n);
}

// Resnet: atajo (1×1 si cambian los canales), norma RMS + SiLU + conv 3×3, dos veces, y suma.
// Libera la entrada y devuelve la salida.
QImage21Vae::Act QImage21Vae::resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w) {
    const size_t hw = size_t(h) * w;
    const Act t = alloc(size_t(out_channels) * hw);
    conv(x, t, prefix + ".conv1", in_channels, out_channels, h, w, 3, 0, false, prefix + ".norm1");
    if (in_channels == out_channels) {
        conv(t, x, prefix + ".conv2", out_channels, out_channels, h, w, 3, 0, true, prefix + ".norm2");
        free(t);
        return x;
    }
    const Act y = alloc(size_t(out_channels) * hw);
    conv(x, y, prefix + ".conv_shortcut", in_channels, out_channels, h, w, 1, 0, false);
    free(x);
    conv(t, y, prefix + ".conv2", out_channels, out_channels, h, w, 3, 0, true, prefix + ".norm2");
    free(t);
    return y;
}

// Atención de una cabeza sobre los píxeles: norma RMS, qkv 1×1, atención, proj 1×1 y residuo.
QImage21Vae::Act QImage21Vae::attention(const Act& x, const std::string& a, int channels, int h, int w) {
    const size_t P = size_t(h) * w, plane = size_t(channels) * P;
    const Act t = alloc(plane), qkv = alloc(3 * plane), o = alloc(plane);
    if (!dry_) {
        kernels::launch_vae_rms_scale(at(x), channels, P, pixel_scale_, stream_);
        kernels::launch_vae_rms_apply(at(x), pixel_scale_, f16(a + ".norm.gamma"), at(t), channels, P, stream_);
    }
    conv(t, qkv, a + ".to_qkv", channels, 3 * channels, h, w, 1, 0, false);
    if (!dry_)
        kernels::launch_vae_attention_f32(at(qkv), at(qkv) + plane, at(qkv) + 2 * plane, at(o), int(P), channels, scores_, stream_);
    conv(o, x, a + ".proj", channels, channels, h, w, 1, 0, true);
    free(o);
    free(qkv);
    free(t);
    return x;
}

QImage21Vae::Act QImage21Vae::run_decoder(const std::vector<float>* latents, uint32_t height, uint32_t width) {
    free_.clear();
    top_ = peak_ = 0;
    int h = int(height / scale_), w = int(width / scale_);
    const int Z = int(z_);
    std::vector<int> dims = {int(base_ * mult_.back())};
    for (size_t i = mult_.size(); i-- > 0;) dims.push_back(int(base_ * mult_[i]));
    Act x = alloc(size_t(Z) * h * w);
    if (!dry_) need(cudaMemcpyAsync(at(x), latents->data(), x.floats * 4, cudaMemcpyHostToDevice, stream_), "subir latentes");
    Act y = alloc(x.floats);
    conv(x, y, "vae.post_quant_conv", Z, Z, h, w, 1, 0, false);
    free(x);
    x = alloc(size_t(dims[0]) * h * w);
    conv(y, x, "vae.decoder.conv_in", Z, dims[0], h, w, 3, 0, false);
    free(y);

    x = resnet(x, "vae.decoder.mid_block.resnets.0", dims[0], dims[0], h, w);
    x = attention(x, "vae.decoder.mid_block.attentions.0", dims[0], h, w);
    x = resnet(x, "vae.decoder.mid_block.resnets.1", dims[0], dims[0], h, w);

    const size_t blocks = dims.size() - 1;
    for (size_t i = 0; i < blocks; ++i) {
        // Wan 2.1: el aumento deja la mitad de canales, así que cada bloque tras el primero entra con
        // la mitad de los que dice dims.
        const int in_dim = wan21_ && i > 0 ? dims[i] / 2 : dims[i], out_dim = dims[i + 1];
        const bool up = i + 1 < blocks;
        const std::string b = "vae.decoder.up_blocks." + std::to_string(i);
        // La entrada del bloque se queda para el atajo DupUp; los resnets trabajan sobre una copia.
        Act block_in = x;
        if (up && !wan21_) {
            x = alloc(block_in.floats);
            if (!dry_) need(cudaMemcpyAsync(at(x), at(block_in), x.floats * 4, cudaMemcpyDeviceToDevice, stream_), "copiar entrada");
        }
        for (uint32_t r = 0; r <= res_blocks_; ++r)
            x = resnet(x, b + ".resnets." + std::to_string(r), r == 0 ? in_dim : out_dim, out_dim, h, w);
        if (up && wan21_) {
            // Vecino más cercano y conv 3×3 a la mitad de canales; sin atajo.
            y = alloc(size_t(out_dim / 2) * 4 * h * w);
            conv(x, y, b + ".upsamplers.0.resample.1", out_dim, out_dim / 2, 2 * h, 2 * w, 3, 1, false);
            free(x);
            x = y;
            h *= 2;
            w *= 2;
        } else if (up) {
            y = alloc(size_t(out_dim) * 4 * h * w);
            conv(x, y, b + ".upsampler.resample.1", out_dim, out_dim, 2 * h, 2 * w, 3, 1, false);
            free(x);
            // Las copias temporales del atajo: las del aumento temporal del decodificador, que es el
            // del codificador al revés.
            const int ft = temporal_[temporal_.size() - 1 - i] ? 2 : 1;
            if (!dry_) kernels::launch_vae_dup_up_add(at(block_in), at(y), in_dim, out_dim, 2 * h, 2 * w, ft, stream_);
            free(block_in);
            x = y;
            h *= 2;
            w *= 2;
        }
    }
    y = alloc(size_t(out_channels_) * h * w);
    conv(x, y, "vae.decoder.conv_out", dims.back(), int(out_channels_), h, w, 3, 0, false, "vae.decoder.norm_out");
    free(x);
    return y;
}

QImage21Vae::Act QImage21Vae::run_encoder(const std::vector<float>* image, uint32_t height, uint32_t width) {
    free_.clear();
    top_ = peak_ = 0;
    int h = int(height), w = int(width);
    const int Z = int(z_), C_in = int(in_channels_);
    std::vector<int> dims = {int(encoder_base_)};
    for (uint32_t m : mult_) dims.push_back(int(encoder_base_ * m));
    Act x = alloc(size_t(C_in) * h * w);
    if (!dry_) need(cudaMemcpyAsync(at(x), image->data(), x.floats * 4, cudaMemcpyHostToDevice, stream_), "subir imagen");
    Act y = alloc(size_t(dims[0]) * h * w);
    conv(x, y, "vae.encoder.conv_in", C_in, dims[0], h, w, 3, 0, false);
    free(x);
    x = y;

    const size_t blocks = dims.size() - 1;
    for (size_t i = 0; i < blocks; ++i) {
        const int in_dim = dims[i], out_dim = dims[i + 1];
        const bool down = i + 1 < blocks;
        const std::string b = "vae.encoder.down_blocks." + std::to_string(i);
        // La entrada del bloque se queda para el atajo AvgDown3D.
        Act block_in = x;
        x = alloc(block_in.floats);
        if (!dry_) need(cudaMemcpyAsync(at(x), at(block_in), x.floats * 4, cudaMemcpyDeviceToDevice, stream_), "copiar entrada");
        for (uint32_t r = 0; r < res_blocks_; ++r)
            x = resnet(x, b + ".resnets." + std::to_string(r), r == 0 ? in_dim : out_dim, out_dim, h, w);
        int ft = 1, fs = 1;
        if (down) {
            y = alloc(size_t(out_dim) * (h / 2) * (w / 2));
            conv(x, y, b + ".downsampler.resample.1", out_dim, out_dim, h / 2, w / 2, 3, 2, false);
            free(x);
            x = y;
            h /= 2;
            w /= 2;
            fs = 2;
            ft = temporal_[i] ? 2 : 1;
        }
        if (!dry_) kernels::launch_vae_avg_down_add(at(block_in), at(x), in_dim, out_dim, h, w, ft, fs, stream_);
        free(block_in);
    }
    const int top = dims.back();
    x = resnet(x, "vae.encoder.mid_block.resnets.0", top, top, h, w);
    x = attention(x, "vae.encoder.mid_block.attentions.0", top, h, w);
    x = resnet(x, "vae.encoder.mid_block.resnets.1", top, top, h, w);
    y = alloc(size_t(2 * Z) * h * w);
    conv(x, y, "vae.encoder.conv_out", top, 2 * Z, h, w, 3, 0, false, "vae.encoder.norm_out");
    free(x);
    // quant_conv solo para la media: las primeras Z filas de sus pesos dan los primeros Z canales.
    x = alloc(size_t(Z) * h * w);
    conv(y, x, "vae.quant_conv", 2 * Z, Z, h, w, 1, 0, false);
    free(y);
    return x;
}

uint64_t QImage21Vae::encode_bytes(uint32_t height, uint32_t width) {
    dry_ = true;
    run_encoder(nullptr, height, width);
    dry_ = false;
    const uint64_t tokens = uint64_t(height / scale_) * (width / scale_);
    return 4 * (uint64_t(peak_) + uint64_t(height) * width + tokens * tokens) + kWorkspaceBytes;
}

std::vector<float> QImage21Vae::encode(Engine& engine, const std::vector<float>& image, uint32_t height, uint32_t width) {
    if (&engine != engine_) throw std::runtime_error("VAE Qwen-Image: otro motor");
    if (height % scale_ || width % scale_) throw std::runtime_error("el tamaño de imagen tiene que ser múltiplo de 16");
    if (image.size() != size_t(in_channels_) * height * width) throw std::runtime_error("imagen de otro tamaño para el VAE");
    dry_ = true;
    run_encoder(nullptr, height, width);
    dry_ = false;
    const size_t tokens = size_t(height / scale_) * (width / scale_);
    ensure_work(engine, peak_, size_t(height) * width, tokens);
    const Act out = run_encoder(&image, height, width);
    std::vector<float> mean(out.floats);
    need(cudaMemcpyAsync(mean.data(), at(out), mean.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar latentes");
    need(cudaStreamSynchronize(stream_), "codificar");
    // Normalizados y en orden de fila: [tokens, z].
    std::vector<float> packed(mean.size());
    for (size_t p = 0; p < tokens; ++p)
        for (uint32_t c = 0; c < z_; ++c) packed[p * z_ + c] = (mean[size_t(c) * tokens + p] - mean_[c]) / std_[c];
    return packed;
}

std::vector<float> QImage21Vae::from_rgb8(const std::vector<uint8_t>& rgb, uint32_t height, uint32_t width,
                                          const std::vector<uint8_t>& alpha) {
    const size_t P = size_t(height) * width;
    if (rgb.size() != 3 * P || (!alpha.empty() && alpha.size() != P)) throw std::runtime_error("imagen de otro tamaño");
    std::vector<float> image(4 * P, 1.0f);   // sin alfa: 255 → 1
    for (size_t p = 0; p < P; ++p)
        for (int c = 0; c < 3; ++c) image[c * P + p] = float(rgb[3 * p + c]) / 127.5f - 1.0f;
    for (size_t p = 0; p < alpha.size(); ++p) image[3 * P + p] = float(alpha[p]) / 127.5f - 1.0f;
    return image;
}

uint64_t QImage21Vae::decode_bytes(uint32_t height, uint32_t width) {
    dry_ = true;
    run_decoder(nullptr, height, width);
    dry_ = false;
    const uint64_t tokens = uint64_t(height / scale_) * (width / scale_);
    return 4 * (uint64_t(peak_) + uint64_t(height) * width + tokens * tokens) + kWorkspaceBytes;
}

std::vector<float> QImage21Vae::unpack(const std::vector<float>& packed, uint32_t height, uint32_t width) const {
    const uint32_t gh = height / scale_, gw = width / scale_;
    if (packed.size() != size_t(gh) * gw * z_) throw std::runtime_error("latentes empaquetados de otro tamaño");
    std::vector<float> out(packed.size());
    if (wan21_) {
        // Parches de 2×2: el canal empaquetado es c·4 + dy·2 + dx (_unpack_latents de QwenImage).
        const uint32_t pw = gw / 2, z4 = 4 * z_;
        for (uint32_t y = 0; y < gh; ++y)
            for (uint32_t x = 0; x < gw; ++x)
                for (uint32_t c = 0; c < z_; ++c)
                    out[(size_t(c) * gh + y) * gw + x] =
                        packed[size_t((y / 2) * pw + x / 2) * z4 + c * 4 + (y % 2) * 2 + x % 2] * std_[c] + mean_[c];
        return out;
    }
    for (uint32_t p = 0; p < gh * gw; ++p)
        for (uint32_t c = 0; c < z_; ++c) out[size_t(c) * gh * gw + p] = packed[size_t(p) * z_ + c] * std_[c] + mean_[c];
    return out;
}

std::vector<float> QImage21Vae::decode(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width) {
    if (&engine != engine_) throw std::runtime_error("VAE Qwen-Image: otro motor");
    if (height % scale_ || width % scale_) throw std::runtime_error("el tamaño de imagen no es múltiplo de la escala del VAE");
    if (latents.size() != size_t(z_) * (height / scale_) * (width / scale_)) throw std::runtime_error("latentes del VAE de otro tamaño");
    dry_ = true;
    run_decoder(nullptr, height, width);
    dry_ = false;
    const size_t tokens = size_t(height / scale_) * (width / scale_);
    ensure_work(engine, peak_, size_t(height) * width, tokens);
    const Act out = run_decoder(&latents, height, width);
    std::vector<float> image(out.floats);
    need(cudaMemcpyAsync(image.data(), at(out), image.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar imagen");
    need(cudaStreamSynchronize(stream_), "decodificar");
    return image;
}

namespace {

// Dónde empieza cada trozo a lo largo de un eje de `n` latentes: paso `size − overlap`, y el
// último pegado al final para que todos midan lo mismo.
std::vector<uint32_t> tile_starts(uint32_t n, uint32_t size, uint32_t overlap) {
    if (n <= size) return {0};
    std::vector<uint32_t> out;
    for (uint32_t s = 0;; s += size - overlap) {
        if (s + size >= n) {
            out.push_back(n - size);
            return out;
        }
        out.push_back(s);
    }
}

uint32_t tile_overlap(uint32_t tile) { return std::max<uint32_t>(2, tile / 4); }

}  // namespace

uint64_t QImage21Vae::decode_tiled_bytes(uint32_t height, uint32_t width, uint32_t tile) {
    const uint32_t th = std::min(tile, height / scale_), tw = std::min(tile, width / scale_);
    return decode_bytes(th * scale_, tw * scale_);
}

std::vector<float> QImage21Vae::decode_tiled(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width,
                                             uint32_t tile) {
    const uint32_t lh = height / scale_, lw = width / scale_;
    if (tile >= lh && tile >= lw) return decode(engine, latents, height, width);
    if (latents.size() != size_t(z_) * lh * lw) throw std::runtime_error("latentes del VAE de otro tamaño");
    const uint32_t th = std::min(tile, lh), tw = std::min(tile, lw), overlap = tile_overlap(tile);
    const uint32_t ph = th * scale_, pw = tw * scale_, ramp = overlap * scale_;
    const size_t plane = size_t(height) * width;
    const uint32_t channels = out_channels_;
    std::vector<float> image(size_t(channels) * plane, 0.0f), weight(plane, 0.0f), crop(size_t(z_) * th * tw), wy(ph), wx(pw);
    // Peso de un píxel del trozo: 1 por dentro y una rampa hacia el borde que comparte con otro.
    const auto ramp_weights = [&](std::vector<float>& w, uint32_t start, uint32_t size, uint32_t total) {
        for (uint32_t p = 0; p < w.size(); ++p) {
            float v = 1.0f;
            if (start > 0) v = std::min(v, (p + 0.5f) / ramp);
            if (start + size < total) v = std::min(v, (w.size() - p - 0.5f) / ramp);
            w[p] = v;
        }
    };
    for (const uint32_t y0 : tile_starts(lh, th, overlap)) {
        ramp_weights(wy, y0, th, lh);
        for (const uint32_t x0 : tile_starts(lw, tw, overlap)) {
            ramp_weights(wx, x0, tw, lw);
            for (uint32_t c = 0; c < z_; ++c)
                for (uint32_t y = 0; y < th; ++y)
                    std::copy_n(latents.data() + (size_t(c) * lh + y0 + y) * lw + x0, tw, crop.data() + (size_t(c) * th + y) * tw);
            const std::vector<float> part = decode(engine, crop, ph, pw);
            for (uint32_t y = 0; y < ph; ++y)
                for (uint32_t x = 0; x < pw; ++x) {
                    const float w = wy[y] * wx[x];
                    const size_t to = size_t(y0 * scale_ + y) * width + x0 * scale_ + x;
                    weight[to] += w;
                    for (uint32_t c = 0; c < channels; ++c) image[c * plane + to] += w * part[(size_t(c) * ph + y) * pw + x];
                }
        }
    }
    for (size_t i = 0; i < plane; ++i)
        for (uint32_t c = 0; c < channels; ++c) image[c * plane + i] /= weight[i];
    return image;
}

std::vector<uint8_t> QImage21Vae::to_alpha8(const std::vector<float>& image, uint32_t height, uint32_t width) {
    const size_t P = size_t(height) * width;
    if (image.size() < 4 * P) throw std::runtime_error("imagen de otro tamaño");
    std::vector<uint8_t> alpha(P);
    for (size_t p = 0; p < P; ++p) alpha[p] = uint8_t(std::lround(std::clamp(image[3 * P + p] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
    return alpha;
}

std::vector<uint8_t> QImage21Vae::to_rgb8(const std::vector<float>& image, uint32_t height, uint32_t width) {
    const size_t P = size_t(height) * width;
    if (image.size() < 3 * P) throw std::runtime_error("imagen de otro tamaño");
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
