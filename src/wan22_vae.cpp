#include "wan22_vae.hpp"

#include "kernels.hpp"
#include "kernels_wan22.hpp"
#include "qimage21_vae.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr size_t kWorkspaceBytes = size_t(256) << 20;   // el im2col, por franjas
constexpr int kOut = 3;

// Consultas de la atención que se hacen a la vez: las que dejan la tabla de puntuaciones (P claves en
// FP32 por consulta) en 160 MiB. A 832×480 caben todas; a 1280×720 pediría 791 y va en cinco tandas.
// HELIOS_WAN_VAE_TROZO_MB lo cambia (para las pruebas).
size_t attention_rows(size_t P) {
    const char* custom = std::getenv("HELIOS_WAN_VAE_TROZO_MB");
    const size_t mib = custom && *custom ? size_t(std::strtoull(custom, nullptr, 10)) : 160;
    return std::clamp<size_t>((mib << 20) / (P * sizeof(float)), 1, P);
}

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("VAE de Wan 2.2: ") + where + ": " + cudaGetErrorString(error));
}

template <typename T> std::vector<T> listed(const std::string& text) {
    std::vector<T> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) values.push_back(T(std::stod(item)));
    return values;
}

}  // namespace

const half* Wan22Vae::f16(const std::string& name) const {
    const TensorInfo* t = engine_->tensors().get(name);
    if (!t || t->dtype != dtype::FP16()) throw std::runtime_error("VAE de Wan 2.2: falta " + name + " en FP16");
    return static_cast<const half*>(t->ptr);
}

void Wan22Vae::prepare(Engine& engine, const ModelConfig& config) {
    engine_ = &engine;
    stream_ = engine.config().stream;
    if (config.get<std::string>("video_family", "") != "wan22") throw std::runtime_error("el HNF no es de Wan 2.2");
    z_ = uint32_t(config.get<int64_t>("vae_latent_channels", 0));
    base_ = uint32_t(config.get<int64_t>("vae_base_dim", 0));
    res_blocks_ = uint32_t(config.get<int64_t>("vae_res_blocks", 0));
    scale_ = uint32_t(config.get<int64_t>("vae_scale", 0));
    scale_temporal_ = uint32_t(config.get<int64_t>("vae_scale_temporal", 0));
    mult_ = listed<uint32_t>(config.get<std::string>("vae_dim_mult", ""));
    mean_ = listed<float>(config.get<std::string>("vae_latents_mean", ""));
    std_ = listed<float>(config.get<std::string>("vae_latents_std", ""));
    temporal_up_.clear();
    uint32_t times = 1;
    for (int v : listed<int>(config.get<std::string>("vae_temporal_downsample", ""))) {
        temporal_up_.insert(temporal_up_.begin(), v != 0);   // el decodificador va al revés que el codificador
        times *= v ? 2 : 1;
    }
    if (!z_ || !base_ || !res_blocks_ || mult_.empty() || temporal_up_.size() + 1 != mult_.size() || mean_.size() != z_ || std_.size() != z_ ||
        scale_ != (1u << (mult_.size() - 1)) || scale_temporal_ != times)
        throw std::runtime_error("la configuración del VAE de Wan 2.2 no es la que se conoce");
    dims_ = {int(base_ * mult_.back())};
    for (size_t i = mult_.size(); i-- > 0;) dims_.push_back(int(base_ * mult_[i]));
}

// Primer hueco libre en el que quepa; si no, encima de todo. La pasada en seco hace las mismas
// colocaciones y el pico de top_ es el tamaño del arena.
Wan22Vae::Act Wan22Vae::alloc(size_t floats) {
    for (auto hole = free_.begin(); hole != free_.end(); ++hole) {
        if (hole->second < floats) continue;
        const Act a{hole->first, floats};
        hole->first += floats;
        hole->second -= floats;
        if (hole->second == 0) free_.erase(hole);
        return a;
    }
    const Act a{top_, floats};
    top_ += floats;
    if (!dry_ && top_ > peak_) throw std::runtime_error("VAE de Wan 2.2: el arena se queda corto");
    peak_ = std::max(peak_, top_);
    return a;
}

void Wan22Vae::free(const Act& a) {
    free_.push_back({a.offset, a.floats});
    std::sort(free_.begin(), free_.end());
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto& hole : free_) {
        if (!merged.empty() && merged.back().first + merged.back().second == hole.first) merged.back().second += hole.second;
        else merged.push_back(hole);
    }
    if (!merged.empty() && merged.back().first + merged.back().second == top_) {
        top_ = merged.back().first;
        merged.pop_back();
    }
    free_ = merged;
}

void* Wan22Vae::memory(const std::string& name, size_t elements, size_t element_bytes) {
    const std::string full = "_wanv.mem." + name;
    if (dry_) {
        memories_[full] = 2 * elements * element_bytes;
        return nullptr;
    }
    return engine_->tensors().get(full)->ptr;
}

void Wan22Vae::conv3(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, bool accumulate,
                     const std::string& norm) {
    const size_t hw = size_t(h) * w, elements = size_t(in_channels) * hw;
    half* past = static_cast<half*>(memory(prefix, elements, sizeof(half)));   // [el anterior al anterior, el anterior]
    if (dry_) {
        widest_input_ = std::max(widest_input_, elements);
        return;
    }
    if (!norm.empty()) kernels::launch_vae_rms_scale(at(x), in_channels, hw, pixel_scale_, stream_);
    kernels::launch_wan_vae_input(at(x), norm.empty() ? nullptr : f16(norm + ".gamma"), pixel_scale_, input_, in_channels, hw, stream_);
    const half* frames[3] = {past, past + elements, input_};
    kernels::launch_wan_vae_conv3(frames, f16(prefix + ".weight"), f16(prefix + ".bias"), at(out), in_channels, out_channels, h, w, accumulate,
                                  workspace_, kWorkspaceBytes, stream_);
    need(cudaMemcpyAsync(past, past + elements, elements * 2, cudaMemcpyDeviceToDevice, stream_), "recordar");
    need(cudaMemcpyAsync(past + elements, input_, elements * 2, cudaMemcpyDeviceToDevice, stream_), "recordar");
}

void Wan22Vae::conv2(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, int kernel,
                     int mode, bool accumulate) {
    if (dry_) return;
    kernels::launch_vae_conv(at(x), f16(prefix + ".weight"), f16(prefix + ".bias"), at(out), in_channels, out_channels, h, w, kernel, mode,
                             accumulate, workspace_, kWorkspaceBytes, weight32_, stream_);
}

// Libera la entrada y devuelve la salida (la misma si no cambian los canales).
Wan22Vae::Act Wan22Vae::resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w) {
    const size_t floats = size_t(out_channels) * h * w;
    const Act t = alloc(floats);
    conv3(x, t, prefix + ".conv1", in_channels, out_channels, h, w, false, prefix + ".norm1");
    Act y = x;
    if (in_channels != out_channels) {
        y = alloc(floats);
        conv2(x, y, prefix + ".conv_shortcut", in_channels, out_channels, h, w, 1, 0, false);
        free(x);
    }
    conv3(t, y, prefix + ".conv2", out_channels, out_channels, h, w, true, prefix + ".norm2");
    free(t);
    return y;
}

// Una cabeza sobre los píxeles del cuadro; se suma a la entrada.
void Wan22Vae::attention(const Act& x, const std::string& prefix, int channels, int h, int w) {
    const size_t P = size_t(h) * w, plane = size_t(channels) * P;
    const Act t = alloc(plane), qkv = alloc(3 * plane);
    if (!dry_) {
        kernels::launch_vae_rms_scale(at(x), channels, P, pixel_scale_, stream_);
        kernels::launch_vae_rms_apply(at(x), pixel_scale_, f16(prefix + ".norm.gamma"), at(t), channels, P, stream_);
    }
    conv2(t, qkv, prefix + ".to_qkv", channels, 3 * channels, h, w, 1, 0, false);
    if (!dry_) kernels::launch_vae_attention_f32(at(qkv), at(qkv) + plane, at(qkv) + 2 * plane, at(t), int(P), channels, scores_, stream_,
                                                     int(attention_rows(P)));
    conv2(t, x, prefix + ".proj", channels, channels, h, w, 1, 0, true);
    free(qkv);
    free(t);
}

void Wan22Vae::up(Act x, size_t block, int h, int w, bool first) {
    const size_t blocks = dims_.size() - 1, hw = size_t(h) * w;
    if (block == blocks) {
        const Act rgb = alloc(kOut * hw);
        conv3(x, rgb, "vae.decoder.conv_out", dims_.back(), kOut, h, w, false, "vae.decoder.norm_out");
        free(x);
        if (!dry_) {
            host_.resize(rgb.floats);
            need(cudaMemcpyAsync(host_.data(), at(rgb), host_.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar cuadro");
            need(cudaStreamSynchronize(stream_), "decodificar");
            (*on_frame_)(next_, QImage21Vae::to_rgb8(host_, uint32_t(h), uint32_t(w)));
        }
        free(rgb);
        ++next_;
        return;
    }
    // Cada aumento deja la mitad de canales: los bloques tras el primero entran con la mitad de dims.
    const int in = block > 0 ? dims_[block] / 2 : dims_[block], out = dims_[block + 1];
    const std::string b = "vae.decoder.up_blocks." + std::to_string(block);
    for (uint32_t r = 0; r <= res_blocks_; ++r) x = resnet(x, b + ".resnets." + std::to_string(r), r == 0 ? in : out, out, h, w);
    if (block + 1 == blocks) return up(x, block + 1, h, w, first);

    const std::string sampler = b + ".upsamplers.0";
    const auto widen = [&](const Act& frame) {   // ×2 por el vecino más cercano y conv 3×3 a la mitad de canales
        const Act y = alloc(size_t(out / 2) * 4 * hw);
        conv2(frame, y, sampler + ".resample.1", out, out / 2, 2 * h, 2 * w, 3, 1, false);
        return y;
    };
    // El primer cuadro latente no pasa por el aumento temporal, ni queda en su memoria.
    if (!temporal_up_[block] || first) {
        const Act y = widen(x);
        free(x);
        return up(y, block + 1, 2 * h, 2 * w, first);
    }
    // time_conv, 3×1×1: los dos anteriores y el actual, seguidos, son una 1×1 de 3·C canales; da los
    // dos cuadros, uno detrás de otro.
    const size_t plane = size_t(out) * hw;
    float* past = static_cast<float*>(memory(sampler + ".time_conv", plane, sizeof(float)));
    const Act joined = alloc(3 * plane);
    if (!dry_) {
        need(cudaMemcpyAsync(at(joined), past, 2 * plane * 4, cudaMemcpyDeviceToDevice, stream_), "tiempo");
        need(cudaMemcpyAsync(at(joined) + 2 * plane, at(x), plane * 4, cudaMemcpyDeviceToDevice, stream_), "tiempo");
        need(cudaMemcpyAsync(past, at(joined) + plane, 2 * plane * 4, cudaMemcpyDeviceToDevice, stream_), "tiempo");
    }
    free(x);
    const Act pair = alloc(2 * plane);
    conv2(joined, pair, sampler + ".time_conv", 3 * out, 2 * out, h, w, 1, 0, false);
    free(joined);
    const Act one{pair.offset, plane}, two{pair.offset + plane, plane};
    Act y = widen(one);
    free(one);
    up(y, block + 1, 2 * h, 2 * w, false);
    y = widen(two);
    free(two);
    up(y, block + 1, 2 * h, 2 * w, false);
}

void Wan22Vae::run_frame(const float* latents, uint32_t frame, uint32_t height, uint32_t width) {
    const int h = int(height), w = int(width), Z = int(z_), D = dims_[0];
    const Act z = alloc(size_t(Z) * h * w), q = alloc(z.floats);
    if (!dry_) need(cudaMemcpyAsync(at(z), latents, z.floats * 4, cudaMemcpyHostToDevice, stream_), "subir latentes");
    conv2(z, q, "vae.post_quant_conv", Z, Z, h, w, 1, 0, false);
    free(z);
    Act x = alloc(size_t(D) * h * w);
    conv3(q, x, "vae.decoder.conv_in", Z, D, h, w, false);
    free(q);
    x = resnet(x, "vae.decoder.mid_block.resnets.0", D, D, h, w);
    attention(x, "vae.decoder.mid_block.attentions.0", D, h, w);
    x = resnet(x, "vae.decoder.mid_block.resnets.1", D, D, h, w);
    up(x, 0, h, w, frame == 0);
}

// Pasada en seco de un cuadro que no es el primero: el tamaño del arena y las memorias.
void Wan22Vae::plan(uint32_t height, uint32_t width, bool encode) {
    free_.clear();
    memories_.clear();
    top_ = peak_ = widest_input_ = 0;
    dry_ = true;
    if (encode) run_photo_frame(nullptr, false, height, width);
    else run_frame(nullptr, 1, height, width);
    dry_ = false;
    memory_bytes_ = 0;
    for (const auto& m : memories_) memory_bytes_ += m.second;
}

uint64_t Wan22Vae::planned_bytes(uint32_t height, uint32_t width) const {
    const uint64_t P = uint64_t(height) * width;
    return 4 * (uint64_t(peak_) + P * scale_ * scale_ + P * attention_rows(P)) + 2 * uint64_t(widest_input_) + memory_bytes_ + kWorkspaceBytes;
}

uint64_t Wan22Vae::decode_bytes(uint32_t height, uint32_t width) {
    plan(height, width, false);
    return planned_bytes(height, width);
}

void Wan22Vae::release(Engine& engine) {
    for (const std::string& name : engine.tensors().names())
        if (name.rfind("_wanv.", 0) == 0) engine.tensors().remove(name);
    arena_ = pixel_scale_ = scores_ = weight32_ = nullptr;
    input_ = nullptr;
    workspace_ = nullptr;
    height_ = width_ = 0;
}

void Wan22Vae::reserve(Engine& engine, uint32_t height, uint32_t width, bool encode) {
    if (&engine != engine_) throw std::runtime_error("VAE de Wan 2.2: otro motor");
    const size_t P = size_t(height) * width;
    auto& tensors = engine.tensors();
    plan(height, width, encode);
    if (height_ != height || width_ != width || encoding_ != encode) {
        release(engine);
        const auto floats = [&](const char* name, size_t count) {
            tensors.allocate_and_register(name, {uint32_t(count)}, dtype::FP32());
            return static_cast<float*>(tensors.get(name)->ptr);
        };
        arena_ = floats("_wanv.arena", peak_);
        pixel_scale_ = floats("_wanv.pixel_scale", P * scale_ * scale_);
        scores_ = floats("_wanv.scores", P * attention_rows(P));
        workspace_ = floats("_wanv.workspace", kWorkspaceBytes / 4);
        input_ = reinterpret_cast<half*>(floats("_wanv.input", (widest_input_ + 1) / 2));
        size_t largest = 0;
        for (const std::string& name : tensors.names())
            if (name.rfind("vae.", 0) == 0) largest = std::max(largest, tensors.get(name)->numel());
        weight32_ = floats("_wanv.weight32", largest);
        for (const auto& m : memories_) floats(m.first.c_str(), (m.second + 3) / 4);
        height_ = height;
        width_ = width;
        encoding_ = encode;
    }
    for (const auto& m : memories_) need(cudaMemsetAsync(tensors.get(m.first)->ptr, 0, m.second, stream_), "vaciar la memoria");
}

void Wan22Vae::decode(Engine& engine, const std::vector<float>& latents, uint32_t frames, uint32_t height, uint32_t width,
                      const OnFrame& on_frame) {
    const size_t P = size_t(height) * width;
    if (!frames || !P || latents.size() != size_t(z_) * frames * P) throw std::runtime_error("latentes del VAE de otro tamaño");
    reserve(engine, height, width, false);
    on_frame_ = &on_frame;
    next_ = 0;
    std::vector<float> one(size_t(z_) * P);
    for (uint32_t f = 0; f < frames; ++f) {
        for (uint32_t c = 0; c < z_; ++c)
            for (size_t p = 0; p < P; ++p) one[c * P + p] = latents[(size_t(c) * frames + f) * P + p] * std_[c] + mean_[c];
        free_.clear();
        top_ = 0;
        run_frame(one.data(), f, height, width);
    }
    on_frame_ = nullptr;
}

}  // namespace helios
