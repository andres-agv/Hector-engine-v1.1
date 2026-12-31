// El codificador del VAE de Wan 2.1, para partir de una foto (Wan 2.2 I2V). La clase, en wan22_vae.hpp.
#include "wan22_vae.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace helios {
namespace {

constexpr int kRgb = 3;

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("VAE de Wan 2.2: ") + where + ": " + cudaGetErrorString(error));
}

}  // namespace

// Los bloques van numerados seguidos: por nivel, sus resnets y, salvo en el último, la reducción.
void Wan22Vae::down(Act x, size_t level, int h, int w, bool first) {
    const size_t levels = mult_.size();
    const int Z = int(z_), out = int(base_ * mult_[level]), in = level ? int(base_ * mult_[level - 1]) : int(base_);
    size_t index = level * (res_blocks_ + 1);
    const auto block = [&](size_t i) { return "vae.encoder.down_blocks." + std::to_string(i); };
    for (uint32_t r = 0; r < res_blocks_; ++r, ++index) x = resnet(x, block(index), r == 0 ? in : out, out, h, w);
    if (level + 1 == levels) {
        x = resnet(x, "vae.encoder.mid_block.resnets.0", out, out, h, w);
        attention(x, "vae.encoder.mid_block.attentions.0", out, h, w);
        x = resnet(x, "vae.encoder.mid_block.resnets.1", out, out, h, w);
        const size_t plane = size_t(h) * w;
        const Act both = alloc(2 * Z * plane), moments = alloc(both.floats);
        conv3(x, both, "vae.encoder.conv_out", out, 2 * Z, h, w, false, "vae.encoder.norm_out");
        conv2(both, moments, "vae.quant_conv", 2 * Z, 2 * Z, h, w, 1, 0, false);
        free(x);
        free(both);
        if (!dry_) {   // la media de la distribución: la primera mitad
            encoded_.resize(Z * plane);
            need(cudaMemcpyAsync(encoded_.data(), at(moments), encoded_.size() * 4, cudaMemcpyDeviceToHost, stream_), "bajar latentes");
            need(cudaStreamSynchronize(stream_), "codificar");
        }
        free(moments);
        return;
    }
    const std::string sampler = block(index);
    const size_t plane = size_t(out) * (h / 2) * (w / 2);
    Act y = alloc(plane);
    conv2(x, y, sampler + ".resample.1", out, out, h / 2, w / 2, 3, 2, false);
    free(x);
    if (!temporal_up_[levels - 2 - level]) return down(y, level + 1, h / 2, w / 2, first);

    // time_conv, 3×1×1 con paso 2 en el tiempo: el último cuadro de antes y los dos nuevos dan uno. La memoria
    // guarda [el último, el que espera pareja]. El primer cuadro del vídeo pasa sin tocar.
    float* past = static_cast<float*>(memory(sampler + ".time_conv", plane, sizeof(float)));
    const auto copy = [&](float* to, const float* from) {
        need(cudaMemcpyAsync(to, from, plane * 4, cudaMemcpyDeviceToDevice, stream_), "tiempo");
    };
    if (first) {
        if (!dry_) copy(past, at(y));
        return down(y, level + 1, h / 2, w / 2, true);
    }
    bool& waiting = waiting_[sampler];
    if (!dry_ && !waiting) {
        copy(past + plane, at(y));
        waiting = true;
        free(y);
        return;
    }
    waiting = false;
    const Act joined = alloc(3 * plane);
    if (!dry_) {
        copy(at(joined), past);
        copy(at(joined) + plane, past + plane);
        copy(at(joined) + 2 * plane, at(y));
        copy(past, at(y));
    }
    free(y);
    y = alloc(plane);
    conv2(joined, y, sampler + ".time_conv", 3 * out, out, h / 2, w / 2, 1, 0, false);
    free(joined);
    down(y, level + 1, h / 2, w / 2, false);
}

void Wan22Vae::run_photo_frame(const float* rgb, bool first, uint32_t height, uint32_t width) {
    const int h = int(height * scale_), w = int(width * scale_);
    const Act image = alloc(size_t(kRgb) * h * w);
    if (!dry_) {
        if (rgb) need(cudaMemcpyAsync(at(image), rgb, image.floats * 4, cudaMemcpyHostToDevice, stream_), "subir la foto");
        else need(cudaMemsetAsync(at(image), 0, image.floats * 4, stream_), "cuadro vacío");
    }
    const Act x = alloc(size_t(base_) * h * w);
    conv3(image, x, "vae.encoder.conv_in", kRgb, int(base_), h, w, false);
    free(image);
    down(x, 0, h, w, first);
}

uint64_t Wan22Vae::encode_bytes(uint32_t height, uint32_t width) {
    plan(height, width, true);
    return planned_bytes(height, width);
}

std::vector<float> Wan22Vae::encode_photo(Engine& engine, const std::vector<float>& rgb, uint32_t frames, uint32_t height, uint32_t width,
                                          const std::function<void(uint32_t)>& on_frame) {
    const size_t P = size_t(height) * width;
    if (!frames || !P || rgb.size() != kRgb * P * scale_ * scale_) throw std::runtime_error("foto de otro tamaño");
    if (!engine.tensors().exists("vae.encoder.conv_in.weight")) throw std::runtime_error("el HNF no trae el codificador del VAE");
    reserve(engine, height, width, true);
    waiting_.clear();
    std::vector<float> out(size_t(z_) * frames * P);
    for (uint32_t f = 0; f < frames; ++f) {
        encoded_.clear();
        for (uint32_t i = 0; i < (f ? scale_temporal_ : 1); ++i) {
            free_.clear();
            top_ = 0;
            run_photo_frame(f ? nullptr : rgb.data(), f == 0, height, width);
        }
        if (encoded_.size() != size_t(z_) * P) throw std::runtime_error("VAE de Wan 2.2: el cuadro latente no ha salido");
        for (uint32_t c = 0; c < z_; ++c)
            for (size_t p = 0; p < P; ++p) out[(size_t(c) * frames + f) * P + p] = (encoded_[c * P + p] - mean_[c]) / std_[c];
        if (on_frame) on_frame(f + 1);
    }
    return out;
}

}  // namespace helios
