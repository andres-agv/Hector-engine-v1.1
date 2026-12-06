// El decodificador VAE de FLUX.2 [klein]: de los latentes del DiT a la imagen RGB.
//
// Los latentes empaquetados [tokens, 128] se desempaquetan, se les deshace la normalización por
// lotes del VAE (bn.running_mean/var) y se desparchean 2×2 a [32, H/8, W/8]. El decodificador es el
// AutoencoderKL de diffusers: post_quant_conv 1×1, conv_in, bloque medio (resnet, atención de una
// cabeza, resnet), cuatro bloques de subida de tres resnets con aumento ×2 salvo el último, y
// GroupNorm + SiLU + conv_out. Va entero en FP32 (diffusers lo marca con force_upcast); los pesos
// se pasan a FP32 al preparar.
//
// El bloque autoencoder del HNF tiene que estar cargado (load_block(BLOCK_AUTOENCODER)).
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class Flux2Vae {
public:
    // Para imágenes de height × width píxeles (múltiplos de 16).
    void prepare(Engine& engine, const ModelConfig& config, uint32_t height, uint32_t width);
    // Quita los búferes de prepare (para otro tamaño); las copias FP32 de los pesos se quedan.
    void release(Engine& engine);
    // Lo que reserva prepare para ese tamaño (sin contar los pesos), para decidir si cabe.
    static uint64_t working_bytes(const ModelConfig& config, uint32_t height, uint32_t width);

    // Latentes empaquetados del DiT [(height/16)·(width/16), 4·latent_channels] → [latent_channels,
    // height/8, width/8], como hace el pipeline antes de decodificar.
    std::vector<float> unpack(const std::vector<float>& packed) const;

    // [latent_channels, height/8, width/8] → imagen [3, height, width] en [−1, 1] aproximadamente.
    std::vector<float> decode(Engine& engine, const std::vector<float>& latents);

    // La imagen decodificada a RGB de 8 bits (x/2 + 0.5, recortado), fila a fila.
    static std::vector<uint8_t> to_rgb8(const std::vector<float>& image, uint32_t height, uint32_t width);

private:
    const float* f32(const std::string& name) const;
    const half* f16(const std::string& name) const;
    void group_norm(const float* x, float* out, int channels, size_t hw, const std::string& prefix, bool silu);
    void conv(const float* x, float* out, const std::string& prefix, int in_channels, int out_channels, int h, int w, int kernel,
              bool upsample, bool accumulate);
    float* resnet(float* x, float* t, float* y, const std::string& prefix, int in_channels, int out_channels, int h, int w);

    Engine* engine_ = nullptr;
    uint32_t height_ = 0, width_ = 0, latent_channels_ = 0, groups_ = 0, layers_ = 0, patch_ = 0, scale_ = 0;
    std::vector<uint32_t> blocks_;
    std::vector<float> bn_mean_, bn_std_;
    float* buffers_[3] = {};
    float* workspace_ = nullptr;
    size_t workspace_floats_ = 0;
    double* partial_ = nullptr;
    half* tokens_[4] = {};
    cudaStream_t stream_ = nullptr;
};

}  // namespace helios
