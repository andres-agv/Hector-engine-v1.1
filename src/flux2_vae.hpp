// El VAE de FLUX.2 [klein]: el decodificador (latentes del DiT → imagen) y el codificador (foto de
// referencia → latentes, para editar).
//
// Es el AutoencoderKL de diffusers. Decodificador: post_quant_conv 1×1, conv_in, bloque medio
// (resnet, atención de una cabeza, resnet), cuatro bloques de subida de tres resnets con aumento ×2
// salvo el último, y GroupNorm + SiLU + conv_out. El codificador es el espejo: conv_in, cuatro
// bloques de bajada de dos resnets con reducción ×2 (paso 2, un cero abajo y a la derecha) salvo
// el último, bloque medio, GroupNorm + SiLU + conv_out a 2·latent_channels y quant_conv; la media
// son los primeros latent_channels (sample_mode="argmax" del pipeline).
//
// Las activaciones van en FP32 (diffusers marca el VAE con force_upcast: en FP16 se desborda). Las
// convoluciones con GroupNorm delante lo aplican al leer la entrada y multiplican en FP16 (valores
// normalizados) con los pesos FP16 del HNF; las demás, en TF32. Las activaciones viven en un solo
// arena: la salida de cada paso va al extremo contrario del que ocupa su entrada. Así el pico a
// 1024² es la entrada de 256 canales del último bloque más dos salidas de 128 (2 GB), no tres
// búferes del mayor tamaño (3 GB).
//
// Latentes: el DiT trabaja con los latentes empaquetados [(H/16)·(W/16), 4·latent_channels],
// normalizados con la norma por lotes del VAE (bn.running_mean/var); unpack y el final de encode
// hacen esa conversión.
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
    void prepare(Engine& engine, const ModelConfig& config);
    // Suelta el arena y el espacio de trabajo.
    void release_work(Engine& engine);

    // Lo que reservan decode y encode para una imagen de height × width (múltiplos de 16): para
    // decidir si cabe.
    uint64_t decode_bytes(uint32_t height, uint32_t width);
    uint64_t encode_bytes(uint32_t height, uint32_t width);

    // Latentes empaquetados del DiT → [latent_channels, height/8, width/8], como hace el pipeline
    // antes de decodificar.
    std::vector<float> unpack(const std::vector<float>& packed, uint32_t height, uint32_t width) const;

    // [latent_channels, height/8, width/8] → imagen [3, height, width] en [−1, 1] aproximadamente.
    std::vector<float> decode(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width);
    // Imagen [3, height, width] en [−1, 1] → latentes empaquetados y normalizados, como los de la
    // referencia en el pipeline (_encode_vae_image y _pack_latents).
    std::vector<float> encode(Engine& engine, const std::vector<float>& image, uint32_t height, uint32_t width);

    // La imagen decodificada a RGB de 8 bits (x/2 + 0.5, recortado), fila a fila.
    static std::vector<uint8_t> to_rgb8(const std::vector<float>& image, uint32_t height, uint32_t width);
    // RGB de 8 bits, fila a fila → [3, height, width] en [−1, 1] (x/127.5 − 1).
    static std::vector<float> from_rgb8(const std::vector<uint8_t>& rgb, uint32_t height, uint32_t width);

private:
    // Una activación del arena: dónde está, cuántos floats y en qué extremo.
    struct Act {
        float* ptr = nullptr;
        size_t floats = 0;
        bool top = false;
    };
    // Las salidas de un paso van al extremo contrario de su entrada, una detrás de otra.
    Act place(bool top, size_t offset, size_t floats) const;
    void live(size_t floats);
    const half* f16(const std::string& name) const;
    void conv(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, int kernel,
              int mode, bool accumulate, const std::string& norm = "", bool silu = false);
    Act resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w);
    Act attention(const Act& x, const std::string& prefix, int channels, int h, int w);
    // Recorre la red: en seco (`dry_`) solo apunta el pico del arena.
    Act run_decoder(const std::vector<float>* latents, uint32_t height, uint32_t width);
    Act run_encoder(const std::vector<float>* image, uint32_t height, uint32_t width);
    void ensure_work(Engine& engine, size_t arena_floats);

    Engine* engine_ = nullptr;
    uint32_t latent_channels_ = 0, groups_ = 0, layers_ = 0, patch_ = 0, scale_ = 0;
    std::vector<uint32_t> blocks_;
    std::vector<float> bn_mean_, bn_std_;
    bool dry_ = false;
    size_t peak_ = 0;
    float* arena_ = nullptr;
    size_t arena_floats_ = 0;
    void* workspace_ = nullptr;
    float* weight32_ = nullptr;
    size_t weight_floats_ = 0;
    double* partial_ = nullptr;
    float* affine_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

}  // namespace helios
