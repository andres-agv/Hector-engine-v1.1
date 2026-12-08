// El VAE de Qwen-Image-2.1 (hex-image): el decodificador (latentes del DiT → imagen RGBA) y el
// codificador (foto de referencia → latentes, para editar).
//
// Es el AutoencoderKLQwenImage21 de diffusers (tipo Wan) con un solo cuadro, que en la práctica es
// 2D: las convoluciones temporales no corren en el primer fragmento y el atajo de los bloques de
// subida (DupUp3D) se queda con la última de sus copias temporales.
// - post_quant_conv 1×1, conv_in 3×3 a 8·decoder_base_dim canales;
// - bloque medio: resnet, atención de una cabeza, resnet;
// - cinco bloques de subida: tres resnets, aumento ×2 (vecino + conv 3×3) más el atajo DupUp de la
//   entrada, salvo el último;
// - norma RMS + SiLU + conv_out a 4 canales.
// El codificador es el espejo: conv_in (4 → base_dim), cinco bloques de bajada de dos resnets con
// reducción ×2 (paso 2, un cero abajo y a la derecha) y el atajo AvgDown3D de la entrada, bloque
// medio, norma + SiLU + conv_out a 2·z y quant_conv; la media son los primeros z canales.
// Las normas son RMS por píxel sobre los canales (F.normalize · √C · γ). Van dentro del im2col de
// la convolución que les sigue, como factor por píxel. Activaciones FP32 en un arena: la pasada en
// seco hace las mismas colocaciones que la de verdad y da su tamaño.
//
// Qwen-Image-2512 lleva el VAE de Wan 2.1 (AutoencoderKLWan), que es la misma familia con otras
// medidas (`wan21_`): escala 8, cuatro niveles de 96·(1, 2, 4, 4), RGB; cada aumento ×2 deja la
// mitad de canales y no hay atajo DupUp. Sus latentes del DiT van en parches de 2×2 (ver unpack).
// Solo se usa el decodificador.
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

class QImage21Vae {
public:
    void prepare(Engine& engine, const ModelConfig& config);
    void release_work(Engine& engine);
    // Lo que reserva decode para una imagen de height × width (múltiplos de 16).
    uint64_t decode_bytes(uint32_t height, uint32_t width);

    // Latentes empaquetados del DiT [(H/16)·(W/16), z] → [z, H/16, W/16] desnormalizados
    // (latents · std + mean), como el final del pipeline. Wan 2.1: [(H/16)·(W/16), 4·z] →
    // [z, H/8, W/8].
    std::vector<float> unpack(const std::vector<float>& packed, uint32_t height, uint32_t width) const;
    // [z, H/16, W/16] → imagen [4, H, W] (RGBA) en [−1, 1] aproximadamente.
    std::vector<float> decode(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width);
    // Igual, por trozos de `tile` × `tile` latentes (como mucho) que se solapan una cuarta parte y
    // se mezclan en el solape con una rampa lineal, como tiled_decode de diffusers. Para cuando la
    // imagen entera no cabe en la VRAM: la memoria es la de un trozo. Con `tile` mayor o igual que
    // los latentes, es decode(). La atención del bloque medio solo ve su trozo, así que el
    // resultado se aparta un poco del de una pasada; trozos grandes, menos diferencia.
    std::vector<float> decode_tiled(Engine& engine, const std::vector<float>& latents, uint32_t height, uint32_t width,
                                    uint32_t tile);
    // Lo que reserva decode_tiled con trozos de `tile` latentes.
    uint64_t decode_tiled_bytes(uint32_t height, uint32_t width, uint32_t tile);
    uint32_t scale() const { return scale_; }
    // Imagen [in_channels (RGBA), H, W] en [−1, 1] → latentes empaquetados [(H/16)·(W/16), z],
    // normalizados ((media − mean) / std), como _encode_vae_image y _pack_latents del pipeline.
    std::vector<float> encode(Engine& engine, const std::vector<float>& image, uint32_t height, uint32_t width);
    uint64_t encode_bytes(uint32_t height, uint32_t width);
    // RGB de 8 bits y su alfa → RGBA [4, H, W] en [−1, 1]; sin alfa, 1 (una foto opaca, como la
    // convierte el pipeline).
    static std::vector<float> from_rgb8(const std::vector<uint8_t>& rgb, uint32_t height, uint32_t width,
                                        const std::vector<uint8_t>& alpha = {});
    // Los tres primeros canales a RGB de 8 bits (x/2 + 0.5, recortado), fila a fila.
    static std::vector<uint8_t> to_rgb8(const std::vector<float>& image, uint32_t height, uint32_t width);
    // El canal alfa de esa imagen, alto × ancho bytes (255: opaco).
    static std::vector<uint8_t> to_alpha8(const std::vector<float>& image, uint32_t height, uint32_t width);

private:
    struct Act {
        size_t offset = 0, floats = 0;
    };
    Act alloc(size_t floats);
    void free(const Act& a);
    float* at(const Act& a) const { return arena_ + a.offset; }
    const half* f16(const std::string& name) const;
    void conv(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, int kernel,
              int mode, bool accumulate, const std::string& norm = "");
    Act resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w);
    Act attention(const Act& x, const std::string& prefix, int channels, int h, int w);
    Act run_decoder(const std::vector<float>* latents, uint32_t height, uint32_t width);
    Act run_encoder(const std::vector<float>* image, uint32_t height, uint32_t width);
    void ensure_work(Engine& engine, size_t arena_floats, size_t pixels, size_t tokens);

    Engine* engine_ = nullptr;
    uint32_t z_ = 0, base_ = 0, encoder_base_ = 0, res_blocks_ = 0, scale_ = 0, out_channels_ = 0, in_channels_ = 0;
    std::vector<uint32_t> mult_;
    std::vector<bool> temporal_;   // del codificador; el decodificador va al revés
    std::vector<float> mean_, std_;
    bool dry_ = false;
    bool wan21_ = false;   // el VAE de Wan 2.1 (Qwen-Image-2512)
    std::vector<std::pair<size_t, size_t>> free_;   // huecos libres por debajo de top_ (offset, floats)
    size_t top_ = 0, peak_ = 0;
    float* arena_ = nullptr;
    size_t arena_floats_ = 0, pixels_ = 0, tokens_ = 0;
    void* workspace_ = nullptr;
    float* weight32_ = nullptr;
    float* affine_ = nullptr;
    float* pixel_scale_ = nullptr;
    float* scores_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

}  // namespace helios
