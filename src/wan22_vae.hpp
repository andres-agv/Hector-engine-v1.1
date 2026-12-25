// El decodificador del VAE de Wan 2.1, que usa Wan 2.2 A14B: latentes → cuadros RGB.
//
// Es causal en el tiempo: cada convolución 3×3×3 mira el cuadro actual y los dos anteriores. Un cuadro
// latente da cuatro de vídeo (dos aumentos temporales ×2), salvo el primero, que da uno.
//
// La referencia lo pasa por tandas (1, 2 y 4 cuadros según la altura de la red) guardando los dos
// últimos de cada convolución. Aquí va de cuadro en cuadro y en profundidad: el aumento temporal da
// dos cuadros y el primero llega hasta el final antes de que empiece el segundo. Como todo es causal,
// el resultado es el mismo, y en la VRAM solo hay un cuadro de activaciones más lo que recuerda cada
// convolución (dos cuadros de su entrada, ya normalizada, en FP16).
//
// El bloque autoencoder del HNF tiene que estar cargado.
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"

#include <cuda_fp16.h>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace helios {

class Wan22Vae {
public:
    // Un cuadro del vídeo: su número y RGB de 8 bits, fila a fila.
    using OnFrame = std::function<void(uint32_t, const std::vector<uint8_t>&)>;

    void prepare(Engine& engine, const ModelConfig& config);
    void release(Engine& engine);

    // Latentes del DiT [z, frames, height, width] (normalizados) → 4·(frames − 1) + 1 cuadros de
    // 8·height × 8·width, en orden.
    void decode(Engine& engine, const std::vector<float>& latents, uint32_t frames, uint32_t height, uint32_t width, const OnFrame& on_frame);
    // VRAM que reserva decode() para latentes de height × width.
    uint64_t decode_bytes(uint32_t height, uint32_t width);

    uint32_t scale() const { return scale_; }
    uint32_t scale_temporal() const { return scale_temporal_; }

private:
    struct Act { size_t offset = 0, floats = 0; };
    Act alloc(size_t floats);
    void free(const Act& a);
    float* at(const Act& a) const { return arena_ + a.offset; }
    const half* f16(const std::string& name) const;
    // Lo que recuerda una capa: `elements` por cuadro, dos cuadros; a cero al empezar un vídeo.
    void* memory(const std::string& name, size_t elements, size_t element_bytes);

    // Convolución causal 3×3×3 con su memoria; con `norm`, tras la norma RMS y SiLU.
    void conv3(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, bool accumulate,
               const std::string& norm = "");
    void conv2(const Act& x, const Act& out, const std::string& prefix, int in_channels, int out_channels, int h, int w, int kernel,
               int mode, bool accumulate);
    Act resnet(const Act& x, const std::string& prefix, int in_channels, int out_channels, int h, int w);
    void attention(const Act& x, const std::string& prefix, int channels, int h, int w);
    // Un cuadro desde el bloque de subida `block` hasta la salida (`first`: el primer cuadro latente).
    void up(Act x, size_t block, int h, int w, bool first);
    void run_frame(const float* latents, uint32_t frame, uint32_t height, uint32_t width);
    void plan(uint32_t height, uint32_t width);

    Engine* engine_ = nullptr;
    cudaStream_t stream_ = nullptr;
    uint32_t z_ = 0, base_ = 0, res_blocks_ = 0, scale_ = 0, scale_temporal_ = 0;
    std::vector<uint32_t> mult_;
    std::vector<bool> temporal_up_;
    std::vector<int> dims_;
    std::vector<float> mean_, std_;

    bool dry_ = false;   // solo cuenta: coloca igual y no calcula
    std::vector<std::pair<size_t, size_t>> free_;
    size_t top_ = 0, peak_ = 0, memory_bytes_ = 0, widest_input_ = 0;
    std::map<std::string, size_t> memories_;   // nombre → bytes
    float *arena_ = nullptr, *pixel_scale_ = nullptr, *scores_ = nullptr, *weight32_ = nullptr;
    half* input_ = nullptr;
    void* workspace_ = nullptr;
    uint32_t height_ = 0, width_ = 0, next_ = 0;
    const OnFrame* on_frame_ = nullptr;
    std::vector<float> host_;
};

}  // namespace helios
