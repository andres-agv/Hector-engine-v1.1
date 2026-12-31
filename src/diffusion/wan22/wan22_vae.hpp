// El VAE de Wan 2.1, que usa Wan 2.2 A14B: latentes → cuadros RGB y, para partir de una foto, foto → latentes.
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
// El codificador (src/diffusion/wan22/wan22_vae_encode.cpp) va igual, al revés: cada reducción temporal espera a tener dos
// cuadros, y el primero pasa solo. Solo lo traen los HNF de imagen a vídeo.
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

    // La foto ([3, 8·height, 8·width], de −1 a 1) como primer cuadro de un vídeo con el resto a cero (gris) →
    // latentes normalizados [z, frames, height, width]. `on_frame`, opcional: los cuadros latentes hechos.
    std::vector<float> encode_photo(Engine& engine, const std::vector<float>& rgb, uint32_t frames, uint32_t height, uint32_t width,
                                    const std::function<void(uint32_t)>& on_frame = {});
    uint64_t encode_bytes(uint32_t height, uint32_t width);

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
    // Un cuadro (nulo: a cero) por el codificador, desde el nivel `level`. Deja en encoded_ los latentes del
    // cuadro latente que complete, si completa alguno.
    void down(Act x, size_t level, int h, int w, bool first);
    void run_photo_frame(const float* rgb, bool first, uint32_t height, uint32_t width);
    // Pasada en seco: el tamaño del arena y las memorias.
    void plan(uint32_t height, uint32_t width, bool encode);
    uint64_t planned_bytes(uint32_t height, uint32_t width) const;
    // Reserva lo planeado si cambia el tamaño o el sentido, y vacía las memorias.
    void reserve(Engine& engine, uint32_t height, uint32_t width, bool encode);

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
    bool encoding_ = false;
    std::map<std::string, bool> waiting_;   // las reducciones temporales con un cuadro a la espera de pareja
    std::vector<float> encoded_;
    const OnFrame* on_frame_ = nullptr;
    std::vector<float> host_;
};

}  // namespace helios
