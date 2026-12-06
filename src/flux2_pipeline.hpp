// Generación de imagen con FLUX.2 [klein] de principio a fin: prompt → codificador → DiT (Euler
// de flujo) → VAE → RGB. Es lo que hace Flux2KleinPipeline de diffusers para texto a imagen.
//
// Memoria: si el codificador y el DiT no caben a la vez en la VRAM (en FP16 son 6,2 + 7,75 GB), el
// codificador se carga para cada prompt y se libera antes de subir el DiT. El VAE se queda.
#pragma once

#include "engine.hpp"
#include "flux2_dit.hpp"
#include "flux2_text_encoder.hpp"
#include "flux2_vae.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

struct Flux2Request {
    std::string prompt;
    uint32_t width = 1024, height = 1024;   // múltiplos de 16
    uint32_t steps = 0;                     // 0: los del HNF (image_default_steps)
    uint64_t seed = 0;
};

struct Flux2Image {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;               // alto × ancho × 3, fila a fila
    uint32_t prompt_tokens = 0, steps = 0;
    double encode_ms = 0, denoise_ms = 0, decode_ms = 0;   // cada fase con sus cargas
    double steps_ms = 0;                                    // solo los pasos del DiT
    uint32_t loads = 0;                                     // bloques del HNF cargados en esta imagen
};

class Flux2Pipeline {
public:
    // Abre el HNF (lanza si no es de FLUX.2).
    void open(Engine& engine, const std::string& path);
    Flux2Image generate(Engine& engine, const Flux2Request& request);
    // El texto del prompt con la plantilla del chat (turno de usuario, sin razonar), como el pipeline.
    std::string templated(const std::string& prompt) const;

private:
    void ensure(Engine& engine, BlockID block);
    uint32_t loads_ = 0;
    void drop(Engine& engine, BlockID block);

    HnfLoader loader_;
    ModelConfig config_;
    Flux2TextEncoder encoder_;
    Flux2Dit dit_;
    Flux2Vae vae_;
    bool encoder_ready_ = false;
    uint32_t dit_h_ = 0, dit_w_ = 0, vae_h_ = 0, vae_w_ = 0;
};

}  // namespace helios
