// Generación de imagen con FLUX.2 [klein] de principio a fin: prompt → codificador → DiT (Euler
// de flujo) → VAE → RGB. Es lo que hace Flux2KleinPipeline de diffusers, para texto a imagen y para
// editar a partir de fotos de referencia (que pasan por el codificador del VAE y entran en el DiT
// detrás de la imagen).
//
// Memoria: todo se queda cargado si cabe. Si no, en este orden: el DiT suelta sus búferes de
// trabajo antes del VAE, el codificador de texto se descarga (vuelve con el próximo prompt) y, si
// aun así no cabe, el DiT también. El VAE suelta su arena al terminar cada imagen.
#pragma once

#include "engine.hpp"
#include "flux2_dit.hpp"
#include "flux2_text_encoder.hpp"
#include "flux2_vae.hpp"
#include "hnf_loader.hpp"
#include "image_progress.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

// Una foto RGB de 8 bits, fila a fila.
struct Flux2Picture {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

struct Flux2Request {
    std::string prompt;
    uint32_t width = 0, height = 0;         // múltiplos de 16; 0: los de la primera referencia, o 1024
    uint32_t steps = 0;                     // 0: los del HNF (image_default_steps)
    uint64_t seed = 0;
    std::vector<Flux2Picture> references;   // fotos de referencia (editar); vacío: texto a imagen
    ImageProgress progress;                 // opcional: fases, pasos y cancelación
};

struct Flux2Image {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;               // alto × ancho × 3, fila a fila
    uint32_t prompt_tokens = 0, steps = 0, reference_tokens = 0;
    double encode_ms = 0, reference_ms = 0, denoise_ms = 0, decode_ms = 0;   // cada fase con sus cargas
    double steps_ms = 0;                                                      // solo los pasos del DiT
    uint32_t loads = 0;                                                       // bloques del HNF cargados en esta imagen
    // RAM del sistema que WDDM puso en lugar de VRAM durante la imagen (Windows). Con algo
    // aquí los pasos van decenas de veces más lentos: la tarjeta se quedó corta.
    uint64_t spilled_bytes = 0;
};

class Flux2Pipeline {
public:
    // Abre el HNF (lanza si no es de FLUX.2).
    void open(Engine& engine, const std::string& path);
    Flux2Image generate(Engine& engine, const Flux2Request& request);
    // El texto del prompt con la plantilla del chat (turno de usuario, sin razonar), como el pipeline.
    std::string templated(const std::string& prompt) const;
    // Una referencia como la deja el pipeline: si pasa de 1024² píxeles se reduce a esa área
    // (Lanczos, como Pillow), y se recorta al centro a múltiplos de 16, sin redimensionar.
    static Flux2Picture prepare_reference(const Flux2Picture& picture);

private:
    void ensure(Engine& engine, BlockID block);
    void drop(Engine& engine, BlockID block);
    void release_dit(Engine& engine);
    // Lo mínimo que necesita la imagen cargando las piezas de una en una; lanza al empezar,
    // con un mensaje claro, si ni así cabe en la VRAM que hay.
    void check_fits(Engine& engine, uint64_t dit_work, uint64_t vae_work) const;

    HnfLoader loader_;
    ModelConfig config_;
    Flux2TextEncoder encoder_;
    Flux2Dit dit_;
    Flux2Vae vae_;
    bool encoder_ready_ = false, vae_ready_ = false;
    uint32_t loads_ = 0;
    // Con qué rejillas está preparado el DiT (imagen y referencias); vacío si no lo está.
    std::vector<std::pair<uint32_t, uint32_t>> dit_grids_;
};

}  // namespace helios
