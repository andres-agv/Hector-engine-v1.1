// Generación de imagen con Qwen-Image-2.1 (hex-image) de principio a fin: prompt → codificador →
// DiT (Euler de flujo con los sigmas fijos del HNF) → VAE → RGB. Es lo que hace QwenImage21Pipeline
// de diffusers para texto a imagen.
//
// Memoria: todo se queda cargado si cabe. Si no, se turnan: el contexto del prompt se copia aparte
// y el codificador se suelta antes de subir el DiT; antes del VAE se sueltan los búferes del DiT
// y, si aún falta, el DiT.
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "qimage21_dit.hpp"
#include "qimage21_text_encoder.hpp"
#include "qimage21_vae.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

struct QImage21Request {
    std::string prompt;
    uint32_t width = 0, height = 0;   // 0: image_output_resolution (1024); se redondean a múltiplos de 32
    uint64_t seed = 0;
};

struct QImage21Image {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;         // alto × ancho × 3, fila a fila
    uint32_t prompt_tokens = 0, steps = 0;
    double encode_ms = 0, denoise_ms = 0, decode_ms = 0, steps_ms = 0;
    uint32_t loads = 0;
};

class QImage21Pipeline {
public:
    void open(Engine& engine, const std::string& path);
    QImage21Image generate(Engine& engine, const QImage21Request& request);
    // El prompt con la plantilla de texto a imagen del HNF.
    std::string templated(const std::string& prompt) const;

private:
    void ensure(Engine& engine, BlockID block);
    void drop(Engine& engine, BlockID block);
    void release_dit(Engine& engine);

    HnfLoader loader_;
    ModelConfig config_;
    QImage21TextEncoder encoder_;
    QImage21Dit dit_;
    QImage21Vae vae_;
    bool vae_ready_ = false;
    uint32_t loads_ = 0;
    std::vector<uint32_t> dit_shape_;   // prefijo, alto y ancho con los que está preparado el DiT
};

}  // namespace helios
