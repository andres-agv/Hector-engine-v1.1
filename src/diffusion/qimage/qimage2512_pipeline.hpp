// Generación de imagen con Qwen-Image-2512 Lightning de principio a fin: prompt → codificador
// (texto de Qwen2.5-VL 7B) → DiT de 60 bloques (Euler de flujo con los 8 sigmas fijos del HNF) →
// VAE de Wan 2.1 → RGB. Es QwenImagePipeline de diffusers con true_cfg_scale 1: sin prompt
// negativo y solo de texto a imagen (2512 no edita: no admite fotos de referencia).
//
// Memoria, como hex-image (QImage21Pipeline): los pesos se quedan cargados si caben; si no, el
// contexto del prompt se copia aparte y el codificador se suelta antes del DiT, y antes del VAE se
// sueltan los búferes del DiT y, si aún falta, el DiT. Si el DiT no cabe ni solo, sus bloques se
// quedan en RAM anclada y suben uno a uno (HostWeightStreamer); el codificador, igual por capas.
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "host_weight_streamer.hpp"
#include "qimage21_pipeline.hpp"
#include "qimage2512_dit.hpp"
#include "qimage21_text_encoder.hpp"
#include "qimage21_vae.hpp"
#include "vram_budget.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace helios {

class QImage2512Pipeline {
public:
    void open(Engine& engine, const std::string& path);
    // La petición y el resultado son los de hex-image; `references` tiene que ir vacío y el
    // resultado no trae alfa.
    QImage21Image generate(Engine& engine, const QImage21Request& request);
    // El prompt con la plantilla del HNF (image_prompt_t2i).
    std::string templated(const std::string& prompt) const;
    const ModelConfig& config() const { return config_; }

private:
    void ensure(Engine& engine, BlockID block);
    void drop(Engine& engine, BlockID block);
    void release_dit(Engine& engine);
    void load_dit(Engine& engine, uint64_t work, uint64_t vae_work);
    uint32_t vae_tile(uint32_t height, uint32_t width, uint64_t droppable);
    void load_in_ram(Engine& engine, BlockID block, const std::string& prefix);
    // Codifica el prompt y deja el contexto en su tensor; devuelve sus filas.
    uint32_t encode(Engine& engine, const std::string& prompt, QImage21Image& out);
    // Del ruido a los latentes limpios.
    std::vector<float> denoise(Engine& engine, const QImage21Request& request, uint32_t text, uint32_t gh, uint32_t gw,
                               uint64_t vae_work, QImage21Image& out);
    // Los latentes a RGB.
    void decode(Engine& engine, const std::vector<float>& latents, QImage21Image& out);

    HnfLoader loader_;
    ModelConfig config_;
    QImage21TextEncoder encoder_;
    QImage2512Dit dit_;
    QImage21Vae vae_;
    bool vae_ready_ = false;
    uint32_t loads_ = 0;
    bool dit_streamed_ = false;
    bool encoder_streamed_ = false;
    std::unique_ptr<HostWeightStreamer> streamer_, encoder_streamer_;
    VramSpillWatch spill_;              // lo que Windows pone en la RAM del sistema durante la imagen
    std::vector<uint32_t> dit_shape_;   // filas de texto, alto y ancho con los que está preparado el DiT
};

}  // namespace helios
