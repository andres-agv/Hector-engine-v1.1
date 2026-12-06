// El transformer de difusión (DiT) de FLUX.2 [klein] y su programa de pasos.
//
// Una secuencia conjunta de texto e imagen, el texto primero: 5 bloques dobles (cada flujo con sus
// pesos, atención conjunta) y 20 simples (una proyección qkv+MLP y una de salida). Todo modulado por
// el paso: LayerNorm sin afín · (1 + scale) + shift y residuo con puerta, con tres juegos de
// modulación (doble de imagen, doble de texto, simple) y uno para la salida. RoPE de 4 ejes
// (t, h, w, l) de pares intercalados: el texto va en el eje l y la imagen en h y w. Atención no
// causal: la de prefill por GEMM con un bloque bidireccional que cubre toda la secuencia.
//
// El residuo va en FP32 (`_dit.h`, con vistas `_dit.h_txt` y `_dit.h_img`); lo demás en FP16.
// El bloque de difusión del HNF tiene que estar cargado (load_block(BLOCK_DIFFUSION)).
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class Flux2Dit {
public:
    // Reserva los búferes para una rejilla de latentes empaquetados de grid_h × grid_w tokens
    // (la imagen entre 16: el VAE reduce 8 y los latentes se agrupan de 2 en 2) y calcula el RoPE.
    void prepare(Engine& engine, const ModelConfig& config, uint32_t grid_h, uint32_t grid_w);
    // Quita los búferes de prepare (para preparar otro tamaño). Los pesos no se tocan.
    void release(Engine& engine);

    // El contexto del prompt, [text_tokens, context_dim] FP16 (la salida del codificador): pasa por
    // context_embedder una vez por imagen.
    void set_prompt(Engine& engine, const std::string& prompt_embeds);

    // Latentes empaquetados [image_tokens, in_channels], FP32 del host (el ruido inicial).
    void set_latents(Engine& engine, const std::vector<float>& latents);
    std::vector<float> latents(Engine& engine) const;

    // Los comandos de una evaluación del DiT con este sigma: [entrada, dobles…, simples…, salida].
    // Deja la velocidad en `velocity()`. Sube el embedding del tiempo al llamarla.
    std::vector<CommandBuffer> step(Engine& engine, float sigma);
    // latents += dt · velocidad (Euler de flujo), en FP32 con su copia FP16 para el paso siguiente.
    CommandBuffer euler(float dt) const;

    // Sigmas del programa de FLUX.2 para `steps` pasos con `image_tokens` tokens de imagen, con el
    // 0 final: de 1 a 1/n con el desplazamiento exponencial de mu (compute_empirical_mu).
    static std::vector<float> sigmas(uint32_t steps, uint32_t image_tokens);

    uint32_t text_tokens() const { return text_; }
    uint32_t image_tokens() const { return image_; }
    uint32_t in_channels() const { return channels_; }
    static constexpr const char* kVelocity = "_dit.velocity";
    const char* velocity() const { return kVelocity; }

private:
    CommandBuffer double_block(uint32_t index) const;
    CommandBuffer single_block(uint32_t index) const;
    void view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const;

    uint32_t doubles_ = 0, singles_ = 0, heads_ = 0, head_dim_ = 0, width_ = 0, mlp_ = 0;
    uint32_t channels_ = 0, context_ = 0, time_channels_ = 0, text_ = 0, image_ = 0;
    float eps_ = 1e-6f;
};

}  // namespace helios
