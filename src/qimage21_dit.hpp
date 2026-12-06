// El transformer de difusión de Qwen-Image-2.1 (hex-image) y su programa de pasos.
//
// Una sola corriente de 32 bloques sobre [prefijo | imagen]. El prefijo es el contexto del prompt
// (y, al editar, las fotos de referencia); la imagen, los latentes que se limpian.
// - Bloque: LayerNorm sin afín · (1 + escala), atención con RMSNorm por cabeza y RoPE de 3 ejes,
//   residuo con puerta tanh; igual para la MLP SwiGLU.
// - Modulación: una sola compartida por todos los bloques (escala 1, puerta 1, escala 2, puerta 2).
// - Atención causal por bloques: el prefijo es causal y la imagen ve todo el prefijo y a sí misma.
// - El prefijo se modula con t = 0 (`causal_condition`), así que no cambia entre pasos: set_prompt lo
//   pasa una vez por los 32 bloques y guarda su K/V de cada bloque. Cada paso solo corre la
//   imagen, que atiende a esa caché y a sí misma, como el kv_cache de diffusers.
// - RoPE: pares intercalados en 3 ejes (cuadro, alto, ancho). El texto lleva su posición i en los
//   tres; la imagen, el cuadro P (tras el texto) y alto/ancho centrados en cero.
//
// El residuo va en FP32; lo demás en FP16. El bloque de difusión del HNF tiene que estar cargado.
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class QImage21Dit {
public:
    // Búferes para un prefijo de `prefix` filas y una rejilla de latentes de grid_h × grid_w
    // (la imagen entre 16).
    void prepare(Engine& engine, const ModelConfig& config, uint32_t prefix, uint32_t grid_h, uint32_t grid_w);
    void release(Engine& engine);
    static uint64_t working_bytes(const ModelConfig& config, uint32_t prefix, uint32_t grid_h, uint32_t grid_w);

    // El contexto del prompt, [prefix, context_dim] FP16 (las primeras filas de `prompt_embeds`):
    // txt_in y los 32 bloques con la modulación de t = 0, dejando la caché K/V del prefijo.
    void set_prompt(Engine& engine, const std::string& prompt_embeds);

    // Latentes empaquetados [image_tokens, in_channels], FP32 del host (el ruido inicial).
    void set_latents(Engine& engine, const std::vector<float>& latents);
    std::vector<float> latents(Engine& engine) const;

    // Los comandos de una evaluación con este sigma: [entrada, bloques…, salida]. Sube el embedding
    // del tiempo al llamarla. Deja la velocidad en `velocity()`.
    std::vector<CommandBuffer> step(Engine& engine, float sigma);
    CommandBuffer euler(float dt) const;

    // Los sigmas del HNF (image_sample_sigmas) con el 0 final.
    static std::vector<float> sigmas(const ModelConfig& config);

    uint32_t prefix_tokens() const { return prefix_; }
    uint32_t image_tokens() const { return image_; }
    uint32_t in_channels() const { return channels_; }
    static constexpr const char* kVelocity = "_q21d.velocity";
    const char* velocity() const { return kVelocity; }

private:
    void time_embedding(Engine& engine, float sigma, const std::string& mod, const std::string& out_scale);
    CommandBuffer prefix_block(uint32_t index) const;
    CommandBuffer image_block(uint32_t index) const;
    void view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const;
    void rope_table(Engine& engine, const std::string& name, const std::vector<std::array<int, 3>>& positions) const;

    uint32_t layers_ = 0, heads_ = 0, head_dim_ = 0, width_ = 0, mlp_ = 0, channels_ = 0, context_ = 0, time_channels_ = 0;
    uint32_t prefix_ = 0, image_ = 0;
    std::vector<uint32_t> axes_;
    double theta_ = 10000.0;
    float eps_ = 1e-6f;
};

}  // namespace helios
