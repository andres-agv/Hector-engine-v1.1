// Los dos transformers de difusión de Wan 2.2 A14B (texto o imagen a vídeo, 4 pasos) y su programa.
//
// Wan 2.2 lleva dos modelos iguales: `dit_high` hace los primeros pasos (mucho ruido) y `dit_low`
// los últimos. Nunca hacen falta los dos a la vez. Cada uno, 40 bloques (WanTransformerBlock):
// - LayerNorm sin afín con modulación; atención de todos los puestos del vídeo entre sí, sin
//   máscara, con sesgo, RMSNorm de q y k sobre la fila entera y RoPE en tres ejes (cuadro, alto,
//   ancho); al residuo, con su puerta.
// - LayerNorm con afín; atención cruzada sobre los 512 puestos del texto (el relleno, a cero, también
//   cuenta); al residuo, sin puerta.
// - LayerNorm con la segunda modulación, MLP con GELU (tanh) y su puerta.
//
// Como en Qwen-Image-2512, la modulación viene en tablas con una fila por paso (los sigmas son
// fijos): `blockN.mod` [pasos del modelo, 6·ancho] y `norm_out.mod` [pasos, 2·ancho] (escala,
// desplazamiento). El residuo va en FP32; lo demás cabe en FP16.
//
// Imagen a vídeo (I2V): el modelo recibe, además de los latentes con ruido, unos canales que no cambian en
// todo el vídeo: la máscara (4 canales: 1 en el cuadro latente de la foto) y los latentes de un vídeo con la foto en el
// primer cuadro y ceros detrás. `dit_in_channels` son todos y `dit_out_channels`, los de los latentes.
//
// La MLP va por trozos de filas: su capa oculta entera serían 0,9 GB a 480p.
#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"
#include "host_weight_streamer.hpp"
#include "wan22_lora.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace helios {

class Wan22Dit {
public:
    // Latentes de frames × height × width (en latentes: cuadros/4, píxeles/8); height y width, pares.
    void prepare(Engine& engine, const ModelConfig& config, uint32_t frames, uint32_t height, uint32_t width);
    void release(Engine& engine);
    static uint64_t working_bytes(const ModelConfig& config, uint32_t frames, uint32_t height, uint32_t width);

    // El texto ([filas, context_dim] FP16, rellenado aquí con ceros hasta 512) por las dos capas de
    // entrada del modelo `expert`. Hay que llamarlo al cambiar de modelo, con sus pesos cargados.
    void set_prompt(Engine& engine, const std::string& prompt_embeds, uint32_t expert);

    // Latentes [canales, frames, height, width] en FP32 del host.
    void set_latents(Engine& engine, const std::vector<float>& latents);
    // Solo I2V: los canales que no cambian, [condition_channels, frames, height, width].
    void set_condition(Engine& engine, const std::vector<float>& condition);
    std::vector<float> latents(Engine& engine) const;
    // La velocidad del último paso, en el mismo orden que los latentes.
    std::vector<float> velocity(Engine& engine) const;

    // Los comandos del paso `index`: [entrada, bloques…, salida].
    std::vector<CommandBuffer> step(uint32_t index) const;
    CommandBuffer euler(float dt) const;
    // Los bloques van por el streamer si lo hay (sus fases, los bloques del modelo de este paso).
    // Con `after_block`, espera a la tarjeta tras cada bloque y la llama con los bloques hechos: es
    // donde se puede cancelar (lanzando) sin esperar al paso entero, que dura hasta un minuto.
    void run_step(Engine& engine, const std::vector<CommandBuffer>& commands, const std::function<void(uint32_t)>& after_block = {});
    uint32_t layers() const { return layers_; }
    void set_streamer(HostWeightStreamer* streamer) { streamer_ = streamer; }

    // LoRA que se suman a los pesos (nullptr: ninguna). Antes de prepare(): decide un búfer.
    void set_loras(const Wan22LoraSet* loras) { loras_ = loras; }

    uint32_t steps() const { return uint32_t(experts_.size()) * steps_per_expert_; }
    // Qué modelo hace el paso.
    uint32_t expert(uint32_t step) const { return step / steps_per_expert_; }

    // De la configuración, sin preparar: "dit_high." y "dit_low."; los bloques de uno; los sigmas con
    // el 0 final.
    static std::vector<std::string> expert_prefixes(const ModelConfig& config);
    static std::vector<std::string> block_prefixes(const ModelConfig& config, uint32_t expert);
    static std::vector<float> sigmas(const ModelConfig& config);
    // Los canales de los latentes y los que se añaden detrás en I2V (0 en T2V).
    static uint32_t latent_channels(const ModelConfig& config);
    static uint32_t condition_channels(const ModelConfig& config);

    uint32_t tokens() const { return tokens_; }
    static constexpr const char* kResidual = "_wan.h";

private:
    CommandBuffer block(uint32_t expert, uint32_t index, uint32_t row) const;
    void rope_table(Engine& engine) const;
    // El puesto y la columna de cada valor de `channels` planos en la entrada (velocity: en la salida de
    // proj_out). La fila tiene `row_channels` canales y los planos empiezan en `first`.
    template <typename F> void each_value(size_t channels, size_t first, size_t row_channels, bool velocity, F&& f) const;

    std::vector<std::string> experts_;
    uint32_t steps_per_expert_ = 1;
    uint32_t layers_ = 0, heads_ = 0, head_dim_ = 0, width_ = 0, mlp_ = 0, channels_ = 0, condition_ = 0, patch_ = 0, context_ = 0, text_ = 0;
    uint32_t frames_ = 0, grid_h_ = 0, grid_w_ = 0, tokens_ = 0;
    std::vector<uint32_t> axes_;
    double theta_ = 10000.0;
    float eps_ = 1e-6f;
    HostWeightStreamer* streamer_ = nullptr;
    const Wan22LoraSet* loras_ = nullptr;
};

}  // namespace helios
