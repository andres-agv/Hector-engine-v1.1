// El transformer de difusión de Qwen-Image-2.1 (hex-image) y su programa de pasos.
//
// Una sola corriente de 32 bloques sobre [prefijo | imagen]. El prefijo es el contexto del prompt
// (y, al editar, las fotos de referencia); la imagen, los latentes que se limpian.
// - Bloque: LayerNorm sin afín · (1 + escala), atención con RMSNorm por cabeza y RoPE de 3 ejes,
//   residuo con puerta tanh; igual para la MLP SwiGLU.
// - Modulación: una sola compartida por todos los bloques (escala 1, puerta 1, escala 2, puerta 2).
// - Atención causal por bloques: el texto del prefijo es causal, cada foto de referencia es
//   bidireccional por dentro, y la imagen ve todo el prefijo y a sí misma.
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
#include "host_weight_streamer.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace helios {

// Un tramo del prefijo, en orden: filas de texto (la salida del codificador, causales) o una foto
// de referencia (sus grid_h × grid_w latentes, bidireccionales entre sí). En la salida del
// codificador, una foto ocupa grid_h · grid_w / 4 puestos: cada uno son 2×2 latentes.
struct QImage21Segment {
    bool image = false;
    uint32_t rows = 0;                 // texto: filas
    uint32_t grid_h = 0, grid_w = 0;   // foto: su rejilla de latentes
    uint32_t dit_rows() const { return image ? grid_h * grid_w : rows; }
    uint32_t encoder_rows() const { return image ? grid_h * grid_w / 4 : rows; }
};

class QImage21Dit {
public:
    // Búferes para un prefijo de tramos y una rejilla de latentes de grid_h × grid_w (la imagen
    // entre 16).
    void prepare(Engine& engine, const ModelConfig& config, const std::vector<QImage21Segment>& prefix, uint32_t grid_h,
                 uint32_t grid_w);
    // Solo texto: un tramo de `prefix` filas.
    void prepare(Engine& engine, const ModelConfig& config, uint32_t prefix, uint32_t grid_h, uint32_t grid_w) {
        QImage21Segment text;
        text.rows = prefix;
        prepare(engine, config, std::vector<QImage21Segment>{text}, grid_h, grid_w);
    }
    void release(Engine& engine);
    static uint64_t working_bytes(const ModelConfig& config, uint32_t prefix, uint32_t grid_h, uint32_t grid_w);

    // El contexto del prompt, [puestos del codificador, context_dim] FP16 (las primeras filas de
    // `prompt_embeds`), y los latentes de las fotos de referencia empaquetados y normalizados, en
    // orden ([sus latentes, in_channels]). El texto pasa por txt_in y las fotos por img_in; el
    // prefijo, por los 32 bloques con la modulación de t = 0, dejando su caché K/V.
    void set_prompt(Engine& engine, const std::string& prompt_embeds, const std::vector<float>& references = {});

    // Latentes empaquetados [image_tokens, in_channels], FP32 del host (el ruido inicial).
    void set_latents(Engine& engine, const std::vector<float>& latents);
    std::vector<float> latents(Engine& engine) const;

    // Los comandos de una evaluación con este sigma: [entrada, bloques…, salida]. Sube el embedding
    // del tiempo al llamarla. Deja la velocidad en `velocity()`.
    std::vector<CommandBuffer> step(Engine& engine, float sigma);
    CommandBuffer euler(float dt) const;
    // Ejecuta los comandos de step(): los bloques por el streamer si lo hay.
    void run_step(Engine& engine, const std::vector<CommandBuffer>& commands);

    // Con los pesos de los bloques en RAM: cada bloque sube a la VRAM cuando le toca (fase l =
    // "dit.block<l>."). nullptr: todo en la VRAM.
    void set_streamer(HostWeightStreamer* streamer) { streamer_ = streamer; }
    // Los prefijos de las fases para el streamer.
    static std::vector<std::string> block_prefixes(const ModelConfig& config);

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
    uint32_t prefix_ = 0, image_ = 0, encoder_rows_ = 0, reference_rows_ = 0;
    std::vector<QImage21Segment> segments_;
    std::vector<uint32_t> axes_;
    double theta_ = 10000.0;
    float eps_ = 1e-6f;
    HostWeightStreamer* streamer_ = nullptr;
};

}  // namespace helios
