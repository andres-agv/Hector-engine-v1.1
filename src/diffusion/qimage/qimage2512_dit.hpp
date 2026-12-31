// El transformer de difusión de Qwen-Image-2512 (la versión Lightning de 8 pasos) y su programa.
//
// Dos corrientes, texto e imagen, con pesos propios en cada uno de los 60 bloques y una atención
// conjunta sobre [texto | imagen] sin máscara (QwenImageTransformerBlock de diffusers):
// - LayerNorm sin afín · (1 + escala) + desplazamiento; q/k/v con sesgo, RMSNorm por cabeza y RoPE;
//   la salida de la atención vuelve a cada corriente (to_out / to_add_out) y se suma con su puerta;
//   luego la MLP (GELU tanh) con la segunda modulación. Las puertas no llevan tanh.
// - La modulación no se calcula: el conversor la deja en tablas por paso (`dit.blockN.img.mod`,
//   `dit.blockN.txt.mod`, [pasos, 6·ancho]: shift1, scale1, gate1, shift2, scale2, gate2) porque los
//   sigmas de Lightning son fijos. La salida igual (`dit.norm_out.mod`, [pasos, 2·ancho]: escala,
//   desplazamiento). Por eso step() pide el número de paso y no el sigma.
// - El último bloque no trae to_add_out ni la MLP del texto: su texto solo hace falta para la
//   atención de la imagen.
// - RoPE (QwenEmbedRope con scale_rope): pares intercalados en 3 ejes (cuadro, alto, ancho). La
//   imagen va en el cuadro 0 con alto y ancho centrados (de −(n − n/2) a n/2 − 1); el token de texto
//   i, en max(alto/2, ancho/2) + i en los tres ejes.
//
// El texto se recalcula en cada paso (su modulación cambia), partiendo de la salida de txt_in.
// El residuo va en FP32 y llega a 1e9. Lo que pasa del rango de FP16 también: las salidas de q, k,
// v, o, mlp_up y mlp_down. Lo que tiene que volver a FP16 (v para la atención, la capa oculta de la
// MLP para mlp_down) se baja con una potencia de 2 que se deshace al sumarlo al residuo. El bloque
// de difusión del HNF tiene que estar cargado.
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

class QImage2512Dit {
public:
    // Búferes para `text` filas de contexto y una rejilla de grid_h × grid_w (la imagen entre 16).
    void prepare(Engine& engine, const ModelConfig& config, uint32_t text, uint32_t grid_h, uint32_t grid_w);
    void release(Engine& engine);
    static uint64_t working_bytes(const ModelConfig& config, uint32_t text, uint32_t grid_h, uint32_t grid_w);

    // El contexto del prompt, [filas, context_dim] FP16 (se toman las `text` primeras): txt_norm y
    // txt_in, una vez por imagen.
    void set_prompt(Engine& engine, const std::string& prompt_embeds);

    // Latentes empaquetados [image_tokens, in_channels], FP32 del host (el ruido inicial).
    void set_latents(Engine& engine, const std::vector<float>& latents);
    std::vector<float> latents(Engine& engine) const;

    // Los comandos del paso `index` (la fila de las tablas de modulación): [entrada, bloques…,
    // salida]. Deja la velocidad en `velocity()`.
    std::vector<CommandBuffer> step(uint32_t index) const;
    CommandBuffer euler(float dt) const;
    // Ejecuta los comandos de step(): los bloques por el streamer si lo hay.
    void run_step(Engine& engine, const std::vector<CommandBuffer>& commands);

    // Con los pesos de los bloques en RAM: cada bloque sube a la VRAM cuando le toca (fase l =
    // "dit.block<l>."). nullptr: todo en la VRAM.
    void set_streamer(HostWeightStreamer* streamer) { streamer_ = streamer; }
    static std::vector<std::string> block_prefixes(const ModelConfig& config);

    // Los sigmas del HNF (image_sigmas) con el 0 final.
    static std::vector<float> sigmas(const ModelConfig& config);

    uint32_t text_tokens() const { return text_; }
    uint32_t image_tokens() const { return image_; }
    uint32_t in_channels() const { return channels_; }
    static constexpr const char* kVelocity = "_q25d.velocity";
    const char* velocity() const { return kVelocity; }

private:
    CommandBuffer block(uint32_t index, uint32_t step) const;
    void view(Engine& engine, const std::string& name, const std::string& base, uint32_t row0, uint32_t rows) const;
    void rope_table(Engine& engine, const std::vector<std::array<int, 3>>& positions) const;
    // El nombre de una tabla de modulación ("block3.img.mod" → "dit.block3.img.mod[.weight]").
    std::string table(const std::string& name) const { return "dit." + name + table_suffix_; }
    std::string table_suffix_;

    uint32_t layers_ = 0, heads_ = 0, head_dim_ = 0, width_ = 0, mlp_ = 0, channels_ = 0, out_ = 0, context_ = 0;
    uint32_t text_ = 0, image_ = 0, steps_ = 0;
    std::vector<uint32_t> axes_;
    double theta_ = 10000.0;
    float eps_ = 1e-6f;
    HostWeightStreamer* streamer_ = nullptr;
};

}  // namespace helios
