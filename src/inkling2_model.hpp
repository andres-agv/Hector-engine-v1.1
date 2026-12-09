// El modelo de texto de Inkling 2 (thinkingmachines/Inkling-2-Mini; modeling_inkling2_loop.py de
// transformers) sobre los pesos del HNF ya cargados (bloque de texto).
//
// No sigue el camino general del GraphBuilder: el flujo es otro.
// - Sin RoPE. La atención suma un sesgo por distancia (tabla [d_rel, alcance] mezclada por un
//   estado de d_rel por token y cabeza) y un sumidero por token; las locales miran 1024 atrás.
// - q, k y v pasan por convoluciones cortas con estado y por recortes L2; las globales llevan tomas
//   dinámicas y escala logarítmica de la posición.
// - El residuo no se suma sin más: la entrada de cada subcapa es una atención sobre los estados de
//   bloque (la entrada de cada capa frontera, cada `attn_res_block`) y el estado actual.
// - Las capas [loop_start, loop_end) se recorren `loop_passes` veces. Cada pasada parte del estado
//   de antes del bucle y, desde la segunda, recibe mensajes de la anterior por compuertas. Cada
//   pasada de cada capa es una «capa efectiva» con su caché K/V y sus estados de convolución.
// - MoE con enrutador sigmoide y SwiGLU con softcaps.
//
// El residuo va en FP32; lo que entra a una GEMM, en FP16. La caché K/V guarda posiciones desde la
// 0 hasta `max_context` (las locales también, de momento).
#pragma once

#include "command.hpp"
#include "graph_builder.hpp"
#include "engine.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class Inkling2Model {
public:
    struct Shape {
        uint32_t layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, rel_dim = 0, rel_extent = 0;
        uint32_t window = 0, conv = 0, block = 0, loop_start = 0, loop_end = 0, passes = 1, gate_rank = 0;
        uint32_t experts = 0, top_k = 0, inner = 0, vocab = 0;
        float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_floor = 1, log_alpha = 0, gate_cap = 0, up_cap = 0;
        float route_scale = 1, logit_cap = 0;
        std::string layer_types;       // 's' local, 'g' global
        bool global(uint32_t layer) const { return layer_types[layer] == 'g'; }
        bool looped(uint32_t layer) const { return layer >= loop_start && layer < loop_end; }
        uint32_t effective_layers() const { return layers + (passes - 1) * (loop_end - loop_start); }
    };
    static Shape read_shape(const Engine& engine, const ModelConfig& config);

    // Búferes para pasos de hasta `max_rows` tokens y una caché de `max_context` posiciones. La cabeza
    // calcula los logits de los últimos `logit_rows` tokens de cada paso (para medir la fidelidad con
    // el texto forzado); por defecto, solo el último.
    void prepare(Engine& engine, const ModelConfig& config, uint32_t max_rows, uint32_t max_context,
                 uint32_t logit_rows = 1);
    void release(Engine& engine);
    // Vacía los estados de las convoluciones (una conversación nueva desde la posición 0).
    void reset(Engine& engine);

    // Los comandos de un paso de `rows` tokens (INT32 en `tokens`) desde la posición `position`:
    // [entrada, capas efectivas (con una copia de estados antes de cada pasada del bucle), cabeza].
    // Deja en kLogits los logits de los últimos min(logit_rows, rows) tokens, en orden (con uno, el
    // último), y el estado tras cada capa en kHidden mientras se
    // ejecutan; en `effective`, la capa efectiva de cada comando (-1 si no es una capa).
    // Una imagen del paso: sus vectores (tensor FP16 [filas, H] de la torre, inkling2_vision.hpp) van
    // sobre los embebidos ya normalizados de las filas [first_row, first_row + rows).
    struct ImageRows {
        uint32_t first_row = 0, rows = 0;
        std::string tensor;
    };
    std::vector<CommandBuffer> step(Engine& engine, const std::string& tokens, uint32_t rows, uint32_t position,
                                    std::vector<int32_t>* effective = nullptr, const std::vector<ImageRows>& images = {});
    void run(Engine& engine, const std::vector<CommandBuffer>& commands);

    // Caché de expertos (expert_cache.hpp): con `slots` > 0, los comandos de expertos leen también sus
    // huecos de VRAM y su mapa. Antes de step(). La arquitectura que pide ExpertCache, en expert_arch().
    void use_expert_cache(uint32_t slots) { cache_slots_ = slots; }
    ArchDescriptor expert_arch() const;

    const Shape& shape() const { return shape_; }
    static constexpr const char* kLogits = "_ink.logits";
    static constexpr const char* kHidden = "_ink.h";
    // La capa y la pasada de cada capa efectiva.
    uint32_t layer_of(uint32_t effective) const;
    uint32_t pass_of(uint32_t effective) const;

private:
    CommandBuffer layer(uint32_t effective, uint32_t rows, uint32_t position, std::vector<std::string>& blocks,
                        const std::vector<std::string>& previous, bool messages) const;
    void gate(CommandBuffer& cb, uint32_t layer, const char* who, const std::string& x, const std::string& message,
              const std::string& out, uint32_t rows) const;
    void set_rows(Engine& engine, uint32_t rows);
    void alloc(Engine& engine, const std::string& name, std::vector<uint32_t> shape, DTypeID type, bool per_row = true);

    Shape shape_;
    uint32_t max_rows_ = 0, max_context_ = 0, cache_slots_ = 0, logit_rows_ = 1;
    std::vector<std::string> owned_;     // búferes propios (con @ si son de filas)
    std::vector<std::string> per_row_;   // nombres que se ven con las filas del paso
};

} // namespace helios
