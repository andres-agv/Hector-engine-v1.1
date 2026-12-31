// src/gemma4/gemma4_split.hpp
// ============================================================================
// GEMMA 4 EN DOS GPUS — capas enteras en cada tarjeta
// ============================================================================
//
// Un token va hacia delante en serie, así que la segunda GPU no acelera nada: da
// memoria. Por eso se reparten capas enteras y no expertos sueltos: son dos cruces
// por token en vez de dos por capa, y cada tarjeta conserva su CUDA Graph.
// El embedding y la cabeza viven en la principal.

#pragma once

#include "command.hpp"
#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace helios {

// La VRAM de esa GPU con la que puede contar un plan: la libre de verdad menos la reserva para lo que el plan no
// cuenta (memoria de trabajo, cuBLAS, el escritorio). Deja esa GPU elegida.
uint64_t usable_vram(int device);

struct Gemma4SplitPlan {
    uint32_t boundary = 0;           // [0, boundary) en la principal
    uint64_t primary_bytes = 0;
    uint64_t secondary_bytes = 0;

    bool split(size_t layers) const { return boundary < layers; }
};

// El corte que deja más margen libre en la tarjeta que menos tiene; a igualdad, más capas en
// la principal, que es la rápida. Sin sitio en las dos, no hay plan.
std::optional<Gemma4SplitPlan> plan_gemma4_split(
    const std::vector<uint64_t>& layer_bytes, uint64_t common_bytes,
    uint64_t primary_free, uint64_t secondary_free);

// Dónde va cada cosa al abrir un Gemma 4. Tres estados distintos, no un 0 que valga para
// «cabe en la principal» y para «no cabe» (auditoría del 2026-11-03).
enum class Gemma4Fit { Single, Split, NoFit };
enum class Gemma4VisionPlace { None, Primary, Secondary };

struct Gemma4Placement {
    Gemma4Fit fit = Gemma4Fit::NoFit;
    uint32_t boundary = 0;          // Split: capas [0, boundary) en la principal; 0 es válido
    Gemma4VisionPlace vision = Gemma4VisionPlace::None;
    bool vision_dropped = false;    // el HNF trae visión, pero no cabe junto al texto
    uint64_t primary_bytes = 0, secondary_bytes = 0;
    // Huecos por capa de la caché de expertos con la que cabe (expert_cache.hpp); 0 si
    // cabe entero o no es un MoE del camino general.
    uint32_t expert_cache_slots = 0;
};

// El plan, sin CUDA. `vision_bytes` son los pesos más la memoria de trabajo que declara el
// HNF (0 si no trae visión); `secondary_free` es 0 con una sola GPU.
//  - Texto y torre caben en la principal: todo allí.
//  - Si el texto cabe entero en la principal y la torre sola en la secundaria: cada uno en su
//    tarjeta, sin repartir capas (Single con la visión en la secundaria).
//  - Si no, con dos GPUs se reparte el texto y la torre va a la secundaria.
//  - Si la torre no cabe en ningún sitio, se abre solo el texto (vision_dropped).
//  - Si ni el texto cabe: NoFit, antes de cargar nada.
// `split_text` es false en los modelos con KV compartido (E2B/E4B): sus últimas capas leen el
// KV de capas anteriores y no pueden quedar en otra GPU, así que el texto no se reparte (la
// torre sí puede ir a la secundaria).
Gemma4Placement plan_gemma4_placement(
    const std::vector<uint64_t>& layer_bytes, uint64_t common_bytes, uint64_t vision_bytes,
    uint64_t primary_free, uint64_t secondary_free, bool split_text = true);

// El plan con la VRAM libre de verdad (GPU 0 principal, GPU 1 secundaria si existe), con
// pesos más KV hasta `max_seq`.
// `scratch_tokens`: la tanda más grande que empuja un prefill (max_prefill_tanda). De ella
// salen el anillo de las capas deslizantes de Gemma 4, igual que en la sesión, y las
// corrientes del Qwen4, que no caben en la reserva fija de VRAM.
Gemma4Placement gemma4_placement(const HnfLoader& loader, uint32_t max_seq, uint32_t scratch_tokens);

// Registra solo los tensores de ese tramo: los comunes viven en la principal.
bool gemma4_tensor_in_span(const TensorEntry& tensor, uint32_t first_layer, uint32_t end_layer,
                           bool common);

// Gemma 4 repartido: lo poco que su grafo toma del ArchDescriptor (su forma la lleva Gemma4Config).
ArchDescriptor gemma4_split_arch(uint32_t layers);

class Gemma4SplitForward {
public:
    // Las tres partes de un forward: entrada y primeras capas, resto y cabeza.
    struct Parts {
        const CommandBuffer& first;
        const CommandBuffer& rest;
        const CommandBuffer& head;
    };

    Gemma4SplitForward(Engine& primary, Engine& secondary, const std::string& hidden);
    ~Gemma4SplitForward();
    Gemma4SplitForward(const Gemma4SplitForward&) = delete;
    Gemma4SplitForward& operator=(const Gemma4SplitForward&) = delete;

    void update_device_cache_pos(int32_t cache_pos, int32_t seq_len);
    void run(const Parts& parts);
    void replay(const Parts& parts);
    bool graphs_ready() const;
    void cross(Engine& from, Engine& to);

private:
    Engine& primary_;
    Engine& secondary_;
    std::string hidden_;
    void* host_ = nullptr;
    size_t capacity_ = 0;
};

}  // namespace helios
