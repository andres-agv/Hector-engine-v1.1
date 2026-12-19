// GPTQ de la atención de una capa: q, k, v y o en las de atención completa; qkv, z y out en las
// lineales (Gated DeltaNet). lin.a y lin.b van en FP16 y no se tocan.
#pragma once

#include <cstdint>

#include "capa.hpp"
#include "mlp.hpp"

namespace helios::qwen35_refine {

// Refina lo que esté en HQ44 o hq31_g16 con lo capturado al pasar la calibración (Captured con
// `attention`): las proyecciones de entrada comparten la H de la entrada de la atención; la de
// salida, la H de lo que le entró en esa misma pasada (con las de entrada aún sin refinar).
// Devuelve cuántas matrices refinó.
uint32_t refine_attention(Engine& engine, const RefineTarget& target, const ArchDescriptor& arch, uint32_t layer,
                          uint32_t hidden, const Captured& captured);

}  // namespace helios::qwen35_refine
