// GPTQ de la MLP de una capa: las matrices HQ44 y hq31_g16 de la MLP densa (o del experto compartido) y
// de los expertos, cada una con lo que de verdad le entra.
#pragma once

#include <cstdint>

#include "capa.hpp"
#include "hnf10.hpp"
#include "pesos.hpp"

namespace helios::qwen35_refine {

// Dónde se leen los pesos y dónde se escriben los códigos nuevos.
struct RefineTarget {
    const hnf10::Contents& index;       // índice del HNF de entrada (el de la salida es el mismo)
    const Checkpoint& checkpoint;
    int fd;                             // la salida, abierta para escribir
    double damp;
    bool dynamic_grid = false;          // hq31_g16: nibbles de grupo recalculados (gptq::DynamicGrid)
    bool act_order = false;             // columnas de mayor a menor diagonal de H
    // Expertos: si es > 0, cada uno lleva damp = clamp(expert_damp · columnas / tokens, 0,02, damp),
    // poco para los populares (miles de tokens) y mucho para los raros (pocos cientos).
    double expert_damp = 0.0;
};

struct MlpRefined {
    uint32_t matrices = 0;
    uint32_t idle_experts = 0;          // expertos a los que la calibración no mandó ningún token
};

// Refina lo que esté en HQ44 o hq31_g16 en la MLP de la capa `layer`, con lo capturado al pasar la
// calibración por ella:
//
//   mlp.gate, mlp.up   con la entrada de la MLP. En un MoE son el experto compartido.
//   mlp.down           con las activaciones silu(gate)·up de su propio gate/up refinado.
//   moe.experts.*      cada experto con los tokens que el enrutador le manda.
//
// Si el down de los expertos va en otro formato (HQ52), se refina solo su gate_up. Los códigos
// nuevos van al fichero, en las mismas posiciones, y a los pesos que tiene cargados `engine`.
MlpRefined refine_mlp(Engine& engine, const RefineTarget& target, const ArchDescriptor& arch, uint32_t layer,
                      uint32_t hidden, const Captured& captured);

}  // namespace helios::qwen35_refine
