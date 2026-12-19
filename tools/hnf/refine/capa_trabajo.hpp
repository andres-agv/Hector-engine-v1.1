// Lo que se hace con cada capa en hnf_refine: medir la importancia de los expertos
// (--importance) o refinarlos con GPTQ. Las dos dejan en `hidden` la entrada de la
// capa siguiente y la guardan en --work.
#pragma once

#include <chrono>
#include <cstdint>
#include <fstream>
#include <vector>

#include "capa.hpp"

namespace helios::refine {

// Lo que comparten todas las capas de una ejecución.
struct RefineRun {
    uint32_t E, K, H, I;          // expertos, ranuras, ancho del estado, intermedio de los expertos
    fs::path output_path, work_dir;
    double damp;
    // Si es > 0, cada experto lleva damp = clamp(expert_damp · columnas / tokens, 0,02, damp): poco
    // para los populares y mucho para los raros. 0: el mismo damp para todos.
    double expert_damp;
    bool act_order;               // columnas de mayor a menor diagonal de H
    int fd;                       // fichero cuyos códigos se leen (y, al refinar, se escriben)
    std::ofstream* log;
};

void importance_layer(LayerPass& pass, std::vector<half>& hidden, const ExpertTensor& gate_up,
                      const ExpertTensor& down, uint32_t layer,
                      std::chrono::steady_clock::time_point layer_start, const RefineRun& run);

void refine_layer(LayerPass& pass, std::vector<half>& hidden, const ExpertTensor& gate_up,
                  const ExpertTensor& down, uint32_t layer,
                  std::chrono::steady_clock::time_point layer_start, const RefineRun& run);

}  // namespace helios::refine
