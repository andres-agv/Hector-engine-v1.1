// --usage de qwen35_refine: a qué expertos manda el enrutador los tokens de la calibración,
// capa a capa. Dice cuántos expertos hacen falta para cubrir casi todas las elecciones, que es
// lo que hay que saber antes de dejar expertos fuera de la VRAM.
#pragma once

#include <cstdint>
#include <vector>

namespace helios::qwen35_refine {

class ExpertUsage {
public:
    explicit ExpertUsage(uint32_t experts);
    // La cabecera de la tabla y una línea por capa con sus elecciones ([tokens, top-k]).
    void print_header() const;
    void add_layer(uint32_t layer, const std::vector<int32_t>& routes);
    // Cuántas elecciones caerían fuera quedándose con los N más usados de cada capa, y el uso
    // crudo en QWEN35_USO_VOLCADO si está.
    void print_summary() const;

private:
    uint32_t experts_;
    std::vector<std::vector<uint64_t>> usage_;
};

}  // namespace helios::qwen35_refine
