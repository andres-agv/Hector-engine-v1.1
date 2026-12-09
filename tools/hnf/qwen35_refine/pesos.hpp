// Los pesos de qwen35_refine: los originales del checkpoint, buscados por nombre, y dónde está
// cada matriz HQ44 en el HNF.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "gptq.hpp"
#include "hnf10.hpp"

namespace helios::qwen35_refine {

namespace fs = std::filesystem;

// Los pesos originales, de los safetensors. Solo hace falta encontrar un tensor por su
// nombre: de la cabecera JSON se saca su dtype y dónde empieza, sin analizarla entera.
class Checkpoint {
public:
    explicit Checkpoint(const fs::path& dir);
    // `count` valores desde el elemento `first` del tensor `name`, en FP64.
    std::vector<double> read(const std::string& name, uint64_t first, size_t count) const;

private:
    struct Shard { fs::path path; std::string header; uint64_t base = 0; };
    std::vector<Shard> shards_;
};

// Una matriz HQ44 [rows, cols] dentro de un tensor del HNF.
struct Matrix {
    std::string name, source;
    uint64_t offset = 0, size = 0;      // del tensor entero en el fichero
    uint32_t experts = 0, rows = 0, cols = 0;
    uint64_t stride() const { return uint64_t(rows) * cols / 256 * gptq::HQ44_BLOCK_BYTES; }
};

// La matriz HQ44 `text.layer<layer>.<part>.weight`, o una vacía (rows == 0) si no está o va
// en otro formato.
Matrix matrix_named(const hnf10::Contents& index, uint32_t layer, const std::string& part);

}  // namespace helios::qwen35_refine
