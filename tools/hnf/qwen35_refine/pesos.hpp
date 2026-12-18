// Los pesos de qwen35_refine: los originales del checkpoint, buscados por nombre, y dónde está
// cada matriz HQ44 o hq31_g16 en el HNF.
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

// Una matriz HQ44 o hq31_g16 [rows, cols] dentro de un tensor del HNF.
struct Matrix {
    std::string name, source;
    uint64_t offset = 0, size = 0;      // del tensor entero en el fichero
    uint32_t experts = 0, rows = 0, cols = 0;
    bool hq3 = false;                   // hq31_g16 (códigos 0..7) en vez de HQ44 (0..15)
    int block_bytes() const { return hq3 ? gptq::HQ31G16_BLOCK_BYTES : gptq::HQ44_BLOCK_BYTES; }
    int levels() const { return hq3 ? 7 : 15; }
    uint64_t stride() const { return uint64_t(rows) * cols / 256 * block_bytes(); }
};

// La matriz `text.layer<layer>.<part>.weight` en HQ44 o hq31_g16, o una vacía (rows == 0) si no
// está o va en otro formato.
Matrix matrix_named(const hnf10::Contents& index, uint32_t layer, const std::string& part);

}  // namespace helios::qwen35_refine
