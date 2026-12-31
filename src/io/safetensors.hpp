// Cabecera de un fichero .safetensors: qué tensores trae, de qué tipo y dónde. No lee los datos.
//
// El fichero es ajeno (una LoRA bajada de internet): todo lo que dice la cabecera se comprueba contra
// el tamaño real antes de devolver nada.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

struct SafetensorsEntry {
    std::string name, dtype;        // dtype tal cual: "F16", "BF16", "F32"…
    std::vector<uint64_t> shape;
    uint64_t offset = 0, size = 0;  // desde el principio del fichero
    uint64_t numel() const {
        uint64_t n = 1;
        for (const uint64_t d : shape) n *= d;
        return n;
    }
};

// Lanza std::runtime_error, con la ruta y la causa, si no es un safetensors correcto. Con `size`, lee el
// que ocupa ese tramo del fichero (un recurso de un HNF).
std::vector<SafetensorsEntry> read_safetensors(const std::string& path, uint64_t base = 0, uint64_t size = 0);

}  // namespace helios
