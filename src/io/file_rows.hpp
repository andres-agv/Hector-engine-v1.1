// src/io/file_rows.hpp
// Filas sueltas de una tabla enorme del fichero del modelo (los n-gramas del Qwen4), sin mapearlo.
//
// En Windows, mientras un fichero está mapeado o abierto con caché, sus lecturas directas se quedan en
// 1 GB/s (sin eso, 4,5; RTX 5070 Laptop, 2026-12-22), y el modo disco lee del mismo fichero los
// expertos. Aquí también se lee directo, varias filas a la vez, y las últimas se guardan: una fila son
// 72 bytes, y la caché del sistema gastaría 4 KiB en cada una.
#pragma once

#include "cpu_pool.hpp"
#include "direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class FileRows {
public:
    static constexpr size_t kCached = size_t(1) << 18;   // filas guardadas, cada una en su único sitio posible

    ~FileRows();
    bool open(const std::string& path, uint64_t offset, size_t row_bytes, size_t rows);
    size_t row_bytes() const { return row_bytes_; }

    // Las `n` filas `ids`, en orden y seguidas, a `out`. Falso si alguna no se pudo leer.
    bool copy(const int32_t* ids, size_t n, uint8_t* out);

    size_t asked() const { return asked_; }
    size_t read() const { return read_; }

private:
    static size_t place(int32_t id) { return (uint32_t(id) * 2654435761u) >> 14; }   // 18 bits
    DirectFile file_;
    uint64_t offset_ = 0;
    size_t row_bytes_ = 0, rows_ = 0;
    std::vector<int32_t> tags_;
    std::vector<uint8_t> cache_;
    std::vector<size_t> missing_;
    size_t asked_ = 0, read_ = 0;
    CpuPool readers_{16, false, 0};   // las 16 filas de un token, a la vez
};

}  // namespace helios
