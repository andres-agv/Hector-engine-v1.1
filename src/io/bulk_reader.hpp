// src/io/bulk_reader.hpp
// Tramos grandes del fichero del modelo a la RAM sin pasar por la caché de disco, para cargar los pesos.
//
// Solo hace algo en Windows. Allí, leer 5 GB con caché va a 1 GB/s, y algunas veces a 0,1, con un SSD que da
// 6 (RTX 5070 Laptop, 2026-12-25). Se piden varios trozos alineados a la vez y se copia cada uno a su sitio.
// En los demás sistemas `open` devuelve falso y se lee como siempre.
//
// Mientras el mismo fichero esté abierto con caché o mapeado, la lectura directa se queda en 1 GB/s.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace helios {

class BulkReader {
public:
    BulkReader();
    ~BulkReader();
    BulkReader(const BulkReader&) = delete;
    BulkReader& operator=(const BulkReader&) = delete;

    // Falso si no hay lectura directa (otro sistema, un disco que no la admite o HELIOS_CARGA_DIRECTA=0).
    // Con el mismo fichero ya abierto no hace nada.
    bool open(const std::string& path);
    void close();
    bool is_open() const;

    // `bytes` a partir de `offset`. Falso si no se pudo leer todo. Un hilo a la vez.
    bool read(uint64_t offset, void* destination, size_t bytes);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace helios
