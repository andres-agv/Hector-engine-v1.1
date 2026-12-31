// src/io/direct_file.hpp
// Lecturas sueltas de un fichero grande sin pasar por la caché de disco del sistema.
//
// Quien lleva su propia caché en RAM (ExpertCache en modo disco) no quiere otra copia en la del
// sistema. O_DIRECT en Linux y FILE_FLAG_NO_BUFFERING en Windows piden todo alineado: aquí se lee el
// tramo alineado que cubre lo pedido a un búfer por hilo y se copia. Si el sistema de ficheros no lo
// admite, se lee normal.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace helios {

class DirectFile {
public:
    static constexpr size_t kAlign = 4096;
    static constexpr size_t kPiece = size_t(1) << 20;   // lo más que lee una llamada

    DirectFile() = default;
    ~DirectFile() { close(); }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    bool open(const std::string& path);
    void close();
    bool direct() const { return direct_; }

    // `bytes` a partir de `offset`, sin cruzar más de un trozo alineado de kPiece. Desde cualquier hilo.
    bool read(uint64_t offset, void* destination, size_t bytes) const;

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    bool direct_ = false;
};

}  // namespace helios
