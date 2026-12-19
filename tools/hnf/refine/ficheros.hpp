// Ficheros de hnf_refine: E/S posicional sobre el HNF, el checkpoint BF16 de origen,
// la calibración y el estado intermedio en --work.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gptq.hpp"
#include "json.hpp"

namespace helios::refine {

namespace fs = std::filesystem;

// Tokens que se toman como mucho de cada caso de calibración.
constexpr uint32_t MAX_FORCING = 512;

// Lectura y escritura en un offset explícito, seguras desde varios hilos sobre el
// mismo descriptor (pread/pwrite, o ReadFile/WriteFile con OVERLAPPED en Windows).
int fd_open(const fs::path& path, bool writable);
void fd_close(int fd);
int fd_sync(int fd);
void pread_all(int fd, void* out, size_t bytes, uint64_t offset);
void pwrite_all(int fd, const void* data, size_t bytes, uint64_t offset);

// Un tensor de expertos: dónde están sus bytes en el HNF y de dónde sale en el checkpoint.
struct ExpertTensor {
    uint64_t offset = 0, size = 0;
    uint32_t experts = 0, rows = 0, logical = 0, physical = 0;
    fs::path shard;
    uint64_t source_offset = 0;   // primer byte BF16 del experto 0 en el shard
    uint32_t block_bytes = gptq::HQ44_BLOCK_BYTES;
    bool frozen = false;          // HQ52 (el down de algunas capas): se deja como está
    uint64_t stride() const { return uint64_t(rows) * physical / 256 * block_bytes; }
};

class Checkpoint {
public:
    explicit Checkpoint(const fs::path& dir) : dir_(dir) {
        const Json index = JsonParser(read_text(dir / "model.safetensors.index.json")).parse();
        for (const auto& [name, file] : index.at("weight_map").object) shard_of_[name] = file.string;
    }
    // Cabecera del shard y posición del tensor `source`.
    void locate(const std::string& source, ExpertTensor& t);
private:
    fs::path dir_;
    std::map<std::string, std::string> shard_of_;
    std::map<std::string, Json> headers_;
    std::map<std::string, uint64_t> bases_;
};

// Los pesos BF16 originales del experto `expert`, en FP64.
std::vector<double> read_original(const ExpertTensor& t, uint32_t expert);

struct Calibration {
    std::vector<std::string> names;
    std::vector<std::vector<int32_t>> ids;
    size_t tokens = 0;
};

Calibration read_calibration(const fs::path& dir);

// FNV-1a de 64 bits de los IDs de calibración, en orden: identifica el corpus en el registro.
uint64_t fingerprint(const Calibration& c);

std::string hex64(uint64_t v);

template <typename T>
void write_file(const fs::path& path, const std::vector<T>& values) {
    const fs::path part = path.string() + ".part";
    {
        std::ofstream f(part, std::ios::binary);
        f.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
        if (!f) throw std::runtime_error("no escribo " + part.string());
    }
    fs::rename(part, path);
}

template <typename T>
std::vector<T> read_file(const fs::path& path) {
    std::vector<T> values(fs::file_size(path) / sizeof(T));
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
    if (!f) throw std::runtime_error("no leo " + path.string());
    return values;
}

}  // namespace helios::refine
