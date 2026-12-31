#include "safetensors.hpp"

#include "mini_json.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace helios {
namespace {

constexpr uint64_t kMaxHeader = uint64_t(100) << 20;   // el tope del formato

// Un entero no negativo escrito como número JSON (exacto hasta 2^53).
bool whole(const mini_json::Value& v, uint64_t* out) {
    if (v.type != mini_json::Value::Type::Number || !(v.number >= 0) || v.number > 9007199254740992.0 || std::floor(v.number) != v.number) return false;
    *out = uint64_t(v.number);
    return true;
}

uint64_t dtype_bytes(const std::string& dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype.rfind("F8_", 0) == 0) return 1;
    return 0;
}

}  // namespace

std::vector<SafetensorsEntry> read_safetensors(const std::string& path, uint64_t base, uint64_t size) {
    const auto bad = [&](const std::string& why) { return std::runtime_error(path + ": " + why); };
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!file) throw bad("no se puede abrir");
    const uint64_t length = uint64_t(file.tellg());
    if (size && (base > length || size > length - base)) throw bad("el tramo se sale del fichero");
    const uint64_t total = size ? size : length;
    unsigned char raw[8];
    file.seekg(std::streamoff(base));
    if (total < 8 || !file.read(reinterpret_cast<char*>(raw), 8)) throw bad("no es un safetensors");
    uint64_t header = 0;
    for (int i = 7; i >= 0; --i) header = header << 8 | raw[i];
    if (header < 2 || header > kMaxHeader || header > total - 8) throw bad("no es un safetensors (o está a medio descargar)");
    std::string text(size_t(header), '\0');
    if (!file.read(&text[0], std::streamsize(header))) throw bad("cabecera cortada");
    mini_json::Value root;
    std::string error;
    if (!mini_json::Parser::parse(text, &root, &error) || !root.is_object()) throw bad("cabecera mal formada: " + error);

    const uint64_t data = 8 + header, room = total - data;
    std::vector<SafetensorsEntry> out;
    for (const auto& [name, v] : *root.object) {
        if (name == "__metadata__") continue;
        SafetensorsEntry e;
        e.name = name;
        const mini_json::Value *dtype = v.get("dtype"), *shape = v.get("shape"), *offsets = v.get("data_offsets");
        if (!dtype || !shape || !shape->is_array() || !offsets || !offsets->is_array() || offsets->array->size() != 2)
            throw bad("entrada mal formada: " + name);
        e.dtype = dtype->str();
        uint64_t bytes = dtype_bytes(e.dtype), begin = 0, end = 0;
        if (!bytes) throw bad("tipo desconocido en " + name + ": " + e.dtype);
        for (const mini_json::Value& d : *shape->array) {
            uint64_t n = 0;
            if (!whole(d, &n) || (n && bytes > room / n)) throw bad("forma no válida en " + name);
            e.shape.push_back(n);
            bytes *= n;
        }
        if (!whole((*offsets->array)[0], &begin) || !whole((*offsets->array)[1], &end) || begin > end || end > room)
            throw bad(name + " se sale del fichero (¿a medio descargar?)");
        if (end - begin != bytes) throw bad("el tamaño de " + name + " no cuadra con su forma");
        e.offset = base + data + begin;
        e.size = bytes;
        out.push_back(std::move(e));
    }
    return out;
}

}  // namespace helios
