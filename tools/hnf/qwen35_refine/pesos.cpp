#include "pesos.hpp"

#include <cuda_fp16.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>

#include "../refine/ficheros.hpp"

namespace helios::qwen35_refine {

namespace {

std::string quoted(const std::string& text, const std::string& key) {
    const size_t at = text.find(key);
    if (at == std::string::npos) return {};
    const size_t start = at + key.size();
    return text.substr(start, text.find('"', start) - start);
}

}  // namespace

Checkpoint::Checkpoint(const fs::path& dir) {
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".safetensors") continue;
        Shard shard;
        shard.path = entry.path();
        std::ifstream f(shard.path, std::ios::binary);
        uint64_t length = 0;
        f.read(reinterpret_cast<char*>(&length), 8);
        shard.header.resize(length);
        f.read(shard.header.data(), std::streamsize(length));
        if (!f) throw std::runtime_error("cabecera ilegible en " + shard.path.string());
        shard.base = 8 + length;
        shards_.push_back(std::move(shard));
    }
    if (shards_.empty()) throw std::runtime_error("no hay .safetensors en " + dir.string());
}

std::vector<double> Checkpoint::read(const std::string& name, uint64_t first, size_t count) const {
    const std::string key = "\"" + name + "\":{";
    for (const Shard& shard : shards_) {
        const size_t at = shard.header.find(key);
        if (at == std::string::npos) continue;
        const size_t end = shard.header.find('}', at);
        const std::string entry = shard.header.substr(at, end - at);
        const std::string dtype = quoted(entry, "\"dtype\":\"");
        const size_t offsets = entry.find("\"data_offsets\":[");
        if (dtype.empty() || offsets == std::string::npos) throw std::runtime_error("cabecera rara para " + name);
        const uint64_t begin = std::strtoull(entry.c_str() + offsets + 16, nullptr, 10);
        const size_t width = dtype == "F32" ? 4 : 2;
        if (dtype != "F32" && dtype != "F16" && dtype != "BF16") throw std::runtime_error(name + ": dtype " + dtype);
        std::vector<uint8_t> raw(count * width);
        const int fd = refine::fd_open(shard.path, false);
        if (fd < 0) throw std::runtime_error("no abro " + shard.path.string());
        refine::pread_all(fd, raw.data(), raw.size(), shard.base + begin + first * width);
        refine::fd_close(fd);
        std::vector<double> out(count);
        for (size_t i = 0; i < count; ++i) {
            if (dtype == "F32") { float v; std::memcpy(&v, raw.data() + 4 * i, 4); out[i] = v; }
            else if (dtype == "BF16") {
                uint16_t h; std::memcpy(&h, raw.data() + 2 * i, 2);
                const uint32_t bits = uint32_t(h) << 16;
                float v; std::memcpy(&v, &bits, 4); out[i] = v;
            } else { half h; std::memcpy(&h, raw.data() + 2 * i, 2); out[i] = __half2float(h); }
        }
        return out;
    }
    throw std::runtime_error("el checkpoint no trae " + name);
}

Matrix matrix_named(const hnf10::Contents& index, uint32_t layer, const std::string& part) {
    const std::string name = "text.layer" + std::to_string(layer) + "." + part + ".weight";
    Matrix m;
    for (const auto& t : index.tensors) {
        if (t.name != name || (t.dtype != "hq44" && t.dtype != "hq31_g16")) continue;
        m.hq3 = t.dtype == "hq31_g16";
        const bool packed = t.shape.size() == 3;
        if (!packed && t.shape.size() != 2) throw std::runtime_error(name + ": forma inesperada");
        m.name = name; m.source = t.source; m.offset = t.offset; m.size = t.size;
        m.experts = packed ? t.shape[0] : 1;
        m.rows = t.shape[packed ? 1 : 0];
        m.cols = t.shape[packed ? 2 : 1];
        if (t.logical_last != m.cols) throw std::runtime_error(name + ": columnas de relleno, que esta herramienta no trata");
        if (m.stride() * m.experts != m.size) throw std::runtime_error(name + ": tamaño inesperado");
    }
    return m;
}

Plan plan_refine(const hnf10::Contents& index, uint32_t layers, bool attention) {
    std::vector<std::string> parts{"mlp.gate", "mlp.up", "mlp.down", "moe.experts.gate_up", "moe.experts.down"};
    if (attention)
        for (const char* part : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.o_proj", "lin.qkv", "lin.z", "lin.out"}) parts.push_back(part);
    std::map<std::string, std::string> dtypes;
    for (const auto& t : index.tensors) dtypes[t.name] = t.dtype;
    Plan plan;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const std::string prefix = "text.layer" + std::to_string(layer) + ".";
        // El down de los expertos solo se refina detrás de su gate_up.
        const bool experts = matrix_named(index, layer, "moe.experts.gate_up").rows > 0;
        for (const std::string& part : parts) {
            const auto found = dtypes.find(prefix + part + ".weight");
            if (found == dtypes.end()) continue;
            const Matrix m = matrix_named(index, layer, part);
            if (m.rows && (part != "moe.experts.down" || experts)) plan.names.push_back(m.name);
            else ++plan.skipped[found->second];
        }
    }
    return plan;
}

void check_plan(const Plan& plan, const hnf10::Contents& edited, bool attention) {
    if (plan.names.empty()) {
        std::string formats;
        for (const auto& [dtype, count] : plan.skipped) formats += (formats.empty() ? "" : ", ") + std::to_string(count) + " en " + dtype;
        throw std::runtime_error("no hay nada que refinar: esta herramienta trata HQ44 y hq31_g16, y las matrices van " +
                                 (formats.empty() ? "en otras capas o con otros nombres" : formats));
    }
    const std::set<std::string> touched(edited.touched.begin(), edited.touched.end());
    size_t missing = 0;
    std::string first;
    for (const std::string& name : plan.names)
        if (!touched.count(name) && !missing++) first = name;
    if (missing)
        throw std::runtime_error("la salida no se abrió para " + std::to_string(missing) + " de las " + std::to_string(plan.names.size()) +
                                 " matrices que se van a refinar (la primera, " + first + ") y `hnf10 seal` la rechazaría: créala otra vez con --touch " +
                                 (attention ? ".m,.attn.,.lin. (sin .lin. si el modelo no tiene capas lineales)" : ".m"));
}

}  // namespace helios::qwen35_refine
