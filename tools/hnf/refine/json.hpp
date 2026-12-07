// JSON mínimo de hnf_refine: lo justo para las cabeceras de safetensors y su índice.
#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace helios::refine {

struct Json {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    double number = 0;
    bool boolean = false;
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    const Json* find(const std::string& key) const {
        for (const auto& [k, v] : object) if (k == key) return &v;
        return nullptr;
    }
    const Json& at(const std::string& key) const {
        const Json* v = find(key);
        if (!v) throw std::runtime_error("JSON sin clave " + key);
        return *v;
    }
    uint64_t u64() const { return uint64_t(number); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : s_(text) {}
    Json parse() { Json v = value(); space(); return v; }
private:
    const std::string& s_;
    size_t i_ = 0;
    void space();
    [[noreturn]] void fail();
    char peek();
    void expect(char c);
    std::string str();
    Json value();
};

std::string read_text(const std::filesystem::path& path);

}  // namespace helios::refine
