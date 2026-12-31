// Lo que comparten glimmer_dump y glimmer_draft_dump: leer los volcados de las referencias y el error relativo.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Un .npy en f4 o i8 (los ids), abierto para leerlo por filas.
class Npy {
public:
    explicit Npy(const std::string& path) : file_(path, std::ios::binary) {
        if (!file_) throw std::runtime_error("falta " + path);
        char magic[10];
        file_.read(magic, 10);
        const uint16_t length = uint16_t(uint8_t(magic[8]) | (uint16_t(uint8_t(magic[9])) << 8));
        std::string header(length, ' ');
        file_.read(&header[0], length);
        wide_ = header.find("'<i8'") != std::string::npos;
        if (!wide_ && header.find("'<f4'") == std::string::npos) throw std::runtime_error(path + ": se espera f4 o i8");
        start_ = 10 + length;
        file_.seekg(0, std::ios::end);
        count_ = (size_t(file_.tellg()) - start_) / (wide_ ? 8 : 4);
    }
    size_t count() const { return count_; }
    std::vector<int32_t> ids() {
        std::vector<int64_t> raw(count_);
        read(raw.data(), 0, count_ * 8);
        return std::vector<int32_t>(raw.begin(), raw.end());
    }
    std::vector<float> floats(size_t first, size_t count) {
        std::vector<float> out(count);
        read(out.data(), first * 4, count * 4);
        return out;
    }

private:
    void read(void* to, size_t offset, size_t bytes) {
        file_.clear();
        file_.seekg(std::streamoff(start_ + offset));
        file_.read(static_cast<char*>(to), std::streamsize(bytes));
        if (!file_) throw std::runtime_error("volcado más corto de lo esperado");
    }
    std::ifstream file_;
    bool wide_ = false;
    size_t start_ = 0, count_ = 0;
};

struct Error {
    double num = 0, den = 0;
    void add(const std::vector<float>& got, const std::vector<float>& want) {
        for (size_t i = 0; i < want.size(); ++i) {
            const double d = double(got[i]) - want[i];
            num += d * d;
            den += double(want[i]) * want[i];
        }
    }
    double value() const { return std::sqrt(num / std::max(den, 1e-30)); }
};
