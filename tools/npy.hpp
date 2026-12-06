// Lectura y escritura de .npy de numpy y utilidades de comparación, para las herramientas que
// comparan el motor con una referencia en Python (flux2_dump, qimage21_dump).
#pragma once

#include "engine.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

namespace fs = std::filesystem;
using helios::Engine;
using helios::TensorInfo;

// npy de numpy, little-endian, C-order: float32, int64 o bool. rows es la primera dimensión y cols el
// producto de las demás.
struct Npy { std::vector<double> data; size_t rows = 0, cols = 1; std::vector<size_t> shape; };

inline Npy read_npy(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no abro " + path.string());
    char magic[8];
    in.read(magic, 8);
    uint16_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 2);
    std::string header(header_len, ' ');
    in.read(header.data(), header_len);
    const bool f4 = header.find("'<f4'") != std::string::npos, i8 = header.find("'<i8'") != std::string::npos;
    const bool b1 = header.find("'|b1'") != std::string::npos;
    if (!f4 && !i8 && !b1) throw std::runtime_error(path.string() + ": npy no admitido");
    // numpy guarda en orden de columnas lo que ya estaba traspuesto (los latentes empaquetados).
    const bool fortran = header.find("'fortran_order': True") != std::string::npos;
    const size_t open = header.find('(', header.find("shape")), close = header.find(')', open);
    std::vector<size_t> shape;
    std::string dims = header.substr(open + 1, close - open - 1);
    for (size_t at = 0; at < dims.size();) {
        const size_t comma = dims.find(',', at);
        const std::string item = dims.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (item.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoull(item));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    Npy out;
    out.shape = shape;
    out.rows = shape.empty() ? 1 : shape[0];
    for (size_t i = 1; i < shape.size(); ++i) out.cols *= shape[i];
    const size_t count = out.rows * out.cols;
    out.data.resize(count);
    if (f4) {
        std::vector<float> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 4);
        for (size_t i = 0; i < count; ++i) out.data[i] = raw[i];
    } else if (b1) {
        std::vector<uint8_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count);
        for (size_t i = 0; i < count; ++i) out.data[i] = raw[i] ? 1.0 : 0.0;
    } else {
        std::vector<int64_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 8);
        for (size_t i = 0; i < count; ++i) out.data[i] = double(raw[i]);
    }
    if (!in) throw std::runtime_error(path.string() + ": corto");
    if (fortran && shape.size() == 2) {
        std::vector<double> c_order(count);
        for (size_t r = 0; r < out.rows; ++r)
            for (size_t c = 0; c < out.cols; ++c) c_order[r * out.cols + c] = out.data[c * out.rows + r];
        out.data.swap(c_order);
    } else if (fortran && shape.size() > 2) {
        throw std::runtime_error(path.string() + ": npy en orden de columnas de más de dos dimensiones");
    }
    return out;
}

inline void write_npy(const fs::path& path, const std::vector<float>& data, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t len = uint16_t(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * 4);
}

// Una tabla FP32 o FP16 de la GPU, a float.
inline std::vector<float> grab(Engine& engine, const std::string& name) {
    engine.sync();
    TensorInfo* t = engine.tensors().get(name);
    std::vector<float> out(t->numel());
    if (t->dtype == helios::dtype::FP32()) {
        cudaMemcpy(out.data(), t->ptr, out.size() * 4, cudaMemcpyDeviceToHost);
    } else {
        std::vector<half> raw(out.size());
        cudaMemcpy(raw.data(), t->ptr, raw.size() * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < raw.size(); ++i) out[i] = __half2float(raw[i]);
    }
    return out;
}

inline double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double diff = 0, norm = 0;
    for (size_t i = 0; i < b.size(); ++i) { diff += (a[i] - b[i]) * (a[i] - b[i]); norm += b[i] * b[i]; }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

}  // namespace npy
