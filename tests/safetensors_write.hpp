// Ficheros .safetensors hechos en las pruebas (LoRA de mentira): valores al azar, en F16, BF16 o F32.
#pragma once

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace safetensors_test {

inline std::mt19937 rng(7);

struct T { std::string name, dtype; std::vector<uint32_t> shape; std::vector<float> v; };

inline T tensor(const std::string& name, const std::string& dtype, std::vector<uint32_t> shape, float size) {
    size_t n = 1;
    for (const uint32_t d : shape) n *= d;
    std::normal_distribution<float> normal(0, size);
    T t{name, dtype, shape, std::vector<float>(n)};
    for (float& x : t.v) x = normal(rng);
    return t;
}

// Lo que un valor queda siendo en su tipo (BF16, truncado: 8 bits de mantisa). Con frexp y no
// recortando bits: GCC 15.2 con -O3 se saltaba el recorte aquí.
inline float stored(const std::string& dtype, float x) {
    if (dtype == "F16") return __half2float(__float2half(x));
    if (dtype != "BF16") return x;
    int e = 0;
    const float m = std::frexp(x, &e);
    return std::ldexp(std::trunc(m * 256.0f), e - 8);
}

// Con `cut`, sin sus últimos bytes.
inline std::string save(const std::string& path, const std::vector<T>& tensors, size_t cut = 0) {
    std::string head = "{\"__metadata__\":{\"format\":\"pt\"}", data;
    for (const T& t : tensors) {
        const size_t begin = data.size();
        for (const float x : t.v) {
            const float s = stored(t.dtype, x);
            if (t.dtype == "F32") data.append(reinterpret_cast<const char*>(&s), 4);
            else if (t.dtype == "BF16") data.append(reinterpret_cast<const char*>(&s) + 2, 2);
            else { const half h = __float2half(s); data.append(reinterpret_cast<const char*>(&h), 2); }
        }
        std::string shape;
        for (const uint32_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
        head += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    }
    head += "}";
    const uint64_t size = head.size();
    std::string all(reinterpret_cast<const char*>(&size), 8);
    all += head + data;
    all.resize(all.size() - cut);
    std::ofstream(path, std::ios::binary) << all;
    return path;
}

}  // namespace safetensors_test
