// Ayudas comunes de test_gemma4_moe_layer: lectura de referencias, errores y volcados.
#pragma once

#include "graph_builder.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace gemma4_moe_layer_test {

using helios::dtype::FP16;

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(1);
    }
}

inline void cuda_require(cudaError_t error, const std::string& where) {
    require(error == cudaSuccess, where + ": " + cudaGetErrorString(error));
}

template <typename T>
std::vector<T> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(bool(file), "no abro " + path);
    std::vector<T> values(size_t(file.tellg()) / sizeof(T));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
    require(bool(file), "lectura incompleta de " + path);
    return values;
}

// El lector minimo que hace falta: la cabecera la escribe gemma4-moe-reference.
class LayerFile {
public:
    explicit LayerFile(const std::string& path) : file_(path, std::ios::binary) {
        require(bool(file_), "no abro " + path);
        uint64_t size = 0;
        file_.read(reinterpret_cast<char*>(&size), sizeof(size));
        header_.resize(size);
        file_.read(header_.data(), size);
        base_ = sizeof(size) + size;
    }

    // Promueve BF16 a FP32 sin perdida y baja a FP16, como cargaria un HNF sin cuantizar.
    std::vector<half> read_fp16(const std::string& name) {
        const size_t key = header_.find("\"" + name + "\"");
        require(key != std::string::npos, "falta " + name);
        const size_t dtype = header_.find("\"dtype\":\"", key);
        require(header_.compare(dtype + 9, 4, "BF16") == 0, name + " no es BF16");
        const size_t offsets = header_.find("\"data_offsets\":[", key);
        const uint64_t begin = std::stoull(header_.substr(offsets + 16));
        const uint64_t end = std::stoull(header_.substr(header_.find(',', offsets) + 1));
        std::vector<uint16_t> raw((end - begin) / 2);
        file_.seekg(base_ + begin);
        file_.read(reinterpret_cast<char*>(raw.data()), end - begin);
        require(bool(file_), "lectura incompleta de " + name);
        std::vector<half> result(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            const uint32_t bits = uint32_t(raw[i]) << 16;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            result[i] = __float2half(value);
        }
        return result;
    }

private:
    std::ifstream file_;
    std::string header_;
    uint64_t base_ = 0;
};

inline std::vector<half> to_half(const std::vector<float>& values) {
    std::vector<half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = __float2half(values[i]);
    return result;
}

inline std::vector<float> scratch_floats(helios::Engine& engine, const std::string& name, size_t count) {
    engine.sync();
    if (engine.tensors().at(name).dtype == helios::dtype::FP32()) {
        std::vector<float> values(count);
        cuda_require(cudaMemcpy(values.data(), engine.tensors().at(name).ptr, count * sizeof(float),
                                cudaMemcpyDeviceToHost), "leer " + name);
        return values;
    }
    std::vector<half> host(count);
    cuda_require(cudaMemcpy(host.data(), engine.tensors().at(name).ptr, count * sizeof(half),
                            cudaMemcpyDeviceToHost), "leer " + name);
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) result[i] = __half2float(host[i]);
    return result;
}

inline double relative_error(const std::vector<float>& got, const std::vector<float>& want) {
    require(got.size() == want.size(), "tamaños distintos");
    double difference = 0, reference = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        difference += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        reference += double(want[i]) * want[i];
    }
    return std::sqrt(difference / reference);
}

inline void check_error(const std::string& name, const std::vector<float>& got,
                 const std::vector<float>& want, double limit) {
    const double error = relative_error(got, want);
    std::cout << "  " << name << ": error relativo " << error << std::endl;
    require(error < limit, name);
}

constexpr uint32_t E = 128, K = 8, H = 2816, I = 704, TOKENS = 4;
const std::string HIDDEN = "_s.hidden";

inline void set_residual(helios::Engine& engine, const std::vector<half>& rows) {
    cuda_require(cudaMemcpy(engine.tensors().at(HIDDEN).ptr, rows.data(),
                            rows.size() * sizeof(half), cudaMemcpyHostToDevice), "residual");
}

template <typename T>
void write_file(const std::string& path, const std::vector<T>& values) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    require(bool(file), "no escribo " + path);
}

template <typename T>
std::vector<T> download(const void* device, size_t count) {
    std::vector<T> host(count);
    cuda_require(cudaDeviceSynchronize(), "sincronizar");
    cuda_require(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "bajar");
    return host;
}

// volcado.cu: la cola comando a comando, volcada para el comparador, y los empates del router.
void dump_outputs(helios::Engine& engine, const helios::CommandBuffer& tail,
                  const std::vector<half>& residual, const std::string& oracle, const std::string& out);
void test_ties(helios::Engine& engine, const std::string& oracle, const std::string& out);

// payloads.cu: los payloads de capa 0 del conversor (FP16 y HQ44) y su decode.
void test_payloads(helios::Engine& engine, helios::GraphBuilder& builder, const helios::ModelConfig& config,
                   const helios::Gemma4Config& padded, const helios::ArchDescriptor& arch, LayerFile& source,
                   const std::vector<half>& residual, const std::string& oracle, const std::string& out,
                   const std::string& payloads);

}  // namespace gemma4_moe_layer_test
