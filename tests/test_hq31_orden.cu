// tests/test_hq31_orden.cu
// El GEMV de hq31 elige entre tres geometrías midiendo tiempos al arrancar. Las tres tienen
// que dar el mismo resultado bit a bit: si no, el mismo modelo escribe textos distintos de un
// arranque a otro según cuál gane la medida (pasaba con el MiniCPM5 hq31e a temperatura 0).

#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void checked(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

// Bloques con cabecera en rango y el resto al azar: cualquier byte es un código válido.
std::vector<uint8_t> random_weights(int rows, int superblocks, int block_bytes, std::mt19937& rng) {
    std::vector<uint8_t> data(size_t(rows) * superblocks * block_bytes);
    for (auto& byte : data) byte = uint8_t(rng());
    std::uniform_real_distribution<float> scale(0.01f, 0.2f), offset(-0.2f, 0.05f);
    for (size_t at = 0; at < data.size(); at += block_bytes) {
        const half header[3] = {__float2half(scale(rng)), __float2half(offset(rng)), __float2half(offset(rng))};
        std::memcpy(data.data() + at, header, sizeof(header));
    }
    return data;
}

// Cuántas filas difieren entre la geometría 0 y alguna de las otras, con `inputs` entradas
// distintas contra la misma matriz. Hacen falta muchas filas: la salida es FP16 y una suma
// en otro orden solo cambia el resultado redondeado en una fila de cada varios miles.
int rows_that_differ(bool g16, int K, int N, int inputs, std::mt19937& rng) {
    const int superblocks = (K + 255) / 256;
    const auto weights = random_weights(N, superblocks, g16 ? 120 : 136, rng);
    half* d_input = nullptr;
    uint8_t* d_weights = nullptr;
    half* d_output = nullptr;
    checked(cudaMalloc(&d_input, K * sizeof(half)), "entrada");
    checked(cudaMalloc(&d_weights, weights.size()), "pesos");
    checked(cudaMalloc(&d_output, N * sizeof(half)), "salida");
    checked(cudaMemcpy(d_weights, weights.data(), weights.size(), cudaMemcpyHostToDevice), "copiar pesos");

    int differ = 0;
    std::vector<half> input(K);
    std::vector<uint16_t> first(N), other(N);
    std::uniform_real_distribution<float> value(-3.0f, 3.0f);
    for (int n = 0; n < inputs; ++n) {
        for (auto& x : input) x = __float2half(value(rng));
        checked(cudaMemcpy(d_input, input.data(), K * sizeof(half), cudaMemcpyHostToDevice), "copiar entrada");
        std::vector<bool> same(N, true);
        for (int geometry = 0; geometry < helios::kernels::HQ31_GEMV_GEOMETRIES; ++geometry) {
            auto& out = geometry ? other : first;
            checked(cudaMemset(d_output, 0xFF, N * sizeof(half)), "limpiar salida");
            helios::kernels::launch_gemv_hq31_geometry(geometry, g16, d_input, d_weights, d_output, K, N);
            checked(cudaDeviceSynchronize(), "gemv");
            checked(cudaMemcpy(out.data(), d_output, N * sizeof(half), cudaMemcpyDeviceToHost), "leer salida");
            if (geometry)
                for (int row = 0; row < N; ++row) same[row] = same[row] && other[row] == first[row];
        }
        for (int row = 0; row < N; ++row) differ += !same[row];
    }
    cudaFree(d_input);
    cudaFree(d_weights);
    cudaFree(d_output);
    return differ;
}

} // namespace

int main() {
    try {
        std::mt19937 rng(20261214);
        // Superbloques que no son múltiplo de 4 (las cadenas quedan desiguales), filas que no
        // llenan el último bloque y, en hq31, una K que no es múltiplo de 256.
        const struct { bool g16; int K, N, inputs; } shapes[] = {
            {false, 1000, 4099, 32}, {false, 2816, 4099, 48}, {false, 4096, 2050, 48}, {false, 16384, 515, 32},
            {true, 1024, 4099, 32}, {true, 2816, 4099, 48}, {true, 4096, 2050, 48}, {true, 16384, 515, 32},
        };
        int failed = 0;
        long long rows = 0;
        for (const auto& s : shapes) {
            const int differ = rows_that_differ(s.g16, s.K, s.N, s.inputs, rng);
            rows += (long long)s.N * s.inputs;
            if (differ) {
                std::printf("FAIL %s K=%d N=%d: %d de %d filas difieren entre geometrías\n",
                            s.g16 ? "hq31_g16" : "hq31", s.K, s.N, differ, s.N * s.inputs);
                ++failed;
            }
        }
        if (failed) return 1;
        std::printf("PASS HQ31OrdenTest: las %d geometrías del GEMV dan el mismo resultado en %lld filas\n",
                    helios::kernels::HQ31_GEMV_GEOMETRIES, rows);
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL HQ31OrdenTest: %s\n", e.what());
        return 1;
    }
}
