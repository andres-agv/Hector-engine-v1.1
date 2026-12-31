// GPTQ dentro de una rejilla afín fija: elige los códigos de cada peso, no la rejilla.
//
// Mismo algoritmo y misma aritmética (FP64) que gptq_codes() de
// hector-gemma4-moe/captures/gemma4-26b-gptq-final-v1/scripts/gptq_full.py:
//   H += amortiguación · media(diag H) (las columnas muertas llevan 1 en la diagonal),
//   U = Cholesky superior de H⁻¹, y columna a columna, en bloques de 128,
//   código = clamp(rint((w + m) / a), 0, niveles), error = (w − (a·código − m)) / U[i,i],
//   y el error se reparte sobre las columnas que faltan con la fila i de U.
// Lo usan las herramientas de refinado; el motor de inferencia no depende de esto.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstdint>
#include <vector>

namespace helios { namespace gptq {

// Rejilla de hq31_g16 recalculada sobre la marcha: al llegar a cada grupo de 16 columnas se
// eligen, con los pesos ya corregidos por GPTQ, los nibbles de escala y mínimo del grupo que dan
// menos error cuadrático. Lo del bloque de 256 (d_scale, d_min, min_base: `block`, [rows,
// cols/256, 3]) no cambia. Los nibbles salen en `nibbles` [rows, cols/16] (escala en los 4 bits
// bajos, mínimo en los altos) y a y m quedan con la rejilla nueva.
struct DynamicGrid {
    const float* block = nullptr;
    uint8_t* nibbles = nullptr;
};

class Quantizer {
public:
    Quantizer(int max_rows, int max_cols, cudaStream_t stream = nullptr);
    ~Quantizer();
    Quantizer(const Quantizer&) = delete;
    Quantizer& operator=(const Quantizer&) = delete;

    // Todo en el dispositivo y fila a fila. w [rows, cols] se modifica; h [cols, cols]
    // se destruye; a y m [rows, cols] dan valor = a·código − m (con `dynamic`, salen cambiados).
    // Escribe codes [rows, cols].
    //
    // Con `act_order`, las columnas se cuantizan de mayor a menor diagonal de H (las que más
    // entran primero, con más columnas detrás donde repartir su error). La rejilla de cada peso
    // (a, m) es la suya: no cambia ni el formato ni los grupos, solo el orden. No se combina con
    // la rejilla dinámica, que va por grupos en orden.
    void run_device(double* w, double* h, float* a, float* m, int rows, int cols, double damp,
                    uint8_t* codes, int levels = 15, const DynamicGrid* dynamic = nullptr, bool act_order = false);

    // Igual con punteros de host, para pruebas.
    std::vector<uint8_t> run_host(const std::vector<double>& w, const std::vector<double>& h,
                                  const std::vector<float>& a, const std::vector<float>& m,
                                  int rows, int cols, double damp, int levels = 15, bool act_order = false);
    // Con la rejilla dinámica de hq31_g16 (8 niveles): `block` como en DynamicGrid, y devuelve
    // también los nibbles.
    std::vector<uint8_t> run_host_dynamic(const std::vector<double>& w, const std::vector<double>& h,
                                          const std::vector<float>& block, int rows, int cols, double damp,
                                          std::vector<uint8_t>& nibbles);

    cublasHandle_t cublas() const { return cublas_; }
    cudaStream_t stream() const { return stream_; }

private:
    int max_rows_, max_cols_;
    cudaStream_t stream_;
    cublasHandle_t cublas_ = nullptr;
    cusolverDnHandle_t solver_ = nullptr;
    double* err_ = nullptr;       // [max_rows, 128]
    double* work_ = nullptr;
    int work_size_ = 0;
    int* info_ = nullptr;
};

// HQ44 (hq44, kernels/matmul/hqs_v4_gemv.cuh): bloques de 256 pesos y 152 bytes.
constexpr int HQ44_BLOCK_BYTES = 152;
// a y m de cada peso de una matriz [rows, physical] de bloques.
void hq44_grid(const uint8_t* blocks, int rows, int physical, float* a, float* m);
// Códigos 0..15 de cada peso.
void hq44_codes(const uint8_t* blocks, int rows, int physical, uint8_t* codes);
// Sustituye los códigos de las primeras `logical` columnas; el relleno conserva los suyos.
void hq44_set_codes(uint8_t* blocks, const uint8_t* codes, int rows, int physical, int logical);

// hq31_g16 (kernels/matmul/matmul_hq31.cu): bloques de 256 pesos y 120 bytes, códigos 0..7. Peso =
// código · paso + mínimo del grupo de 16, que es a·código − m con a = paso y m = −mínimo.
constexpr int HQ31G16_BLOCK_BYTES = 120;
void hq31g16_grid(const uint8_t* blocks, int rows, int physical, float* a, float* m);
void hq31g16_codes(const uint8_t* blocks, int rows, int physical, uint8_t* codes);
void hq31g16_set_codes(uint8_t* blocks, const uint8_t* codes, int rows, int physical, int logical);
// d_scale, d_min y min_base de cada bloque, [rows, physical/256, 3].
void hq31g16_block_params(const uint8_t* blocks, int rows, int physical, float* out);
// Escribe los nibbles [rows, physical/16] que da la rejilla dinámica.
void hq31g16_set_nibbles(uint8_t* blocks, const uint8_t* nibbles, int rows, int physical);

} } // helios::gptq
