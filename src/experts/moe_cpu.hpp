// Expertos de un MoE calculados en la CPU, para los que no están en la VRAM.
//
// Formatos: hq44 y hq52 (kernels/matmul/hqs_v4_gemv.cuh y hqs_common.cuh), hq31_g16 (src/experts/moe_cpu_hq3.cpp),
// y nvfp4 y mxfp8, los de Inkling 2 (kernels/moe/moe_fp4.cu; src/experts/moe_cpu_fp4.cpp). Pide
// AVX2, FMA y F16C, que se miran al ejecutar (el motor se compila para x86-64-v2).
//
// La entrada pasa a 16 bits por superbloque de 256 y cada superbloque se suma entero en 32 bits:
// código (hasta 31) por escala (hasta 31) por entrada, sin desbordar. El error de ese redondeo
// es de 1e-4, por debajo del FP16 en que la tarjeta deja los pasos intermedios.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class CpuPool;

namespace moe_cpu {

enum class Format : uint8_t { None, HQ44, HQ52, NVFP4, MXFP8, HQ31G16 };
enum class Activation : uint8_t { Gelu, Silu, Inkling };

bool supported();                       // ¿tiene esta CPU lo que hace falta?
Format format_named(const std::string& dtype);   // el del HNF; None si la CPU no lo calcula
size_t block_bytes(Format format);      // bytes por cada 256 pesos de una fila
bool fits(Format format, int columns);  // ¿valen esas columnas? hq, de 256 en 256; fp4 y fp8, de 32 en 32
inline size_t row_bytes(Format format, int columns) { return size_t(columns) * block_bytes(format) / 256; }

// Un vector de entrada, preparado una vez para todas las filas.
struct Input {
    int columns = 0;                    // múltiplo de 32
    std::vector<float> x;               // [columns], para mxfp8
    std::vector<int16_t> q;             // [columns]
    std::vector<float> step;            // [columns / 256, hacia arriba]
    std::vector<float> group_sum;       // [columns / 16], para el mínimo de hq44
};
void prepare(const float* x, int columns, Input& out);
void widen(const uint16_t* half, int count, float* out);
// sums[i] += x[i] · scale, con la misma FMA que la suma del Runner (así run_batch da sus mismos bits).
void accumulate(const float* x, float scale, int count, float* sums);

// out[r] = fila r de `weights` · entrada, para `rows` filas seguidas.
void rows_dot(Format format, const uint8_t* weights, int rows, const Input& input, float* out);

// out[i] = act(gate_up[i]) * gate_up[I + i], y ceros de I a P.
// Inkling recorta con tanh la puerta (a gate_cap) y la otra mitad (a up_cap).
void gate(Activation act, const float* gate_up, int I, int P, float* out, float gate_cap = 0.0f, float up_cap = 0.0f);

struct Shape {
    int H = 0, I = 0, P = 0;            // gate_up es [2I, H] y down [H, P]
    Format gate_up = Format::None, down = Format::None;
    Activation act = Activation::Silu;
    float gate_cap = 0.0f, up_cap = 0.0f;
};
struct Expert {
    const uint8_t* gate_up = nullptr;
    const uint8_t* down = nullptr;
    float weight = 0.0f;
    float gate_up_factor = 1.0f, down_factor = 1.0f;   // los de nvfp4
};

// Un experto con varios tokens (el prefill corto): sus filas de entrada en `inputs` y el peso de cada uno.
struct BatchExpert {
    const uint8_t* gate_up = nullptr;
    const uint8_t* down = nullptr;
    const int32_t* tokens = nullptr;    // [count], filas de `inputs`
    const float* weights = nullptr;     // [count]
    int count = 0;
    float gate_up_factor = 1.0f, down_factor = 1.0f;
};
// sums[t] += Σ peso · experto(inputs[t]) sobre los expertos que usa cada token (src/experts/moe_cpu_batch.cpp).
// `inputs` es [L, H] en FP16 y `sums`, [L, H] en FP32. Cada trozo de pesos se lee una vez para todos sus tokens.
void run_batch(CpuPool& pool, const Shape& shape, const BatchExpert* experts, int count, const uint16_t* inputs, int L,
               float* sums);

// Suma ponderada de las salidas de unos cuantos expertos con la misma entrada (FP16).
class Runner {
public:
    explicit Runner(CpuPool& pool) : pool_(pool) {}
    void run(const Shape& shape, const uint16_t* input, const Expert* experts, int count, float* sums);

private:
    CpuPool& pool_;
    Input input_;
    std::vector<Input> down_input_;
    std::vector<float> wide_, gate_up_, hidden_, rows_;
};

}  // namespace moe_cpu
}  // namespace helios
