// kernels/matmul/quant_formats.hpp
// Tabla única de formatos de peso: qué kernel hace el matmul, el embedding, la descuantización
// a FP16 y el MoE de cada formato. Un formato nuevo se añade aquí (quant_formats.cpp) y no en
// cada op que lee pesos.

#pragma once

#include "kernels.hpp"
#include "dtype.hpp"

#include <cstdint>
#include <optional>

namespace helios {
namespace kernels {

struct QuantFormat {
    DTypeID id = 0;
    int bits = 0;    // solo los HQS v3, que comparten kernel con distinto ancho y grupo
    int group = 0;
    // Pesos [N, K] por entrada [M, K]; nullptr si el formato solo vale para expertos MoE.
    void (*matmul)(const QuantFormat&, const half* in, const void* w, half* out,
                   int M, int K, int N, cudaStream_t) = nullptr;
    // Filas de una tabla [vocab, dim]; nullptr si el formato no se usa para embeddings.
    void (*embedding)(const QuantFormat&, const int32_t* ids, const void* table, half* out,
                      int batch, int seq, int vocab, int dim, cudaStream_t) = nullptr;
    // La matriz entera a FP16 [N, K]; nullptr si no hay kernel (FP16 no lo necesita).
    void (*dequant)(const QuantFormat&, const void* w, half* out, int K, int N, cudaStream_t) = nullptr;
    // Expertos MoE en este formato, si el kernel de MoE los entiende.
    std::optional<MoeWeights> moe;
};

// nullptr si el formato no está en la tabla.
const QuantFormat* quant_format(DTypeID id);

}  // namespace kernels
}  // namespace helios
