// kernels/kernels_matmul.hpp
// Multiplicaciones: GEMV/GEMM cuantizados por formato, FP16 y cuBLAS.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// MATMUL HQS LAUNCH FUNCTIONS
// ============================================================================



void launch_matmul_hq31(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

// HQ3.1 with groups of 16 (120 B per 256 weights). K must be a multiple of 256.
void launch_matmul_hq31_g16(const half* input, const uint8_t* weights, half* output,
                            int M, int K, int N, cudaStream_t stream = nullptr);
// Una fila de entrada con una geometría concreta de las que el GEMV elige al arrancar.
// Para las pruebas: las tres tienen que dar el mismo resultado bit a bit.
constexpr int HQ31_GEMV_GEOMETRIES = 3;
void launch_gemv_hq31_geometry(int geometry, bool g16, const half* input, const uint8_t* weights, half* output,
                               int K, int N, cudaStream_t stream = nullptr);
// Both HQ3.1 layouts expanded to an FP16 [N, K] matrix; K must be a multiple of 256.
void launch_dequant_hq31(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream = nullptr);
void launch_dequant_hq31_g16(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_hq31_g16(const int32_t* indices, const uint8_t* table, half* output,
                               int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream = nullptr);
// Expertos MoE en hq31_g16, uno por hueco de `indices` (como launch_gemv_hq52_indexed).
void launch_gemv_hq31_g16_indexed(const half* input, const int32_t* indices, const uint8_t* weights, half* output,
                                  size_t expert_stride, int input_stride, int slots, int K, int N,
                                  cudaStream_t stream, const int32_t* slot_map = nullptr,
                                  const uint8_t* cache = nullptr);

void launch_matmul_hq41(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

void launch_matmul_hq51(
    const half* input,
    const uint8_t* weights,
    half* output,
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

void launch_matmul_hq42(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream = nullptr
);

void launch_matmul_hq52(
    const half* input, const uint8_t* weights, half* output,
    int M, int K, int N, cudaStream_t stream = nullptr
);
void launch_dequant_hq52(const uint8_t*, half*, int K, int N, cudaStream_t stream = nullptr);
// Expertos MoE en HQ5.2: un GEMV [N, K] por cada uno de los `slots` expertos de
// `indices`, que se leen al ejecutar (capturable en un CUDA Graph). Mismos bits que
// launch_matmul_hq52 con M = 1. Ver launch_moe_experts_decode para slot_map y cache.
void launch_gemv_hq52_indexed(const half* input, const int32_t* indices, const uint8_t* weights, half* output,
                              size_t expert_stride, int input_stride, int slots, int K, int N,
                              cudaStream_t stream, const int32_t* slot_map = nullptr,
                              const uint8_t* cache = nullptr);

// Experimental x.3. group is part of the on-disk dtype (16 or 32).
void launch_matmul_hqs_v3(const half*, const uint8_t*, half*, int M, int K, int N,
                           int bits, int group, cudaStream_t stream = nullptr);
void launch_embedding_hqs_v3(const int32_t*, const uint8_t*, half*, int batch, int seq,
                              int vocab, int dim, int bits, int group, cudaStream_t stream = nullptr);
void launch_dequant_hqs_v3(const uint8_t*, half*, int K, int N,
                           int bits, int group, cudaStream_t stream = nullptr);

// FQ4 (fq4_g256): los 4 bits publicados de Muse Glimmer, 132 B por 256 pesos, con la entrada en INT8 por fila.
// Primero se cuantiza la entrada, una vez para todas las matrices que la comparten, y luego se multiplica. N,
// múltiplo de 8; K, de 256.
size_t fq4_input_bytes(int M, int K);
void launch_quantize_fq4_input(const half* x, void* input, int M, int K, cudaStream_t stream = nullptr);
void launch_matmul_fq4(const void* input, const uint8_t* weights, half* out, int M, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_fq4(const int32_t* indices, const uint8_t* table, half* output, int batch_size, int seq_len,
                          int vocab_size, int dim, cudaStream_t stream = nullptr);

// HQS v4 (hq44): affine 4-bit with 5-bit group scales and mins, 152 B per 256 weights.
void launch_matmul_hq44(const half*, const uint8_t*, half*, int M, int K, int N, cudaStream_t stream = nullptr);
void launch_dequant_hq44(const uint8_t*, half*, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_hq44(const int32_t* indices, const uint8_t* table, half* output,
                            int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream = nullptr);
// HQ8: symmetric 8-bit HQS (kernels/matmul/hq8_gemv.cuh).
void launch_matmul_hq8(const half*, const uint8_t*, half*, int M, int K, int N, cudaStream_t stream = nullptr);
void launch_dequant_hq8(const uint8_t*, half*, int K, int N, cudaStream_t stream = nullptr);
void launch_embedding_hq8(const int32_t* indices, const uint8_t* table, half* output,
                           int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream = nullptr);

// FP16 x FP16 matmul (for activations, non-quantized weights)
void launch_matmul_fp16(
    const half* A,          // [M, K]
    const half* B,          // [K, N]
    half* C,                // [M, N]
    int M, int K, int N,
    cudaStream_t stream = nullptr
);

// ============================================================================
// MATMUL cuBLAS ACCELERATED (dequant + tensor cores)
// ============================================================================



void launch_matmul_fp16_cublas(
    const half* A, const half* B, half* C,
    int M, int K, int N, cudaStream_t stream = nullptr
);
// La salida por `alpha`, aplicado en FP32 antes de pasar a FP16.
void launch_matmul_fp16_cublas_scaled(
    const half* A, const half* B, half* C,
    int M, int K, int N, float alpha, cudaStream_t stream = nullptr,
    bool accumulate = false   // C += en vez de C =
);

// logits [rows, N] += up · (down · x), con x [rows, K], down [rank, K] y up traspuesta [rank, N]; `mid` son
// rows · rank floats de trabajo (src/inference/head_lora.hpp).
void launch_head_lora(const half* x, const half* down, const half* up, float* mid, half* logits, int rows, int K, int N, int rank,
                      cudaStream_t stream = nullptr);

} // namespace kernels
} // namespace helios
