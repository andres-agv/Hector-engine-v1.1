#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace helios {
namespace kernels {

// Process-wide cuBLAS context shared by text matmuls and the one-shot visual
// tower. Keeping a single handle avoids a second internal workspace and keeps
// stream selection consistent with the existing matmul path.
cublasHandle_t cublas_handle_for_stream(cudaStream_t stream);

// Scratch FP16 donde el prefill descomprime una matriz entera antes del GEMM de cuBLAS. Uno solo
// por GPU para todos los formatos (HQ4.1/5.1/4.2/5.2, HQ8, x.3, HQ4.4, HQ3.1): se usan uno tras
// otro en el mismo stream, así que no hace falta una copia por formato. Crece hasta la matriz más
// grande que haya visto; al crecer, cudaFree espera a la GPU, así que nadie lee el viejo.
// Lanza std::runtime_error si no hay VRAM.
half* dequant_scratch(size_t elements);

// Bytes que ocupa hoy ese scratch en la GPU activa (para contarlo en el reparto de VRAM).
size_t dequant_scratch_bytes();

} // namespace kernels
} // namespace helios
