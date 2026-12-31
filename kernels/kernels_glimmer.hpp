// kernels/kernels_glimmer.hpp
// Muse Glimmer 1.5: las normas del modelo sobre un residuo FP32 (kernels/models/glimmer.cu).

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace helios {
namespace kernels {

// out = x · rms(x)⁻¹ · (offset + peso), por fila: la entrada de cada subcapa. El HNF guarda el peso centrado en 0.
void launch_glimmer_norm(const float* x, const half* weight, half* out, int rows, int width, float eps, float offset,
                         cudaStream_t stream);
// residuo += y · rms(y)⁻¹ · (offset + peso): la norma de salida de una subcapa y su suma.
void launch_glimmer_add_norm(const half* y, const half* weight, float* residual, int rows, int width, float eps,
                             float offset, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
