// kernels/kernels_glimmer.hpp
// Muse Glimmer 1.5: las normas del modelo sobre un residuo FP32 (kernels/models/glimmer.cu).

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace helios {
namespace kernels {

// out = x · rms(x)⁻¹ · (offset + peso), por fila: la entrada de cada subcapa. El HNF guarda el peso centrado en 0.
void launch_glimmer_norm(const float* x, const half* weight, half* out, int rows, int width, float eps, float offset,
                         cudaStream_t stream);
void launch_glimmer_norm(const half* x, const half* weight, half* out, int rows, int width, float eps, float offset,
                         cudaStream_t stream);   // puede ir en el sitio
// residuo += y · rms(y)⁻¹ · (offset + peso): la norma de salida de una subcapa y su suma.
void launch_glimmer_add_norm(const half* y, const half* weight, float* residual, int rows, int width, float eps,
                             float offset, cudaStream_t stream);

// El borrador (kernels/models/glimmer_draft.cu). Copia el residuo a sus columnas de las capas capturadas, en FP16.
void launch_glimmer_capture(const float* x, half* out, int rows, int width, int out_width, cudaStream_t stream);
void launch_draft_widen(const half* x, float* out, int rows, int width, cudaStream_t stream);
// y[t] = Σ_toma (base[toma] + delta[t, toma, grupo]) · x[t − toma], sin salir del bloque. Va a `out`, o se suma a
// `residual` si no es nulo. delta [filas, delta_width] y base [tomas, width] empiezan en el lado que toque.
void launch_draft_conv(const half* x, const half* delta, const half* base, half* out, float* residual, int rows, int width, int taps,
                       int group, int delta_width, cudaStream_t stream);
// Los k mayores de cada fila, en orden: ids y valores [filas, k].
void launch_draft_topk(const half* logits, int32_t* ids, float* values, int rows, int vocab, int k, cudaStream_t stream);
// Elige un candidato por fila; cada uno depende del anterior, y el primero de `anchor`.
void launch_draft_select(const int32_t* anchor, const int32_t* ids, const float* values, const half* state, const half* before,
                         const half* after, int32_t* out, int rows, int k, int rank, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
