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

// Atención con caché de hasta 16 filas y cabezas de 128, con las claves partidas entre muchos CTA (glimmer_attention.cu).
// Como la de prefill: la fila r está en past_len + r y ve hasta ella, o todo hasta la última con `full`; con ventana, solo
// las últimas `window`. La caché es un anillo de `slots` puestos, en FP16 o en 8 bits. Falso si aquí no se puede.
constexpr int GLIMMER_FEW_ROWS = 16;
size_t glimmer_few_rows_workspace_bytes(int heads);
bool glimmer_few_rows_fits(int rows, int heads, int kv_heads, int head_dim);
bool launch_glimmer_few_rows(const half* q, const half* k, const half* v, half* out, void* workspace, int rows, int past_len,
                             int heads, int kv_heads, float scale, int window, int slots, bool full, cudaStream_t stream);
bool launch_glimmer_few_rows(const half* q, const uint8_t* k, const uint8_t* v, half* out, void* workspace, int rows, int past_len,
                             int heads, int kv_heads, float scale, int window, int slots, bool full, cudaStream_t stream);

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

// La torre de visión (kernels/models/glimmer_vision.cu). Descomprime una matriz a FP16: q4a_b32 o, si no, q8_b32.
void launch_glimmer_vision_dequant(const uint8_t* weights, bool four_bits, half* out, int rows, int columns, cudaStream_t stream);
// x = gelu(x + sesgo), exacta y en el sitio; el sesgo puede ser nulo.
void launch_glimmer_vision_bias_gelu(half* x, const half* bias, int rows, int width, cudaStream_t stream);
// residuo += y · scale + sesgo.
void launch_glimmer_vision_residual(float* residual, const half* y, const half* bias, int rows, int width, float scale, cudaStream_t stream);
void launch_glimmer_vision_norm(const float* x, const half* weight, const half* bias, half* out, int rows, int width, float eps,
                                cudaStream_t stream);
// Suma el sesgo y reparte en cabezas rellenas hasta 128, girando con (columna, fila) si hay `positions`; y al revés.
void launch_glimmer_vision_heads(const half* x, const half* bias, const int32_t* positions, half* out, int rows, int heads, int dim,
                                 float theta, cudaStream_t stream);
void launch_glimmer_vision_unpad(const half* x, half* out, int rows, int heads, int dim, cudaStream_t stream);
// Filas de x en el orden de `order`, de `taps` en `taps` con las columnas intercaladas: [rows, width · taps].
void launch_glimmer_vision_gather(const half* x, const int32_t* order, half* out, int rows, int width, int taps, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
