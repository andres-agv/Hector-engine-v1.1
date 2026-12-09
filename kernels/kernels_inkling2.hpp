// kernels/kernels_inkling2.hpp
// Inkling 2: las piezas propias del modelo (kernels/inkling2.cu). Las filas son los tokens del paso.

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// Los estados de bloque que lee el residuo por atención de bloques, cada uno [filas, ancho] en FP32.
constexpr int kInklingMaxStates = 8;
struct InklingStates {
    const float* ptr[kInklingMaxStates] = {};
    int count = 0;
};

// RMSNorm por fila, con peso o sin él (weight nullptr); entrada y salida en FP16 o FP32.
void launch_inkling_rmsnorm(const void* x, bool x_half, const half* weight, void* out, bool out_half, int rows, int width,
                            float eps, cudaStream_t stream);
// out = Σ softmax(q · rms(s) / √ancho) · rms(s) sobre s en [estados..., actual].
void launch_inkling_block_res(const InklingStates& states, const float* current, const float* query, float* out, int rows,
                              int width, float eps, cudaStream_t stream);
// Convolución causal de `kernel` tomas por canal, con residuo; `state` [kernel-1, canales] FP32 se
// lee y se deja con las últimas entradas. Estática: weight [canales, kernel] (la última toma es el
// token actual). Dinámica (dynamic [filas, heads·kernel]): weight [kernel, canales] por distancia.
void launch_inkling_conv(const half* x, const half* weight, const half* dynamic, float* state, void* out, bool out_half,
                         int rows, int channels, int kernel, int heads, cudaStream_t stream);
// Norma por cabeza de [filas, heads, dim]. Modo 0: × escala (si la hay), recorte L2 a `clip` y, con
// alpha > 0, × (1 + alpha·ln(max((pos+1)/floor, 1))). Modo 1: RMSNorm sin peso con `eps`.
void launch_inkling_head_norm(const void* x, bool x_half, const half* scale, void* out, bool out_half, int rows, int heads,
                              int dim, int mode, float clip, float eps, int position0, float floor_, float alpha,
                              cudaStream_t stream);
// Atención sin RoPE: q [filas, heads, dim]; k y v [posiciones, kv_heads, dim] desde la 0; rel
// [filas, heads, rel_dim] FP32; tabla [rel_dim, extent]; sumidero [filas, heads]. window 0: completa.
void launch_inkling_attention(const half* q, const half* k, const half* v, const float* rel, const half* table,
                              const half* sink, half* out, int rows, int heads, int kv_heads, int dim, int rel_dim,
                              int extent, int position0, int window, cudaStream_t stream);
// [rms(h), rms(m)] → [filas, 2·ancho] FP16, y (1 - tanh(f)) · h + tanh(g) · m.
void launch_inkling_gate_input(const float* h, const float* m, half* out, int rows, int width, float eps, cudaStream_t stream);
void launch_inkling_gate_mix(const float* h, const float* m, const half* f, const half* g, float* out, size_t count,
                             cudaStream_t stream);
// Enrutador sigmoide con sesgo de corrección: índices [filas, top_k] y pesos normalizados × scale.
void launch_inkling_route(const float* logits, const float* bias, int32_t* indices, float* weights, int rows, int experts,
                          int top_k, float scale, cudaStream_t stream);
// out = a + b (b en FP16 o FP32).
void launch_inkling_add(const float* a, const void* b, bool b_half, float* out, size_t count, cudaStream_t stream);
// out = src (FP16 → FP32): los vectores de una imagen sobre los embebidos ya normalizados.
void launch_inkling_put_rows(const half* src, float* out, size_t count, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
