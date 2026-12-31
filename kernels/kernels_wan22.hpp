// kernels/kernels_wan22.hpp
// Wan 2.2: lo propio del transformer de difusión y del codificador UMT5 (kernels/models/wan22.cu).

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// RMSNorm con peso de filas FP32, a FP16 (el residuo del UMT5 pasa de FP16 en las últimas capas).
void launch_wan_rmsnorm_f32(const float* x, const half* weight, half* out, int rows, int width, float eps, cudaStream_t stream);
// q o k del DiT, en el sitio: + sesgo, RMSNorm con peso sobre la fila ENTERA (todas las cabezas
// juntas) y, si hay tablas [fila, head_dim], RoPE de pares intercalados por cabeza.
void launch_wan_qk_norm(half* x, const half* bias, const half* weight, const float* cos_table, const float* sin_table,
                        int rows, int width, int head_dim, float eps, cudaStream_t stream);
// LayerNorm con peso y sesgo de filas FP32, a FP16.
void launch_wan_ln_affine(const float* x, const half* weight, const half* bias, half* out, int rows, int width, float eps,
                          cudaStream_t stream);
// GELU (tanh) de x + sesgo, en el sitio.
void launch_wan_gelu_bias(half* x, const half* bias, size_t count, int width, cudaStream_t stream);
// h (FP32) += y · escala de su fila + sesgo; y en FP16 o FP32 (la otra, nullptr); escala y sesgo,
// opcionales.
void launch_wan_add(float* h, const half* y16, const float* y32, const float* row_scale, const half* bias, size_t count, int width,
                    cudaStream_t stream);
// GELU (tanh) de gate por up, los dos FP32; cada fila sale en FP16 dividida por una potencia de 2
// (row_scale) para que quepa. launch_wan_add la deshace tras mlp.down.
void launch_wan_geglu_scale(const float* gate, const float* up, half* out, float* row_scale, int rows, int width,
                            cudaStream_t stream);
// Atención bidireccional del UMT5: sin dividir por √dim y con sesgo relativo. buckets [n, n]
// (consulta, clave) dice qué fila de rel_bias [cubos, cabezas] toca. n ≤ kWanTextMax.
constexpr int kWanTextMax = 512;
void launch_wan_text_attention(const half* q, const half* k, const half* v, const uint8_t* buckets, const half* rel_bias, half* out,
                               int n, int heads, int head_dim, cudaStream_t stream);
// Atención cruzada de `queries` filas sobre `keys` claves, sin máscara, con cabezas de 128
// (kernels/attention/attention_prefill_flash.cu). false si la GPU no puede.
bool launch_attention_cross_flash_fp16(const half* q, const half* k, const half* v, half* out, int queries, int keys, int heads,
                                       int head_dim, float scale, cudaStream_t stream, bool fp16_sums = false);
// Paso de Euler: la velocidad sale de proj_out por parches (sub-puesto, canal) y los latentes
// entran a patch_in por canales (canal, sub-puesto): latents[c·patch + p] += dt · velocity[p·channels + c].
void launch_wan_euler(float* latents, half* latents16, const half* velocity, float dt, size_t count, int channels, int patch,
                      cudaStream_t stream);

// El decodificador del VAE (kernels/models/wan22_vae.cu, src/diffusion/wan22/wan22_vae.cpp), cuadro a cuadro.
// La entrada de una convolución temporal, a FP16: con `gamma`, x · scale[p] · γ[c] y SiLU (la norma
// RMS por píxel, con el factor de launch_vae_rms_scale); sin él, tal cual.
void launch_wan_vae_input(const float* x, const half* gamma, const float* pixel_scale, half* out, int channels, size_t hw,
                          cudaStream_t stream);
// Convolución causal 3×3×3 de un cuadro: `frames` son las entradas FP16 [Ci, H, W] de los dos
// cuadros anteriores y del actual (nulo: ceros). Pesos [Co, 3·Ci, 3, 3] con el tiempo por fuera, del
// más antiguo al actual. Con `accumulate` se suma a `out` (FP32).
void launch_wan_vae_conv3(const half* const (&frames)[3], const half* weight, const half* bias, float* out, int in_channels,
                          int out_channels, int H, int W, bool accumulate, void* workspace, size_t workspace_bytes, cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
