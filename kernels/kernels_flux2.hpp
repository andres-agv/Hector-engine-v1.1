// kernels/kernels_flux2.hpp
// FLUX.2 [klein]: transformer de difusión y VAE.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// FLUX.2 [klein]: el transformer de difusión (kernels/models/flux2.cu, src/diffusion/flux2/flux2_dit.cpp)
// ============================================================================
// LayerNorm sin afín de filas FP32 con modulación: (x - mu)/sigma * (1 + scale) + shift, a FP16.
void launch_flux2_ln_mod(const float* x, const half* shift, const half* scale, half* out, int rows, int width, float eps,
                         cudaStream_t stream);
// h (FP32) += gate[c] * y: el residuo con puerta de cada bloque.
void launch_flux2_gated_add(float* h, const half* gate, const half* y, int rows, int width, cudaStream_t stream,
                            bool tanh_gate = false);
void launch_flux2_to_f32(const half* in, float* out, size_t count, cudaStream_t stream);
// silu(primera mitad) * segunda mitad de cada fila, con zancadas de entrada y salida.
void launch_flux2_swiglu(const half* in, int in_stride, half* out, int out_stride, int rows, int half_width,
                         cudaStream_t stream);
// RMSNorm por cabeza de q y k con su peso, y RoPE de pares intercalados con las tablas cos/sin
// [fila, head_dim] desde la fila row0; v se copia si v_out es otro búfer. Puede ir en el sitio.
void launch_flux2_qk_prep(const half* q_in, const half* k_in, const half* v_in, int in_stride, half* q_out, half* k_out,
                          half* v_out, int out_stride, const half* q_norm, const half* k_norm, const float* cos_table,
                          const float* sin_table, int row0, int rows, int heads, int head_dim, float eps,
                          cudaStream_t stream);
// Salidas FP32 de los DiT que pasan del rango de FP16 (kernels/models/dit_f32.cu): out[M, N] = in · Wᵀ con
// W ya en FP16 y acumulación y salida FP32; un búfer por GPU para descuantizar W; y
// h += gate[c] · (y + bias[c]) con y en FP32 (bias puede ser nullptr).
void launch_dit_matmul_f32(const half* input, const half* weight, float* output, int M, int K, int N, cudaStream_t stream);
half* dit_weight_scratch(size_t count);
// Una proyección por cabezas en FP32 [filas, heads·head_dim] a FP16: + sesgo y, con `norm`, RMSNorm
// por cabeza y RoPE con las tablas cos/sin desde la fila row0 (q y k antes de la atención).
// `scale` (opcional, un float en la GPU) divide la salida: v, que no cabe en FP16 en algún bloque.
void launch_dit_head_prep_f32(const float* in, const half* bias, half* out, const half* norm, const float* cos_table,
                              const float* sin_table, const float* scale, int row0, int rows, int heads, int head_dim, float eps,
                              cudaStream_t stream);
// h += gate[c] · (y · escala + bias[c]); la escala es la de la fila (scale_stride 1), una para todo
// (0) o ninguna (scale nullptr).
void launch_flux2_gated_add_f32(float* h, const half* gate, const float* y, const half* bias, const float* scale, int scale_stride,
                                int rows, int width, cudaStream_t stream);
// La capa oculta de una MLP con GELU (tanh) en FP32: in [filas, width] + sesgo, GELU (queda en `in`)
// y a FP16 dividida por la escala de su fila (potencia de 2, en row_scale) para que quepa.
void launch_dit_gelu_scale_f32(float* in, const half* bias, half* out, float* row_scale, int rows, int width, cudaStream_t stream);
// La escala (potencia de 2) que deja |x + bias| en FP16, acumulada sobre varias llamadas: `reset` la
// pone a cero antes y `finalize` convierte el máximo acumulado en escala.
void launch_dit_abs_max_scale(const float* x, const half* bias, float* scale, size_t count, int width, bool reset, bool finalize,
                              cudaStream_t stream);
// Paso de Euler del flujo: latents (FP32) += dt * velocity, y su copia en FP16.
void launch_flux2_euler(float* latents, half* latents16, const half* velocity, float dt, size_t count, cudaStream_t stream);


// FLUX.2 [klein]: el VAE (kernels/models/flux2_vae.cu, src/diffusion/flux2/flux2_vae.cpp). FP32, NCHW.
// GroupNorm con afín (y SiLU si se pide); `partial` tiene 2·groups·(chunks + 1) doubles.
void launch_vae_group_norm(const float* x, float* out, int channels, size_t hw, int groups, const half* gamma, const half* beta,
                           float eps, bool silu, double* partial, int chunks, cudaStream_t stream);
// Solo las estadísticas: devuelve (media, 1/σ) de cada grupo, en `partial`.
const double* launch_vae_group_stats(const float* x, int channels, size_t hw, int groups, float eps, double* partial, int chunks,
                                     cudaStream_t stream);
// GroupNorm aplicado al leer la entrada de una convolución 3×3; `affine` (2·canales floats) es
// donde se deja como afín por canal.
struct VaeConvNorm {
    const double* stats = nullptr;       // GroupNorm; nulo: la norma RMS por píxel de `pixel_scale`
    const half* gamma = nullptr;
    const half* beta = nullptr;          // nulo: sin desplazamiento
    float* affine = nullptr;
    int channels_per_group = 1;
    bool silu = false;
    const float* pixel_scale = nullptr;  // factor por píxel de la entrada (launch_vae_rms_scale)
};
// La norma RMS por píxel de Qwen-Image-2.1 (F.normalize sobre canales · √C): scale[p] por píxel.
void launch_vae_rms_scale(const float* x, int channels, size_t hw, float* scale, cudaStream_t stream);
// out = x · scale[p] · γ[c]: la norma RMS aplicada sin convolución detrás.
void launch_vae_rms_apply(const float* x, const float* scale, const half* gamma, float* out, int channels, size_t hw,
                          cudaStream_t stream);
// out [out_channels, H, W] += el DupUp3D de in [in_channels, H/2, W/2] (ft copias temporales, la última).
void launch_vae_dup_up_add(const float* in, float* out, int in_channels, int out_channels, int H, int W, int ft, cudaStream_t stream);
// out [out_channels, H, W] += el AvgDown3D de in [in_channels, H·fs, W·fs] (ft copias temporales, la
// primera de relleno con ceros si ft = 2).
void launch_vae_avg_down_add(const float* in, float* out, int in_channels, int out_channels, int H, int W, int ft, int fs,
                             cudaStream_t stream);
// Atención de una cabeza en FP32 (TF32) sobre tokens × dim planos por canal ([dim, tokens]):
// out = softmax(QᵀK/√dim)·V. Hace `rows` consultas a la vez (0, todas); `scores`: rows × tokens floats.
void launch_vae_attention_f32(const float* q, const float* k, const float* v, float* out, int tokens, int dim, float* scores,
                              cudaStream_t stream, int rows = 0);
// Convolución k×k (1 o 3) con sesgo; pesos [Co, Ci·k·k] y sesgo en FP16 (los del HNF); H×W es la
// salida. `mode`: 0, paso 1 con relleno 1; 1, la entrada mide la mitad y se aumenta ×2 por el
// vecino más cercano; 2, la entrada mide el doble, paso 2 y un cero abajo y a la derecha (solo
// 3×3). Con `accumulate` se suma a lo que ya hay en `out` (el residuo); con `norm`, la entrada se
// normaliza al leerla (solo 3×3) y la multiplicación va en FP16; sin ella, en TF32 con los pesos
// pasados a FP32 en `weight32` (Co·Ci·k·k floats).
void launch_vae_conv(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels, int H,
                     int W, int kernel, int mode, bool accumulate, void* workspace, size_t workspace_bytes, float* weight32,
                     cudaStream_t stream, const VaeConvNorm* norm = nullptr);
// Convolución 1×1 por franjas de píxeles que puede escribir encima de su entrada: cada franja lee
// solo sus píxeles y se escribe después de calcularla entera. `out` puede empezar en `x` o en
// cualquier canal de `x` (con los mismos píxeles por canal).
void launch_vae_conv1x1_over(const float* x, const half* weight, const half* bias, float* out, int in_channels, int out_channels,
                             size_t pixels, void* workspace, size_t workspace_bytes, float* weight32, cudaStream_t stream);
void launch_vae_half_to_float(const half* in, float* out, size_t count, cudaStream_t stream);
// [C, P] FP32 ↔ [P, C] FP16, para la atención del bloque medio.
void launch_vae_to_tokens(const float* in, half* out, int channels, size_t pixels, cudaStream_t stream);
void launch_vae_from_tokens(const half* in, float* out, int channels, size_t pixels, cudaStream_t stream);

} // namespace kernels
} // namespace helios
