// kernels/matmul/hqs_compact_common.cuh
// Lo que comparten los GEMV de cabecera compacta (hq41/hq51) y simétrica
// (hq42/hq52): la ventana de entrada en shared, el umbral del camino cuBLAS,
// las tres geometrías del autoajuste y el reparto de acumuladores de la A.

#pragma once

#include "hqs_common.cuh"

namespace helios {
namespace kernels {

// Same configs as matmul_hqs.cu — must match
// Ventana maxima del vector de entrada que se aloja en shared. Las matrices
// mas anchas se recorren en varias ventanas; el acumulador permanece en fp32.
// Debe ser multiplo de SUPER_BLOCK_SIZE y de 8 (copia vectorizada float4).
constexpr int COMPACT_INPUT_CHUNK = 16384;
static_assert((COMPACT_INPUT_CHUNK / hqs::SUPER_BLOCK_SIZE) % 2 == 0,
              "GEMV variant A alternates accumulators per superblock pair within a chunk");

// Batch (M>1): a partir de este M compensa dequant completo + cuBLAS GEMM
// frente al bucle de M GEMVs (el dequant lee el peso UNA vez; el bucle M veces)
constexpr int COMPACT_GEMM_THRESHOLD = 9;  // medido: el dequant cuesta ~420us fijos, el GEMV 48,8us cada uno -> equilibrio en 9, no en 4

// Candidatos del autoajuste (warps por fila x filas por bloque).
//
// Elegidos barriendo las 14 combinaciones legales sobre ocho formas reales de
// Qwen3-4B, Qwen3-8B y Gemma 4. Los anteriores eran 4x4, 2x8 y 4x1: los dos
// primeros no ganaban en NINGUNA forma y el 4x1 llegaba a tardar el doble que
// el mejor en down_proj (211,9 frente a 95,7 us en el 8B). Todo lo bueno vive
// en warps_por_fila de 1 o 2 con 4 u 8 filas por bloque; 1x1 y 8x4 son
// desastrosos en todas.
constexpr int CCA_WPR = 1, CCA_RPB = 4, CCA_BLOCK = CCA_WPR * CCA_RPB * 32;
constexpr int CCB_WPR = 2, CCB_RPB = 8, CCB_BLOCK = CCB_WPR * CCB_RPB * 32;
constexpr int CCC_WPR = 2, CCC_RPB = 4, CCC_BLOCK = CCC_WPR * CCC_RPB * 32;

// One warp per row (variant A) keeps two accumulators and alternates them per
// superblock, reducing each like the two warps of B/C and adding them in the
// same order: the tuned variant then changes speed, never the result.
template<int WARPS_PER_ROW>
__device__ __forceinline__ void rotate_single_warp(float& a, float& b) {
    if constexpr (WARPS_PER_ROW == 1) { const float t = a; a = b; b = t; }
}

} // namespace kernels
} // namespace helios
