// kernels/attention/attention_common.cuh
// Reparto en warps que comparten el decode (attention_decode.cu) y el prefill de
// referencia (attention.cu): las mismas 16 particiones y el mismo merge en FP32.

#pragma once

namespace helios {
namespace kernels {

constexpr int WARP_SIZE = 32;
// 16 warps/head (era 4): el decode lanza UN bloque por head — con 32 heads
// eran solo 4k threads para toda la GPU (hambre de paralelismo, 62% del
// tiempo a contexto profundo). Con 16 warps: 16k threads y cada warp recorre
// seq/16 posiciones. smem del merge: 16×(2+256)×4B ≈ 16.5 KB ✓
constexpr int ATTN_WARPS = 16;  // Warps per head
constexpr int ATTN_BLOCK = ATTN_WARPS * WARP_SIZE;  // 512 threads per block
constexpr int MAX_HD_PER_THREAD = 16;  // head_dim up to 512 (Gemma 4 global)
constexpr int MAX_HD2_PER_THREAD = 8;  // idem in half2 units
constexpr int SPLIT_WARPS = 1;
constexpr int SPLIT_BLOCKS = ATTN_WARPS / SPLIT_WARPS;

} // namespace kernels
} // namespace helios
