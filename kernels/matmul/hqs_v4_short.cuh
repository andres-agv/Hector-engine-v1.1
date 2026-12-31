// HQ44 GEMV de expertos con filas cortas (1 o 2 superbloques de 256), para decode.
//
// El `down` de los expertos de 512 (Qwen 3.6, MiniCPM5) tiene dos superbloques por fila. Con un warp
// por fila (gemv_hq44_indexed_kernel), cada warp lee 304 bytes y espera la latencia de memoria sin
// nada más en vuelo: iba al 47 % del ancho de banda en la 4070 Ti, frente al 85 % del `gate_up`. Aquí
// cada warp toma RPW filas seguidas, que en memoria son S·RPW superbloques contiguos, y pide los cuatro
// a la vez antes de calcular, como hq44_superblocks<4> (hqs_v4_gemv.cuh). La cuenta de cada fila
// va en el mismo orden que allí: su resultado es el mismo salvo el redondeo de sumar por superbloques.
#pragma once
#include "hqs_v4_gemv.cuh"
namespace helios { namespace kernels { namespace hqs_v4 {

// Las sumas de RPW filas de S superbloques que empiezan en `first`; x es la entrada entera (S·256).
template<int S, int RPW>
__device__ __forceinline__ void hq44_short_rows(const uint8_t* first, const half* x, int lane, float (&out)[RPW]) {
    constexpr int U = S * RPW;
    static_assert(U <= 4, "las cabeceras caben para cuatro superbloques por warp");
    uint32_t header = 0;
    {
        const int u = lane >> 3, w = lane & 7;
        if (u < U && w < 6) header = *reinterpret_cast<const uint32_t*>(first + size_t(u) * BLOCK_BYTES + w * 4);
    }
    uint32_t codes[U];
    #pragma unroll
    for (int u = 0; u < U; ++u)
        codes[u] = *reinterpret_cast<const uint32_t*>(first + size_t(u) * BLOCK_BYTES + HEADER_BYTES + lane * 4);
    const int group = lane >> 1;
    const int sbit = 32 + group * 5, mbit = 112 + group * 5;
    #pragma unroll
    for (int r = 0; r < RPW; ++r) out[r] = 0.0f;
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        const int base = u * 8;
        const uint32_t w0 = __shfl_sync(0xffffffffu, header, base);
        const uint32_t s_lo = __shfl_sync(0xffffffffu, header, base + (sbit >> 5));
        const uint32_t s_hi = __shfl_sync(0xffffffffu, header, base + (sbit >> 5) + 1);
        const uint32_t m_lo = __shfl_sync(0xffffffffu, header, base + (mbit >> 5));
        const uint32_t m_hi = __shfl_sync(0xffffffffu, header, base + (mbit >> 5) + 1);
        const float d = __half2float(__ushort_as_half(uint16_t(w0 & 0xffffu)));
        const float dmin = __half2float(__ushort_as_half(uint16_t(w0 >> 16)));
        const float a = d * float(__funnelshift_r(s_lo, s_hi, sbit & 31) & 31u);
        const float m = dmin * float(__funnelshift_r(m_lo, m_hi, mbit & 31) & 31u);
        const float4 raw = *reinterpret_cast<const float4*>(x + (u % S) * 256 + lane * 8);
        const half2* xv = reinterpret_cast<const half2*>(&raw);
        float sq = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(xv[i]);
            const unsigned byte = (codes[u] >> (i * 8)) & 0xffu;
            sq = fmaf(float(byte & 15u), v.x, sq);
            sq = fmaf(float(byte >> 4), v.y, sq);
            sx += v.x + v.y;
        }
        out[u / S] = fmaf(a, sq, out[u / S]);
        out[u / S] = fmaf(-m, sx, out[u / S]);
    }
}

// Un bloque de 8 warps; cada warp, RPW filas de un experto elegido. Como gemv_hq44_indexed_kernel:
// el experto se mira en `indices` al ejecutar (el grafo congela los argumentos) y, con caché, en su mapa.
template<int S, int RPW>
__global__ void gemv_hq44_indexed_short_kernel(const half* __restrict__ input, const int32_t* __restrict__ indices,
                                               const uint8_t* __restrict__ weights, half* __restrict__ output,
                                               size_t expert_stride, int input_stride, int N,
                                               const int32_t* __restrict__ slot_map, const uint8_t* __restrict__ cache) {
    constexpr int kWarps = 8, kRowsPerBlock = kWarps * RPW;
    const int blocks_per_expert = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    const int slot = blockIdx.x / blocks_per_expert;
    const int expert = indices[slot];
    const uint8_t* matrix = weights + size_t(expert) * expert_stride;
    if (slot_map) {
        const int cached = slot_map[expert];
        matrix = cached >= 0 ? cache + size_t(cached) * expert_stride : weights + size_t(-1 - cached) * expert_stride;
    }
    const int lane = threadIdx.x & 31;
    const int first_row = (blockIdx.x % blocks_per_expert) * kRowsPerBlock + (threadIdx.x >> 5) * RPW;
    if (first_row >= N) return;
    float out[RPW];
    hq44_short_rows<S, RPW>(matrix + size_t(first_row) * S * BLOCK_BYTES, input + size_t(slot) * input_stride, lane, out);
    #pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float v = out[r];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
        if (lane == 0) output[size_t(slot) * N + first_row + r] = __float2half(v);
    }
}

// ¿Vale este camino? Filas de 1 o 2 superbloques, un número de filas que reparte entero y la
// entrada de cada experto alineada a 16 bytes (se lee con float4).
static inline bool short_rows_fit(const half* in, int input_stride, int K, int N) {
    const int s = K / 256;
    return (s == 1 || s == 2) && N % (4 / s) == 0 && (reinterpret_cast<uintptr_t>(in) & 15u) == 0 &&
           input_stride % 8 == 0;
}

static void launch_gemv2_indexed_short(const half* in, const int32_t* indices, const uint8_t* weights, half* out,
                                       size_t expert_stride, int input_stride, int slots, int K, int N,
                                       cudaStream_t stream, const int32_t* slot_map, const uint8_t* cache) {
    const auto go = [&](auto kernel, int rows_per_warp) {
        const int blocks = slots * ((N + 8 * rows_per_warp - 1) / (8 * rows_per_warp));
        kernel<<<blocks, 256, 0, stream>>>(in, indices, weights, out, expert_stride, input_stride, N, slot_map, cache);
    };
    if (K == 512) go(gemv_hq44_indexed_short_kernel<2, 2>, 2);
    else go(gemv_hq44_indexed_short_kernel<1, 4>, 4);
}

}}}  // namespace helios::kernels::hqs_v4
