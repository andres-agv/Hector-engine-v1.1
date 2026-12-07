// hq44 GEMV over several input rows at once, for short prefills (a few tokens).
// Each lane decodes its 8 weights of a superblock once and applies them to up to
// MR input rows, so the weights are read once per launch instead of once per row
// (the per-row GEMV loop) or expanded to FP16 first (the dequant + cuBLAS path).
// A Qwen 3.5 9B turn prefills its new tokens in several small batches, one per
// saved linear-state point, and each batch walks every weight of the model.
#pragma once
#include "hqs_v4_gemv.cuh"
namespace helios { namespace kernels { namespace hqs_v4 {

// WPR warps share one output row (strided over superblocks); RPB rows per block.
// Rows r >= M are skipped; output is [M][N], input [M][K], both row-major.
template<int WPR, int RPB, int MR>
__global__ void gemv_hq44_multi_kernel(const half* __restrict__ input, const uint8_t* __restrict__ weights,
                                       half* __restrict__ output, int M, int K, int N) {
    __shared__ float s_partial[RPB * WPR * MR];
    const int threads_per_row = WPR * 32;
    const int row_group = threadIdx.x / threads_per_row;
    const int local = threadIdx.x % threads_per_row;
    const int warp = local / 32, lane = local % 32;
    const int row = blockIdx.x * RPB + row_group;
    const int total_sb = K / 256;
    const uint8_t* row_weights = weights + size_t(row < N ? row : 0) * total_sb * BLOCK_BYTES;
    const int group = lane >> 1;
    float acc[MR];
    #pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;

    for (int sb = warp; row < N && sb < total_sb; sb += WPR) {
        const uint8_t* block = row_weights + size_t(sb) * BLOCK_BYTES;
        // The 24-byte header is read as six words by lanes 0-5 and shared with
        // shuffles, as in hq44_superblocks (hqs_v4_gemv.cuh).
        const uint32_t header = lane < 6 ? *reinterpret_cast<const uint32_t*>(block + lane * 4) : 0u;
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(block + HEADER_BYTES + lane * 4);
        const int sbit = 32 + group * 5, mbit = 112 + group * 5;
        const uint32_t w0 = __shfl_sync(0xffffffffu, header, 0);
        const uint32_t s_lo = __shfl_sync(0xffffffffu, header, sbit >> 5);
        const uint32_t s_hi = __shfl_sync(0xffffffffu, header, (sbit >> 5) + 1);
        const uint32_t m_lo = __shfl_sync(0xffffffffu, header, mbit >> 5);
        const uint32_t m_hi = __shfl_sync(0xffffffffu, header, (mbit >> 5) + 1);
        const float a = __half2float(__ushort_as_half(uint16_t(w0 & 0xffffu))) *
                        float(__funnelshift_r(s_lo, s_hi, sbit & 31) & 31u);
        const float m = __half2float(__ushort_as_half(uint16_t(w0 >> 16))) *
                        float(__funnelshift_r(m_lo, m_hi, mbit & 31) & 31u);
        float w[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned byte = (packed >> (i * 8)) & 0xffu;
            w[2 * i] = fmaf(a, float(byte & 15u), -m);
            w[2 * i + 1] = fmaf(a, float(byte >> 4), -m);
        }
        const half* x = input + size_t(sb) * 256 + lane * 8;
        #pragma unroll
        for (int r = 0; r < MR; ++r) {
            if (r >= M) break;
            const float4 raw = *reinterpret_cast<const float4*>(x + size_t(r) * K);
            const half2* h = reinterpret_cast<const half2*>(&raw);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = __half22float2(h[i]);
                s = fmaf(w[2 * i], v.x, s);
                s = fmaf(w[2 * i + 1], v.y, s);
            }
            acc[r] += s;
        }
    }

    #pragma unroll
    for (int r = 0; r < MR; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
        if (lane == 0) s_partial[(row_group * WPR + warp) * MR + r] = v;
    }
    __syncthreads();
    if (warp == 0 && lane < MR && lane < M && row < N) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < WPR; ++w) v += s_partial[(row_group * WPR + w) * MR + lane];
        output[size_t(lane) * N + row] = __float2half(v);
    }
}

// Needs a 16-byte aligned input (K is a multiple of 256, so every row is too).
static inline bool multi_input_ok(const half* in) {
    return (reinterpret_cast<uintptr_t>(in) & 15u) == 0;
}

template<int WPR, int RPB, int MR>
static void launch_gemv_multi(const half* in, const uint8_t* weights, half* out, int M, int K, int N,
                              cudaStream_t stream) {
    const int blocks = (N + RPB - 1) / RPB;
    for (int first = 0; first < M; first += MR) {
        const int rows = M - first < MR ? M - first : MR;
        gemv_hq44_multi_kernel<WPR, RPB, MR><<<blocks, WPR * RPB * 32, 0, stream>>>(
            in + size_t(first) * K, weights, out + size_t(first) * N, rows, K, N);
    }
}

} } } // helios::kernels::hqs_v4
