// Fused causal prefill attention (FlashAttention-2 style).
//
// The GEMM prefill writes every score block to memory and reads it back for
// the softmax and for P V; with long contexts that traffic dominates. Here
// scores and probabilities never leave the SM (mma.sync m16n8k16, FP16 in,
// FP32 accumulate, online softmax).
//
// head_dim 128 lives in attention_prefill_flash_hd128.cu.
//
// head_dim 256 / 512 (Gemma): 16 rows x 512 dims of FP32 do not fit one warp,
// so a CTA of eight warps splits head_dim. Rows go in groups of 16; each warp
// of a group keeps its slice of Q in registers, computes the partial scores
// of that slice over the whole key tile, and the group sums them through
// shared memory in the same order everywhere, so every warp holds the same S.
// The softmax then runs redundantly per warp and P feeds P V from registers,
// each warp accumulating its slice of O. Rows pack the query heads that share
// a KV head, so one K/V tile serves all of them. Keys are walked by absolute
// position (slot = pos % cache_slots), which covers sliding windows, wrapped
// rings and the image block of the 12B.
#include "flash_prefill_common.cuh"
#include "kernels.hpp"
#include "kv8.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace helios {
namespace kernels {

namespace {

// ---- head_dim 256 / 512 ----------------------------------------------------

constexpr int FW_WARPS = 8;
constexpr int FW_THREADS = FW_WARPS * 32;

// Q/K/V rows are head_dim halves; chunk c of row r lives at c ^ (r % 8) so
// the eight rows of an ldmatrix hit eight different banks.
template <int HD>
__device__ __forceinline__ int fw_swz(int row, int chunk) { return row * HD + ((chunk ^ (row & 7)) << 3); }

template <int HD, int BM, int BN>
struct FwShape {
    static constexpr int RG = BM / 16;         // row groups of 16
    static constexpr int WPR = FW_WARPS / RG;  // warps per row group
    static constexpr int ON = HD / WPR;        // head_dim slice per warp (S and O)
    static constexpr int CH = HD / 8;
    static constexpr int NT = BN / 8;          // key n-tiles
    static constexpr int KS = ON / 16;         // k-steps of the warp's slice
    static constexpr size_t SMEM = 2 * size_t(BN) * HD * 2 + size_t(RG) * WPR * NT * 32 * 16;
    static_assert(BM % 16 == 0 && FW_WARPS % RG == 0 && BN % 16 == 0, "tiles");
    static_assert(BM <= 2 * BN, "Q is staged in the K and V buffers");
    static_assert(KS % 2 == 0 && ON % 16 == 0 && CH >= 8, "head_dim slice in steps of 32");
};

// A K or V tile on its way to shared memory: `begin` starts the reads, `finish` leaves the rows in `dst` (a barrier
// must follow). Keys t0 .. t0 + BN - 1, zeros past `hi`; `first` is the head's first value within a cache row.
template <int HD, int BN>
struct FwTileFp16 {
    using Cache = half;
    static constexpr size_t STAGE = 0;
    __device__ __forceinline__ void begin(half* dst, const half* src, int t0, int hi, int slots, int row_values, int first) {
        constexpr int CH = HD / 8;
        for (int i = threadIdx.x; i < BN * CH; i += FW_THREADS) {
            const int r = i / CH, c = i % CH, p = t0 + r;
            const bool ok = p <= hi;
            const int slot = ok ? p % slots : 0;
            cp_async16(dst + fw_swz<HD>(r, c), src + size_t(slot) * row_values + first + c * 8, ok);
        }
        cp_async_commit();
    }
    // `later`: another tile was started after this one and may still be on its way.
    __device__ __forceinline__ void finish(half*, const half*, bool later) {
        if (later) cp_async_wait<1>(); else cp_async_wait<0>();
    }
};

// 8-bit cache (kv8.cuh): the blocks are copied as they are to `stage` and become FP16 in `dst` once they land. K is
// staged in its own buffer, free by then, at the price of a barrier; V has a separate one, because registers are
// short when it lands (holding the codes in them spilled: 0.56x).
template <int HD, int BN>
struct FwTileKv8 {
    using Cache = uint8_t;
    static constexpr int BLOCKS = BN * HD / kv8::BLOCK, PIECES = kv8::BYTES / 16;
    static constexpr size_t STAGE = size_t(BLOCKS) * kv8::BYTES;
    __device__ __forceinline__ void begin(half* stage, const uint8_t* src, int t0, int hi, int slots, int row_values, int first) {
        for (int i = threadIdx.x; i < BLOCKS * PIECES; i += FW_THREADS) {
            const int b = i / PIECES, p = t0 + b / (HD / kv8::BLOCK);
            const bool ok = p <= hi;
            const size_t at = size_t(ok ? p % slots : 0) * kv8::row_bytes(row_values) +
                              (first / kv8::BLOCK + b % (HD / kv8::BLOCK)) * kv8::BYTES + i % PIECES * 16;
            cp_async16(stage + i * 8, reinterpret_cast<const half*>(src + at), ok);
        }
        cp_async_commit();
    }
    __device__ __forceinline__ void finish(half* dst, const half* stage, bool later) {
        if (later) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncthreads();
        constexpr int CH = HD / 16, N = BN * CH / FW_THREADS;   // chunks of 16 codes
        const uint8_t* in = reinterpret_cast<const uint8_t*>(stage);
        uint4 code[N];
        half step[N];
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            const int e = (threadIdx.x + n * FW_THREADS) * 16;
            code[n] = *reinterpret_cast<const uint4*>(in + kv8::code_at(e));
            step[n] = kv8::load_step(in, e);
            if (dst != stage) expand(dst, n, code[n], step[n]);
        }
        if (dst != stage) return;
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < N; ++n) expand(dst, n, code[n], step[n]);
    }
    __device__ __forceinline__ void expand(half* dst, int n, uint4 code, half step) {
        const int i = threadIdx.x + n * FW_THREADS, r = i / (HD / 16), c = i % (HD / 16) * 2;
        const half2 s = __halves2half2(step, step);
        const uint2 a = kv8::codes_to_half(code.x, s), b = kv8::codes_to_half(code.y, s);
        const uint2 d = kv8::codes_to_half(code.z, s), e = kv8::codes_to_half(code.w, s);
        *reinterpret_cast<uint4*>(dst + fw_swz<HD>(r, c)) = make_uint4(a.x, a.y, b.x, b.y);
        *reinterpret_cast<uint4*>(dst + fw_swz<HD>(r, c + 1)) = make_uint4(d.x, d.y, e.x, e.y);
    }
};

template <int HD, int BM, int BN, int MINB, class Tile>
__global__ __launch_bounds__(FW_THREADS, MINB) void attention_prefill_flash_wide_kernel(
    const half* __restrict__ Q, const typename Tile::Cache* __restrict__ K, const typename Tile::Cache* __restrict__ V,
    half* __restrict__ output, int seq_new, int past_len, int num_heads, int num_kv_heads,
    float scale_log2, int window, int cache_slots, int bidir_begin, int bidir_end) {
    using Sh = FwShape<HD, BM, BN>;
    constexpr int NT = Sh::NT, KS = Sh::KS, ON = Sh::ON, WPR = Sh::WPR, CH = Sh::CH;
    extern __shared__ __align__(16) unsigned char fw_smem[];
    half* sK = reinterpret_cast<half*>(fw_smem);
    half* sV = sK + BN * HD;
    float4* sS = reinterpret_cast<float4*>(sV + BN * HD);  // [row group][warp][n-tile][lane]
    half* v_stage = Tile::STAGE ? reinterpret_cast<half*>(fw_smem + Sh::SMEM) : sV;

    const int tile = gridDim.x - 1 - blockIdx.x;
    const int g = blockIdx.y;
    const int group = num_heads / num_kv_heads;
    const int row0 = tile * BM;
    const int total_rows = seq_new * group;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = warp / WPR, wn = warp % WPR;
    const size_t q_ld = size_t(num_heads) * HD;
    const int kv_values = num_kv_heads * HD;
    const int kv_end = past_len + seq_new;

    const int q_first = past_len + row0 / group;
    const int q_last = past_len + min(total_rows - 1, row0 + BM - 1) / group;
    const bool has_block = bidir_end > bidir_begin;
    int lo = max(0, kv_end - cache_slots);
    if (window > 0) lo = max(lo, q_first - window + 1);
    int hi = q_last;
    if (has_block && q_last >= bidir_begin && q_first < bidir_end) hi = max(hi, bidir_end - 1);
    hi = min(hi, kv_end - 1);

    for (int i = threadIdx.x; i < BM * CH; i += FW_THREADS) {
        const int r = i / CH, c = i % CH, gr = row0 + r;
        const bool ok = gr < total_rows;
        const int qi = ok ? gr / group : 0, h = g * group + (ok ? gr % group : 0);
        cp_async16(sK + fw_swz<HD>(r, c), Q + size_t(qi) * q_ld + size_t(h) * HD + c * 8, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    uint32_t qf[KS][4];
    #pragma unroll
    for (int ks = 0; ks < KS; ++ks)
        ldmatrix_x4(qf[ks], sK + fw_swz<HD>(wr * 16 + (lane % 16), (wn * ON) / 8 + 2 * ks + lane / 16));
    __syncthreads();

    Tile tk, tv;
    tk.begin(sK, K, lo, hi, cache_slots, kv_values, g * HD);

    int qpos[2];
    bool row_ok[2], in_block[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int gr = row0 + wr * 16 + lane / 4 + 8 * r;
        row_ok[r] = gr < total_rows;
        qpos[r] = past_len + gr / group;
        in_block[r] = has_block && qpos[r] >= bidir_begin && qpos[r] < bidir_end;
    }
    auto visible = [&](int p, int r) {
        const bool seen = p <= qpos[r] || (in_block[r] && p >= bidir_begin && p < bidir_end);
        return row_ok[r] && p <= hi && seen && (window <= 0 || p > qpos[r] - window);
    };

    float o[ON / 8][4];
    #pragma unroll
    for (int n = 0; n < ON / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY}, l_row[2] = {0.0f, 0.0f};
    float4* mine = sS + (warp * NT) * 32 + lane;
    const float4* group_s = sS + (wr * WPR * NT) * 32 + lane;

    for (int t0 = lo; t0 <= hi; t0 += BN) {
        tk.finish(sK, sK, false);
        __syncthreads();  // K(t0) landed; V and the partial scores of the last tile are free
        tv.begin(v_stage, V, t0, hi, cache_slots, kv_values, g * HD);

        float sa[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) sa[n][0] = sa[n][1] = sa[n][2] = sa[n][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < KS / 2; ++kk) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                ldmatrix_x4(b, sK + fw_swz<HD>(n * 8 + (lane % 8), (wn * ON) / 8 + 4 * kk + lane / 8));
                mma16816(sa[n], qf[2 * kk], b[0], b[1]);
                mma16816(sa[n], qf[2 * kk + 1], b[2], b[3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) mine[n * 32] = make_float4(sa[n][0], sa[n][1], sa[n][2], sa[n][3]);
        __syncthreads();  // partial scores visible, K buffer free
        const bool more = t0 + BN <= hi;
        if (more) tk.begin(sK, K, t0 + BN, hi, cache_slots, kv_values, g * HD);

        float s[NT][4];
        float tmax[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            float4 v = group_s[n * 32];
            #pragma unroll
            for (int w = 1; w < WPR; ++w) {
                const float4 u = group_s[(w * NT + n) * 32];
                v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
            }
            const float vv[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = t0 + n * 8 + (lane % 4) * 2 + (e & 1);
                s[n][e] = visible(key, e >> 1) ? vv[e] * scale_log2 : -INFINITY;
                tmax[e >> 1] = fmaxf(tmax[e >> 1], s[n][e]);
            }
        }
        float alpha[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffff, tmax[r], 1));
            tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffff, tmax[r], 2));
            const float m_new = fmaxf(m_row[r], tmax[r]);
            alpha[r] = m_new == -INFINITY ? 1.0f : exp2f(m_row[r] - m_new);
            m_row[r] = m_new;
            l_row[r] *= alpha[r];
        }
        #pragma unroll
        for (int n = 0; n < ON / 8; ++n) {
            o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
            o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e >> 1;
                const float p = m_row[r] == -INFINITY ? 0.0f : exp2f(s[n][e] - m_row[r]);
                s[n][e] = p;
                l_row[r] += p;
            }
        }
        tv.finish(sV, v_stage, more);
        __syncthreads();  // V(t0) landed

        // O += P V: P from the S accumulators (C layout == A layout pairwise).
        #pragma unroll
        for (int ks = 0; ks < BN / 16; ++ks) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * ks][0], s[2 * ks][1]);
            a[1] = pack_half2(s[2 * ks][2], s[2 * ks][3]);
            a[2] = pack_half2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            a[3] = pack_half2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
            #pragma unroll
            for (int n = 0; n < ON / 8; n += 2) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, sV + fw_swz<HD>(ks * 16 + (lane % 8) + ((lane / 8) % 2) * 8,
                                                     (wn * ON + n * 8) / 8 + lane / 16));
                mma16816(o[n], a, b[0], b[1]);
                mma16816(o[n + 1], a, b[2], b[3]);
            }
        }
    }
    cp_async_wait<0>();

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        l_row[r] += __shfl_xor_sync(0xffffffff, l_row[r], 1);
        l_row[r] += __shfl_xor_sync(0xffffffff, l_row[r], 2);
        if (!row_ok[r]) continue;
        const float inv = l_row[r] > 0.0f ? 1.0f / l_row[r] : 0.0f;
        const int gr = row0 + wr * 16 + lane / 4 + 8 * r;
        const int h = g * group + gr % group;
        half* out = output + (size_t(gr / group) * num_heads + h) * HD + wn * ON + (lane % 4) * 2;
        #pragma unroll
        for (int n = 0; n < ON / 8; ++n)
            *reinterpret_cast<half2*>(out + n * 8) = __floats2half2_rn(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
    }
}

template <int HD, int BM, int BN, int MINB, class Tile = FwTileFp16<HD, BN>>
bool launch_flash_wide(const half* q, const typename Tile::Cache* k_cache, const typename Tile::Cache* v_cache, half* output,
                         int seq_new, int past_len, int num_heads, int num_kv_heads, float scale,
                         int window_size, int cache_slots, int bidir_begin, int bidir_end,
                         cudaStream_t stream) {
    using Sh = FwShape<HD, BM, BN>;
    const auto kernel = attention_prefill_flash_wide_kernel<HD, BM, BN, MINB, Tile>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sh::SMEM + Tile::STAGE)) !=
        cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const int rows = seq_new * (num_heads / num_kv_heads);
    const dim3 grid((rows + BM - 1) / BM, num_kv_heads);
    kernel<<<grid, FW_THREADS, Sh::SMEM + Tile::STAGE, stream>>>(
        q, k_cache, v_cache, output, seq_new, past_len, num_heads, num_kv_heads,
        scale * 1.4426950408889634f, window_size, cache_slots, bidir_begin, bidir_end);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool launch_attention_prefill_flash_fp16(
    const half* q, const half* k_cache, const half* v_cache, half* output,
    int seq_new, int past_len, int num_heads, int num_kv_heads, int head_dim,
    int max_seq_len, float scale, int window_size, cudaStream_t stream, int cache_slots,
    int bidir_begin, int bidir_end) {
    if (cache_slots <= 0) cache_slots = max_seq_len;
    if (seq_new <= 0 || num_kv_heads <= 0 || num_heads % num_kv_heads != 0) return false;
    const bool has_block = bidir_end > bidir_begin;
    // A block that starts at or before the chunk and ends with it: every query sees every key.
    if (head_dim == 128) {
        const bool full = has_block && bidir_begin <= past_len && bidir_end == past_len + seq_new && window_size <= 0 &&
                          past_len + seq_new <= cache_slots;
        return (full || !has_block) && launch_flash_hd128_fp16(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
                                                              num_kv_heads, scale, window_size, cache_slots, full, stream);
    }
    if (!device_has_m16n8k16()) return false;
    // The block may only reach keys already written by this chunk.
    if (has_block && (bidir_begin < past_len || bidir_end > past_len + seq_new)) return false;
    // Two CTAs per SM (128 registers, ~40 KB of shared memory each) hide one
    // another's loads and barriers. With many keys the 512-wide layers still
    // lose to the cuBLAS GEMMs (0.8x at 16k), so they only take the short ones.
    if (head_dim == 256)
        return launch_flash_wide<256, 64, 32, 2>(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
                                                 num_kv_heads, scale, window_size, cache_slots, bidir_begin,
                                                 bidir_end, stream);
    if (head_dim == 512)
        return std::min(past_len + seq_new, cache_slots) <= 2048 &&
               launch_flash_wide<512, 32, 16, 2>(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
                                                 num_kv_heads, scale, window_size, cache_slots, bidir_begin,
                                                 bidir_end, stream);
    return false;
}

bool launch_attention_prefill_flash_kv8(
    const half* q, const uint8_t* k_cache, const uint8_t* v_cache, half* output, int seq_new, int past_len, int num_heads,
    int num_kv_heads, int head_dim, float scale, int window_size, cudaStream_t stream, int cache_slots, int bidir_begin,
    int bidir_end) {
    if (seq_new <= 0) return false;
    if (head_dim == 128)
        return bidir_end <= bidir_begin && launch_flash_hd128_kv8(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
                                                                  num_kv_heads, scale, window_size, cache_slots, stream);
    if (!device_has_m16n8k16()) return false;
    if (bidir_end > bidir_begin && (bidir_begin < past_len || bidir_end > past_len + seq_new)) return false;
    if (head_dim == 256)
        return launch_flash_wide<256, 64, 32, 2, FwTileKv8<256, 32>>(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
            num_kv_heads, scale, window_size, cache_slots, bidir_begin, bidir_end, stream);
    // The same limit as the FP16 cache: with more keys the GEMMs win.
    if (head_dim == 512 && std::min(past_len + seq_new, cache_slots) <= 2048)
        return launch_flash_wide<512, 32, 16, 2, FwTileKv8<512, 16>>(q, k_cache, v_cache, output, seq_new, past_len, num_heads,
            num_kv_heads, scale, window_size, cache_slots, bidir_begin, bidir_end, stream);
    return false;
}

}  // namespace kernels
}  // namespace helios
