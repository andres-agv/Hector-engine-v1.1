// Fused causal prefill attention, head_dim 128 (see attention_prefill_flash.cu): a CTA of four warps owns 64 queries of
// one head and keeps the output accumulator in registers. FP16 or 8-bit cache, whole or behind a sliding window.
#include "flash_prefill_common.cuh"
#include "kernels.hpp"
#include "kv8.cuh"

#include <climits>

namespace helios {
namespace kernels {

namespace {

constexpr int FA_HD = 128;
constexpr int FA_BR = 64;            // queries per CTA (16 per warp)
constexpr int FA_BC = 64;            // keys per tile
constexpr int FA_WARPS = 4;
constexpr int FA_THREADS = FA_WARPS * 32;
constexpr int FA_STRIDE = FA_HD + 8; // halves per smem row: +16 B avoids ldmatrix bank conflicts
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
constexpr bool FA_ASYNC = true;      // cp.async
#else
constexpr bool FA_ASYNC = false;
#endif

// The queries of the CTA, zeros past `valid`. The copy is asynchronous where the GPU can (Ampere on): commit, wait and a
// barrier before reading. Turing copies here and now.
__device__ __forceinline__ void load16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    cp_async16(static_cast<half*>(dst), static_cast<const half*>(src), valid);
#else
    *static_cast<uint4*>(dst) = valid ? *static_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void load_queries(half* dst, const half* src, size_t ld, int valid) {
    constexpr int CHUNKS = FA_HD / 8;  // 16-byte chunks per row
    for (int i = threadIdx.x; i < FA_BR * CHUNKS; i += FA_THREADS) {
        const int r = i / CHUNKS, c = i % CHUNKS;
        load16(dst + r * FA_STRIDE + c * 8, src + (r < valid ? size_t(r) * ld + c * 8 : 0), r < valid);
    }
    cp_async_commit();
}

// A tile of FA_BC keys of KV head `head`, from cache row `row` on and wrapping at `slots`; zeros past `valid`. `begin`
// starts it and `finish` leaves it ready in `dst`, both landed and behind a barrier.
struct FaTileFp16 {
    using Cache = half;
    static constexpr bool STAGED = false;
    static constexpr int STAGE = 16;   // unused
    static __device__ __forceinline__ void begin(void* dst, const half* src, int row, int slots, int valid, int values, int head) {
        constexpr int CHUNKS = FA_HD / 8;
        for (int i = threadIdx.x; i < FA_BC * CHUNKS; i += FA_THREADS) {
            const int r = i / CHUNKS, c = i % CHUNKS;
            const bool ok = r < valid;
            const int at = row + r < slots ? row + r : row + r - slots;
            load16(static_cast<half*>(dst) + r * FA_STRIDE + c * 8, src + (ok ? size_t(at) * values + head * FA_HD + c * 8 : 0), ok);
        }
        cp_async_commit();
    }
    static __device__ __forceinline__ void finish(half*, const void*, int) {}
};

// 8-bit cache (kv8.cuh), two heads per block: a staged row is the header of the block and the 128 codes of the head.
struct FaTileKv8 {
    using Cache = uint8_t;
    static constexpr bool STAGED = true;
    static constexpr int ROW = kv8::HEADER + FA_HD, STAGE = FA_BC * ROW, CHUNKS = FA_HD / 16, N = FA_BC * CHUNKS / FA_THREADS;
    static __device__ __forceinline__ void begin(void* dst, const uint8_t* src, int row, int slots, int valid, int values, int head) {
        const uint8_t* block = src + size_t(head / 2) * kv8::BYTES;
        const size_t ld = kv8::row_bytes(values);
        const int half_at = kv8::HEADER + head % 2 * FA_HD;
        const auto place = [&](int r) { return size_t(row + r < slots ? row + r : row + r - slots) * ld; };
        if (FA_ASYNC) {
            for (int i = threadIdx.x; i < FA_BC * (CHUNKS + 1); i += FA_THREADS) {
                const int r = i / (CHUNKS + 1), c = i % (CHUNKS + 1);
                const bool ok = r < valid;
                load16(static_cast<uint8_t*>(dst) + r * ROW + c * 16,
                       block + (ok ? place(r) + (c ? half_at + (c - 1) * 16 : 0) : 0), ok);
            }
            cp_async_commit();
            return;
        }
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            const int i = threadIdx.x + n * FA_THREADS, r = i / CHUNKS, c = i % CHUNKS;
            const bool ok = r < valid;
            const uint8_t* from = block + (ok ? place(r) : 0);
            const half step = ok ? *reinterpret_cast<const half*>(from + (head % 2 * 4 + c / 2) * 2) : __ushort_as_half(0);
            expand(static_cast<half*>(dst), r, c, *reinterpret_cast<const uint4*>(from + half_at + c * 16), step);
        }
    }
    static __device__ __forceinline__ void finish(half* dst, const void* stage, int head) {
        const uint8_t* in = static_cast<const uint8_t*>(stage);
        const bool in_place = static_cast<const void*>(dst) == stage;
        uint4 code[N];
        half step[N];
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            const int i = threadIdx.x + n * FA_THREADS, r = i / CHUNKS, c = i % CHUNKS;
            code[n] = *reinterpret_cast<const uint4*>(in + r * ROW + kv8::HEADER + c * 16);
            step[n] = *reinterpret_cast<const half*>(in + r * ROW + (head % 2 * 4 + c / 2) * 2);
            if (!in_place) expand(dst, r, c, code[n], step[n]);
        }
        if (in_place) {
            __syncthreads();
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                const int i = threadIdx.x + n * FA_THREADS;
                expand(dst, i / CHUNKS, i % CHUNKS, code[n], step[n]);
            }
        }
        __syncthreads();
    }
    static __device__ __forceinline__ void expand(half* dst, int r, int c, uint4 code, half step) {
        const half2 s = __halves2half2(step, step);
        const uint2 a = kv8::codes_to_half(code.x, s), b = kv8::codes_to_half(code.y, s);
        const uint2 d = kv8::codes_to_half(code.z, s), e = kv8::codes_to_half(code.w, s);
        uint4* out = reinterpret_cast<uint4*>(dst + r * FA_STRIDE + c * 16);
        out[0] = make_uint4(a.x, a.y, b.x, b.y);
        out[1] = make_uint4(d.x, d.y, e.x, e.y);
    }
};

// What a query sees. Full: every key up to past_len + seq_new (a bidirectional block that covers the whole chunk, as in
// the FLUX.2 DiT). Causal: up to its own. Ring: up to its own, within a window or in a cache that has wrapped.
enum class Sight { Full, Causal, Ring };

// FP16_SUMS: the tensor cores accumulate in FP16, twice as fast on Ampere and later: the scores, and
// P V within a key tile (across tiles, in FP32: the running sum may reach one V per key).
template <Sight SIGHT, bool FP16_SUMS = false, class Tile = FaTileFp16>
__global__ __launch_bounds__(FA_THREADS) void attention_prefill_flash_hd128_kernel(
    const half* __restrict__ Q, const typename Tile::Cache* __restrict__ K, const typename Tile::Cache* __restrict__ V,
    half* __restrict__ output, int seq_new, int past_len, int num_heads, int num_kv_heads,
    float scale_log2, int window, int cache_slots) {
    constexpr bool FULL = SIGHT == Sight::Full, RING = SIGHT == Sight::Ring;
    // Q is staged in the K buffer: once in registers it is not read again.
    static_assert(FA_BR == FA_BC, "Q staging reuses the K tile buffer");
    __shared__ __align__(16) half sK[FA_BC * FA_STRIDE];
    __shared__ __align__(16) half sV[FA_BC * FA_STRIDE];
    // An 8-bit K tile lands in its own buffer, free by then; V needs one apart, because registers are short when it lands.
    __shared__ __align__(16) uint8_t v_stage[Tile::STAGE];

    const int q0 = blockIdx.x * FA_BR;
    const int h = blockIdx.y;
    const int kvh = h / (num_heads / num_kv_heads);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t q_ld = size_t(num_heads) * FA_HD;
    const int kv_values = num_kv_heads * FA_HD;

    load_queries(sK, Q + size_t(q0) * q_ld + size_t(h) * FA_HD, q_ld, seq_new - q0);
    cp_async_wait<0>();
    __syncthreads();

    // Q fragments for this warp's 16 rows, all 8 k-steps of head_dim.
    uint32_t qf[FA_HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < FA_HD / 16; ++ks)
        ldmatrix_x4(qf[ks], sK + (warp * 16 + (lane % 16)) * FA_STRIDE + ks * 16 + (lane / 16) * 8);

    float o[FA_HD / 8][4];
    #pragma unroll
    for (int n = 0; n < FA_HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY}, l_row[2] = {0.0f, 0.0f};

    // Absolute positions of the two rows this thread accumulates.
    const int row_a = q0 + warp * 16 + lane / 4;
    const int pos_row[2] = {past_len + row_a, past_len + row_a + 8};
    const int q_last = min(q0 + FA_BR, seq_new) - 1;
    const int kv_end = FULL ? past_len + seq_new : past_len + q_last + 1;
    const int block_first_pos = past_len + q0;

    // Loads hide behind the maths: V(k0) lands during S, the next K during the softmax and P V.
    // Turing has no asynchronous copies: both tiles come first, with fewer barriers.
    int lo = 0;
    if (RING) {
        lo = max(0, past_len + seq_new - cache_slots);
        if (window > 0) lo = max(lo, block_first_pos - window + 1);
    }
    const auto load = [&](void* dst, const typename Tile::Cache* src, int at) {
        Tile::begin(dst, src, RING ? at % cache_slots : at, RING ? cache_slots : INT_MAX, kv_end - at, kv_values, kvh);
    };
    __syncthreads();
    if (FA_ASYNC) load(sK, K, lo);
    for (int k0 = lo; k0 < kv_end; k0 += FA_BC) {
        cp_async_wait<0>();
        __syncthreads();  // K(k0) landed; V(k0 - 64) is free
        if (FA_ASYNC) Tile::finish(sK, sK, kvh);
        else load(sK, K, k0);
        load(FA_ASYNC && Tile::STAGED ? static_cast<void*>(v_stage) : sV, V, k0);
        if (!FA_ASYNC) __syncthreads();

        // S = Q K^T for 16 rows x 64 keys: 8 n-tiles of 8 keys.
        float s[FA_BC / 8][4];
        const auto scores = [&](auto& acc) {
            #pragma unroll
            for (int ks = 0; ks < FA_HD / 16; ++ks) {
                #pragma unroll
                for (int n = 0; n < FA_BC / 8; n += 2) {
                    uint32_t b[4];
                    ldmatrix_x4(b, sK + (n * 8 + (lane % 8) + (lane / 16) * 8) * FA_STRIDE + ks * 16 + ((lane / 8) % 2) * 8);
                    mma16816(acc[n], qf[ks], b[0], b[1]);
                    mma16816(acc[n + 1], qf[ks], b[2], b[3]);
                }
            }
        };
        if constexpr (!FP16_SUMS) {
            #pragma unroll
            for (int n = 0; n < FA_BC / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            scores(s);
        } else {
            uint32_t s16[FA_BC / 8][2];
            #pragma unroll
            for (int n = 0; n < FA_BC / 8; ++n) s16[n][0] = s16[n][1] = 0;
            scores(s16);
            #pragma unroll
            for (int n = 0; n < FA_BC / 8; ++n) unpack(s[n], s16[n]);
        }

        const bool more = FA_ASYNC && k0 + FA_BC < kv_end;
        if (FA_ASYNC) __syncthreads();  // K(k0) is free
        if (more) load(sK, K, k0 + FA_BC);

        // Causal mask only on tiles that reach past the first query of the CTA.
        const bool needs_mask = k0 + FA_BC > kv_end || (!FULL && k0 + FA_BC - 1 > block_first_pos) ||
                                (RING && window > 0 && k0 <= past_len + q_last - window);
        float tile_max[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int n = 0; n < FA_BC / 8; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + n * 8 + (lane % 4) * 2 + (e % 2);
                const int r = e / 2;
                float v = __fmul_rn(s[n][e], scale_log2);  // never fused with the subtraction below: same bits masked or not
                if (needs_mask && (key >= kv_end || (!FULL && key > pos_row[r]) ||
                                   (RING && window > 0 && key <= pos_row[r] - window))) v = -INFINITY;
                s[n][e] = v;
                tile_max[r] = fmaxf(tile_max[r], v);
            }
        }
        float alpha[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffff, tile_max[r], 1));
            tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffff, tile_max[r], 2));
            const float m_new = fmaxf(m_row[r], tile_max[r]);
            alpha[r] = m_new == -INFINITY ? 1.0f : exp2f(m_row[r] - m_new);
            m_row[r] = m_new;
            l_row[r] *= alpha[r];
        }
        #pragma unroll
        for (int n = 0; n < FA_BC / 8; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = e / 2;
                const float p = m_row[r] == -INFINITY ? 0.0f : exp2f(s[n][e] - m_row[r]);
                s[n][e] = p;
                l_row[r] += p;
            }
        }

        if (more) cp_async_wait<1>(); else cp_async_wait<0>();
        if (FA_ASYNC) {
            __syncthreads();  // V(k0) landed
            Tile::finish(sV, v_stage, kvh);
        }

        // O += P V: P from the S accumulators (C layout == A layout pairwise).
        const auto values = [&](auto& acc) {
            #pragma unroll
            for (int ks = 0; ks < FA_BC / 16; ++ks) {
                uint32_t a[4];
                a[0] = pack_half2(s[2 * ks][0], s[2 * ks][1]);
                a[1] = pack_half2(s[2 * ks][2], s[2 * ks][3]);
                a[2] = pack_half2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
                a[3] = pack_half2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
                #pragma unroll
                for (int n = 0; n < FA_HD / 8; n += 2) {
                    uint32_t b[4];
                    ldmatrix_x4_trans(b, sV + (ks * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * FA_STRIDE + n * 8 + (lane / 16) * 8);
                    mma16816(acc[n], a, b[0], b[1]);
                    mma16816(acc[n + 1], a, b[2], b[3]);
                }
            }
        };
        if constexpr (!FP16_SUMS) {
            #pragma unroll
            for (int n = 0; n < FA_HD / 8; ++n) {
                o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
                o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
            }
            values(o);
        } else {
            uint32_t o16[FA_HD / 8][2];
            #pragma unroll
            for (int n = 0; n < FA_HD / 8; ++n) o16[n][0] = o16[n][1] = 0;
            values(o16);
            #pragma unroll
            for (int n = 0; n < FA_HD / 8; ++n) {
                float d[4];
                unpack(d, o16[n]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) o[n][e] = fmaf(o[n][e], alpha[e / 2], d[e]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        l_row[r] += __shfl_xor_sync(0xffffffff, l_row[r], 1);
        l_row[r] += __shfl_xor_sync(0xffffffff, l_row[r], 2);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = row_a + r * 8;
        if (row >= seq_new) continue;
        const float inv = l_row[r] > 0.0f ? 1.0f / l_row[r] : 0.0f;
        half* out = output + (size_t(row) * num_heads + h) * FA_HD + (lane % 4) * 2;
        #pragma unroll
        for (int n = 0; n < FA_HD / 8; ++n)
            *reinterpret_cast<half2*>(out + n * 8) = __floats2half2_rn(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
    }
}

template <Sight SIGHT, bool FP16_SUMS = false, class Tile = FaTileFp16>
bool launch(const half* q, const typename Tile::Cache* k, const typename Tile::Cache* v, half* out, int seq_new, int past_len,
            int heads, int kv_heads, float scale, int window, int cache_slots, cudaStream_t stream) {
    const dim3 grid((seq_new + FA_BR - 1) / FA_BR, heads);
    attention_prefill_flash_hd128_kernel<SIGHT, FP16_SUMS, Tile><<<grid, FA_THREADS, 0, stream>>>(
        q, k, v, out, seq_new, past_len, heads, kv_heads, scale * 1.4426950408889634f, window, cache_slots);
    return cudaGetLastError() == cudaSuccess;
}

// Causal or, if the keys are not all at their own positions, by the ring.
template <class Tile>
bool launch_past(const half* q, const typename Tile::Cache* k, const typename Tile::Cache* v, half* out, int seq_new,
                 int past_len, int heads, int kv_heads, float scale, int window, int cache_slots, cudaStream_t stream) {
    if (window <= 0 && past_len + seq_new <= cache_slots)
        return launch<Sight::Causal, false, Tile>(q, k, v, out, seq_new, past_len, heads, kv_heads, scale, 0, cache_slots, stream);
    if (cache_slots < FA_BC) return false;   // a tile would wrap more than once
    return launch<Sight::Ring, false, Tile>(q, k, v, out, seq_new, past_len, heads, kv_heads, scale, window, cache_slots, stream);
}

}  // namespace

bool launch_flash_hd128_fp16(const half* q, const half* k, const half* v, half* out, int seq_new, int past_len, int heads,
                             int kv_heads, float scale, int window, int cache_slots, bool full, cudaStream_t stream) {
    if (!device_has_mma_turing()) return false;
    if (full)
        return launch<Sight::Full>(q, k, v, out, seq_new, past_len, heads, kv_heads, scale, 0, cache_slots, stream);
    return launch_past<FaTileFp16>(q, k, v, out, seq_new, past_len, heads, kv_heads, scale, window, cache_slots, stream);
}

bool launch_flash_hd128_kv8(const half* q, const uint8_t* k, const uint8_t* v, half* out, int seq_new, int past_len, int heads,
                            int kv_heads, float scale, int window, int cache_slots, cudaStream_t stream) {
    if (!device_has_mma_turing() || kv_heads % 2) return false;
    return launch_past<FaTileKv8>(q, k, v, out, seq_new, past_len, heads, kv_heads, scale, window, cache_slots, stream);
}

// Atención cruzada sin máscara: el kernel Full recorre las claves hasta past_len + seq_new y no usa
// las posiciones para nada más, así que past_len = keys − queries (puede ser negativo) deja `keys`.
bool launch_attention_cross_flash_fp16(const half* q, const half* k, const half* v, half* out, int queries, int keys, int heads,
                                       int head_dim, float scale, cudaStream_t stream, bool fp16_sums) {
    if (queries <= 0 || keys <= 0 || head_dim != FA_HD || !device_has_mma_turing()) return false;
    return fp16_sums ? launch<Sight::Full, true>(q, k, v, out, queries, keys - queries, heads, heads, scale, 0, keys, stream)
                     : launch<Sight::Full>(q, k, v, out, queries, keys - queries, heads, heads, scale, 0, keys, stream);
}

}  // namespace kernels
}  // namespace helios
