// Atención con caché de unas pocas filas (el paso de 16 del borrador) y cabezas de 128, partida también en las claves.
//
// El kernel de prefill (attention_prefill_flash_hd128.cu) da a cada CTA 64 filas de una cabeza y recorre con él todas las
// claves: con 16 filas trabaja un warp de cuatro y hay un CTA por cabeza, así que el paso se encarece con el contexto. Aquí
// cada warp lleva las 16 filas de una cabeza, los cuatro del CTA comparten las claves de su cabeza de K/V y las claves
// se reparten en trozos, cada uno con su máximo, su suma y su salida; otro kernel los une.
#include "../attention/flash_prefill_common.cuh"
#include "../attention/kv8.cuh"
#include "kernels_attention.hpp"
#include "kernels_glimmer.hpp"

#include <algorithm>

namespace helios {
namespace kernels {

namespace {

constexpr int HD = 128;
constexpr int ROWS = GLIMMER_FEW_ROWS;   // 16: las filas de un warp
constexpr int TILE = 64;                 // claves por tesela
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;
constexpr int STRIDE = HD + 8;           // +16 B: sin choques de banco en ldmatrix
constexpr int SPLITS = 32;               // trozos como mucho
constexpr int MIN_CHUNK = 4 * TILE;

struct Keys { int begin, end, slots; };   // posiciones absolutas; el puesto es posición % slots

// Una tesela de la cabeza `head` a memoria compartida, en FP16; ceros después de keys.end.
__device__ __forceinline__ void load_tile(half* dst, const half* src, int at, const Keys& keys, int values, int head) {
    constexpr int CHUNKS = HD / 8, N = TILE * CHUNKS / THREADS;
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const int i = threadIdx.x + n * THREADS, r = i / CHUNKS, c = i % CHUNKS;
        const bool ok = at + r < keys.end;
        const half* from = src + (ok ? size_t((at + r) % keys.slots) * values : 0) + head * HD + c * 8;
        const uint4 x = *reinterpret_cast<const uint4*>(from);
        *reinterpret_cast<uint4*>(dst + r * STRIDE + c * 8) = ok ? x : make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void load_tile(half* dst, const uint8_t* src, int at, const Keys& keys, int values, int head) {
    constexpr int CHUNKS = HD / 16, N = TILE * CHUNKS / THREADS;
    const uint8_t* block = src + size_t(head / 2) * kv8::BYTES;
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const int i = threadIdx.x + n * THREADS, r = i / CHUNKS, c = i % CHUNKS;
        const bool ok = at + r < keys.end;
        const uint8_t* from = block + (ok ? size_t((at + r) % keys.slots) * kv8::row_bytes(values) : 0);
        const uint4 code = *reinterpret_cast<const uint4*>(from + kv8::HEADER + head % 2 * HD + c * 16);
        const half step = ok ? reinterpret_cast<const half*>(from)[head % 2 * 4 + c / 2] : __ushort_as_half(0);
        const half2 s = __halves2half2(step, step);
        const uint2 a = kv8::codes_to_half(code.x, s), b = kv8::codes_to_half(code.y, s);
        const uint2 d = kv8::codes_to_half(code.z, s), e = kv8::codes_to_half(code.w, s);
        uint4* out = reinterpret_cast<uint4*>(dst + r * STRIDE + c * 16);
        out[0] = make_uint4(a.x, a.y, b.x, b.y);
        out[1] = make_uint4(d.x, d.y, e.x, e.y);
    }
}

// partials: [cabeza][fila][trozo]{salida 128} y, detrás de todo, [cabeza][fila][trozo]{máximo, suma}.
template <class Cache>
__global__ __launch_bounds__(THREADS) void few_rows_kernel(
    const half* __restrict__ Q, const Cache* __restrict__ K, const Cache* __restrict__ V, float* __restrict__ partials,
    float2* __restrict__ weights, int rows, int past_len, int heads, int kv_heads, float scale_log2, int window, bool full,
    Keys all, int chunk) {
    __shared__ __align__(16) half tile[TILE * STRIDE];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = heads / kv_heads, per_group = (group + WARPS - 1) / WARPS;   // cabezas que comparten K/V y sus CTA
    const int kvh = blockIdx.x / per_group, in_group = blockIdx.x % per_group * WARPS + warp, split = blockIdx.y;
    const int h = kvh * group + in_group;
    if (in_group >= group) rows = 0;   // warp sin cabeza: solo ayuda a traer las claves
    Keys keys = all;
    keys.begin = all.begin + split * chunk;
    keys.end = min(all.end, keys.begin + chunk);

    {   // Las filas del warp a memoria compartida y de ahí a sus registros.
        const int r = lane / 2;
        for (int c = lane % 2; c < HD / 8; c += 2)
            *reinterpret_cast<uint4*>(tile + (warp * ROWS + r) * STRIDE + c * 8) =
                r < rows ? *reinterpret_cast<const uint4*>(Q + (size_t(r) * heads + h) * HD + c * 8) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    uint32_t q[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks)
        ldmatrix_x4(q[ks], tile + (warp * ROWS + lane % 16) * STRIDE + ks * 16 + lane / 16 * 8);

    float o[HD / 8][4];
    #pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float top[2] = {-INFINITY, -INFINITY}, sum[2] = {0.0f, 0.0f};
    const int row[2] = {lane / 4, lane / 4 + 8};   // las dos filas que lleva este hilo

    for (int k0 = keys.begin; k0 < keys.end; k0 += TILE) {
        __syncthreads();
        load_tile(tile, K, k0, keys, kv_heads * HD, kvh);
        __syncthreads();
        float s[TILE / 8][4];
        #pragma unroll
        for (int n = 0; n < TILE / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < HD / 16; ++ks) {
            #pragma unroll
            for (int n = 0; n < TILE / 8; n += 2) {
                uint32_t b[4];
                ldmatrix_x4(b, tile + (n * 8 + lane % 8 + lane / 16 * 8) * STRIDE + ks * 16 + lane / 8 % 2 * 8);
                mma16816(s[n], q[ks], b[0], b[1]);
                mma16816(s[n + 1], q[ks], b[2], b[3]);
            }
        }
        __syncthreads();
        load_tile(tile, V, k0, keys, kv_heads * HD, kvh);

        const bool mask = k0 + TILE > keys.end || (!full && k0 + TILE - 1 > past_len) ||
                          (window > 0 && k0 <= past_len + ROWS - 1 - window);
        float peak[2] = {-INFINITY, -INFINITY}, alpha[2];
        #pragma unroll
        for (int n = 0; n < TILE / 8; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + n * 8 + lane % 4 * 2 + e % 2, pos = past_len + row[e / 2];
                float x = s[n][e] * scale_log2;
                if (mask && (key >= keys.end || (!full && key > pos) || (window > 0 && key <= pos - window))) x = -INFINITY;
                s[n][e] = x;
                peak[e / 2] = fmaxf(peak[e / 2], x);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            peak[r] = fmaxf(peak[r], __shfl_xor_sync(0xffffffff, peak[r], 1));
            peak[r] = fmaxf(peak[r], __shfl_xor_sync(0xffffffff, peak[r], 2));
            const float now = fmaxf(top[r], peak[r]);
            alpha[r] = now == -INFINITY ? 1.0f : exp2f(top[r] - now);
            top[r] = now;
            sum[r] *= alpha[r];
        }
        #pragma unroll
        for (int n = 0; n < TILE / 8; ++n) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[n][e] = top[e / 2] == -INFINITY ? 0.0f : exp2f(s[n][e] - top[e / 2]);
                sum[e / 2] += s[n][e];
            }
        }
        #pragma unroll
        for (int n = 0; n < HD / 8; ++n) {
            o[n][0] *= alpha[0]; o[n][1] *= alpha[0];
            o[n][2] *= alpha[1]; o[n][3] *= alpha[1];
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < TILE / 16; ++ks) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * ks][0], s[2 * ks][1]);
            a[1] = pack_half2(s[2 * ks][2], s[2 * ks][3]);
            a[2] = pack_half2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
            a[3] = pack_half2(s[2 * ks + 1][2], s[2 * ks + 1][3]);
            #pragma unroll
            for (int n = 0; n < HD / 8; n += 2) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, tile + (ks * 16 + lane % 8 + lane / 8 % 2 * 8) * STRIDE + n * 8 + lane / 16 * 8);
                mma16816(o[n], a, b[0], b[1]);
                mma16816(o[n + 1], a, b[2], b[3]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
        if (row[r] >= rows) continue;
        const size_t at = (size_t(h) * ROWS + row[r]) * SPLITS + split;
        if (lane % 4 == 0) weights[at] = make_float2(top[r], sum[r]);
        float* out = partials + at * HD + lane % 4 * 2;
        #pragma unroll
        for (int n = 0; n < HD / 8; ++n)
            *reinterpret_cast<float2*>(out + n * 8) = make_float2(o[n][2 * r], o[n][2 * r + 1]);
    }
}

// Un CTA por cabeza y fila: Σ salida · 2^(máximo − el mayor), entre la suma de los pesos.
__global__ __launch_bounds__(HD) void few_rows_merge_kernel(const float* __restrict__ partials, const float2* __restrict__ weights,
                                                            half* __restrict__ output, int heads, int splits) {
    const int h = blockIdx.x, r = blockIdx.y;
    const size_t at = (size_t(h) * ROWS + r) * SPLITS;
    float2 w[SPLITS];
    float top = -INFINITY, sum = 0.0f, o = 0.0f;
    for (int s = 0; s < splits; ++s) { w[s] = weights[at + s]; top = fmaxf(top, w[s].x); }
    for (int s = 0; s < splits; ++s) {
        const float a = w[s].x == -INFINITY ? 0.0f : exp2f(w[s].x - top);
        sum += a * w[s].y;
        o = fmaf(a, partials[(at + s) * HD + threadIdx.x], o);
    }
    output[(size_t(r) * heads + h) * HD + threadIdx.x] = __float2half_rn(sum > 0.0f ? o / sum : 0.0f);
}

template <class Cache>
bool launch(const half* q, const Cache* k, const Cache* v, half* out, void* workspace, int rows, int past_len, int heads,
            int kv_heads, float scale, int window, int slots, bool full, cudaStream_t stream) {
    if (!glimmer_few_rows_fits(rows, heads, kv_heads, HD) || !device_has_mma_turing()) return false;
    Keys keys{std::max(0, past_len + rows - slots), past_len + rows, slots};
    if (window > 0) keys.begin = std::max(keys.begin, past_len - window + 1);
    const int count = keys.end - keys.begin;
    const int chunk = std::max(MIN_CHUNK, (count + SPLITS * TILE - 1) / (SPLITS * TILE) * TILE), splits = (count + chunk - 1) / chunk;
    float2* weights = static_cast<float2*>(workspace);
    float* partials = reinterpret_cast<float*>(weights + size_t(heads) * ROWS * SPLITS);
    few_rows_kernel<Cache><<<dim3(kv_heads * ((heads / kv_heads + WARPS - 1) / WARPS), splits), THREADS, 0, stream>>>(q, k, v, partials, weights, rows, past_len, heads,
        kv_heads, scale * 1.4426950408889634f, window, full, keys, chunk);
    few_rows_merge_kernel<<<dim3(heads, rows), HD, 0, stream>>>(partials, weights, out, heads, splits);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

size_t glimmer_few_rows_workspace_bytes(int heads) { return size_t(heads) * ROWS * SPLITS * (sizeof(float2) + HD * sizeof(float)); }

bool glimmer_few_rows_fits(int rows, int heads, int kv_heads, int head_dim) {
    return rows > 0 && rows <= ROWS && head_dim == HD && kv_heads > 0 && heads % kv_heads == 0;
}

bool launch_glimmer_few_rows(const half* q, const half* k, const half* v, half* out, void* workspace, int rows, int past_len,
                             int heads, int kv_heads, float scale, int window, int slots, bool full, cudaStream_t stream) {
    return launch(q, k, v, out, workspace, rows, past_len, heads, kv_heads, scale, window, slots, full, stream);
}

bool launch_glimmer_few_rows(const half* q, const uint8_t* k, const uint8_t* v, half* out, void* workspace, int rows, int past_len,
                             int heads, int kv_heads, float scale, int window, int slots, bool full, cudaStream_t stream) {
    return kv_heads % 2 == 0 && launch(q, k, v, out, workspace, rows, past_len, heads, kv_heads, scale, window, slots, full, stream);
}

}  // namespace kernels
}  // namespace helios
