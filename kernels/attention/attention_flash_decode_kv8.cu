// Decode partido en la secuencia con el KV en 8 bits (kv8.cuh). Es el de attention_flash_decode.cu, con los mismos
// trozos y la misma unión, pero lee de cuatro en cuatro valores: las mismas lecturas que en FP16 (un código y un
// paso donde había dos parejas) y la mitad de memoria.
#include "flash_decode_common.cuh"
#include "kv8.cuh"

namespace helios {
namespace kernels {

namespace {

constexpr int K8_ILP = 4;    // claves por warp a la vez en Q·K
constexpr int K8_VILP = 8;   // filas de V por hilo a la vez en P·V

template <int HD>
__global__ __launch_bounds__(FD_THREADS) void flash_decode_kv8_partial_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
    float* __restrict__ partials, const int32_t* __restrict__ d_seq_len,
    int num_heads, int num_kv_heads, float scale, int window,
    int cache_slots, int splits, int min_chunk, const int* __restrict__ qsa_list, int qsa_ratio) {
    constexpr int QUADS = HD / 4;
    static_assert(FD_THREADS % QUADS == 0, "cada hilo lleva cuatro valores de V");
    constexpr int GROUPS = FD_THREADS / QUADS;   // grupos de hilos que se reparten las claves en P·V
    const int h = blockIdx.x;
    const int split = blockIdx.y;
    const FdKeys keys = fd_keys(*d_seq_len, window, qsa_list, qsa_ratio);
    int chunk, active_splits;
    fd_split_range(keys.count, splits, min_chunk, chunk, active_splits);
    if (split >= active_splits) return;
    const int begin = split * chunk;
    const int end = min(begin + chunk, keys.count);

    const int first = h / (num_heads / num_kv_heads) * HD;   // el primer valor de la cabeza en la fila
    const size_t row_bytes = kv8::row_bytes(num_kv_heads * HD);

    __shared__ float4 q_s[QUADS];
    __shared__ float s_p[FD_TILE];
    __shared__ int s_slot[FD_TILE];
    __shared__ float s_red[FD_WARPS];
    __shared__ float4 s_acc[FD_THREADS];

    if (threadIdx.x < QUADS) {
        const half2* q = reinterpret_cast<const half2*>(Q + size_t(h) * HD) + 2 * threadIdx.x;
        const float2 a = __half22float2(q[0]), b = __half22float2(q[1]);
        q_s[threadIdx.x] = make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
    }
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = threadIdx.x / QUADS, quad = threadIdx.x % QUADS;
    const int v_code = kv8::code_at(first + 4 * quad), v_step = kv8::step_at(first + 4 * quad);

    float m = -INFINITY, l = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int tile = begin; tile < end; tile += FD_TILE) {
        const int n = min(FD_TILE, end - tile);
        for (int i = threadIdx.x; i < n; i += FD_THREADS) s_slot[i] = keys.position(tile + i) % cache_slots;
        __syncthreads();
        for (int base = warp * K8_ILP; base < n; base += FD_WARPS * K8_ILP) {
            float dot[K8_ILP];
            const uint8_t* rows[K8_ILP];
            #pragma unroll
            for (int j = 0; j < K8_ILP; ++j) {
                dot[j] = 0.0f;
                rows[j] = K + size_t(s_slot[min(base + j, n - 1)]) * row_bytes;
            }
            #pragma unroll
            for (int x = 0; x < QUADS; x += 32) {
                const int e = first + 4 * (x + lane);
                const int code = kv8::code_at(e), step = kv8::step_at(e);
                const float4 q = q_s[x + lane];
                uint32_t c[K8_ILP];
                half s[K8_ILP];
                #pragma unroll
                for (int j = 0; j < K8_ILP; ++j) {
                    c[j] = *reinterpret_cast<const uint32_t*>(rows[j] + code);
                    s[j] = *reinterpret_cast<const half*>(rows[j] + step);
                }
                #pragma unroll
                for (int j = 0; j < K8_ILP; ++j) {
                    const float4 k = kv8::codes_to_float(c[j]);
                    const float t = fmaf(q.w, k.w, fmaf(q.z, k.z, fmaf(q.y, k.y, q.x * k.x)));
                    dot[j] = fmaf(t, __half2float(s[j]), dot[j]);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (int j = 0; j < K8_ILP; ++j) dot[j] += __shfl_xor_sync(0xffffffff, dot[j], o);
            }
            if (lane < K8_ILP && base + lane < n) {
                float v = dot[0];
                #pragma unroll
                for (int j = 1; j < K8_ILP; ++j) if (lane == j) v = dot[j];
                s_p[base + lane] = v;
            }
        }
        __syncthreads();

        float local = -INFINITY;
        for (int i = threadIdx.x; i < n; i += FD_THREADS) local = fmaxf(local, s_p[i]);
        const float new_m = fmaxf(m, fd_block_reduce(local, s_red, true));
        float part = 0.0f;
        for (int i = threadIdx.x; i < n; i += FD_THREADS) {
            const float e = expf(s_p[i] - new_m);
            s_p[i] = e;
            part += e;
        }
        const float tile_sum = fd_block_reduce(part, s_red, false);
        const float corr = expf(m - new_m);
        l = l * corr + tile_sum;
        m = new_m;

        acc.x *= corr; acc.y *= corr; acc.z *= corr; acc.w *= corr;
        for (int p = group; p < n; p += K8_VILP * GROUPS) {
            uint32_t c[K8_VILP];
            half s[K8_VILP];
            #pragma unroll
            for (int j = 0; j < K8_VILP; ++j) {
                const uint8_t* row = V + size_t(s_slot[min(p + j * GROUPS, n - 1)]) * row_bytes;
                c[j] = *reinterpret_cast<const uint32_t*>(row + v_code);
                s[j] = *reinterpret_cast<const half*>(row + v_step);
            }
            #pragma unroll
            for (int j = 0; j < K8_VILP; ++j) {
                const int at = p + j * GROUPS;
                const float w = at < n ? s_p[at] * __half2float(s[j]) : 0.0f;
                const float4 v = kv8::codes_to_float(c[j]);
                acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
            }
        }
        __syncthreads();
    }

    float* out = partials + (size_t(h) * splits + split) * (HD + 2);
    if (threadIdx.x == 0) { out[0] = m; out[1] = l; }
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    if (group > 0) return;
    #pragma unroll
    for (int g = 1; g < GROUPS; ++g) {
        const float4 o = s_acc[g * QUADS + quad];
        acc.x += o.x; acc.y += o.y; acc.z += o.z; acc.w += o.w;
    }
    // `partials` lleva dos valores delante de la salida: no está alineado a 16 bytes.
    float2* out_acc = reinterpret_cast<float2*>(out + 2) + 2 * quad;
    out_acc[0] = make_float2(acc.x, acc.y);
    out_acc[1] = make_float2(acc.z, acc.w);
}

}  // namespace

bool launch_attention_flash_decode_kv8_dp(
    const half* q, const uint8_t* k_cache, const uint8_t* v_cache, half* output, float* partials,
    const int32_t* d_seq_len, int num_heads, int num_kv_heads, int head_dim, float scale, int window_size,
    int cache_slots, int splits, int min_chunk, cudaStream_t stream, const int* qsa_list, int qsa_ratio) {
    const auto kernel = head_dim == 128 ? flash_decode_kv8_partial_kernel<128>
                      : head_dim == 256 ? flash_decode_kv8_partial_kernel<256>
                      : head_dim == 512 ? flash_decode_kv8_partial_kernel<512> : nullptr;
    if (!kernel) return false;
    kernel<<<dim3(num_heads, splits), FD_THREADS, 0, stream>>>(q, k_cache, v_cache, partials, d_seq_len, num_heads,
        num_kv_heads, scale, window_size, cache_slots, splits, min_chunk, qsa_list, qsa_ratio);
    launch_flash_decode_merge(partials, output, d_seq_len, num_heads, head_dim, window_size, splits, min_chunk, qsa_list,
                              qsa_ratio, stream);
    return true;
}

}  // namespace kernels
}  // namespace helios
