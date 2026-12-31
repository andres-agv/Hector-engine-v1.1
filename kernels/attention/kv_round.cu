// kernels/attention/kv_round.cu
// Prueba de calidad del KV cuantizado: redondea en su sitio las filas de K y V recién escritas, que siguen
// en FP16. No ahorra memoria ni tiempo; da el mismo error que tendría el KV guardado de verdad así, sin
// cambiar los kernels que lo leen. Apagado (HELIOS_KV_PRUEBA sin poner) no lanza nada.
//
// hq8: los superbloques del conversor (src/hqs/hq8.rs) sobre la fila [cabezas · dim]: 256 valores, un paso
// FP16 `d`, uno por grupo de 32 en u8 (d · q / 255) y códigos en [-127, 127]. hq8 a 4 bits es lo mismo con
// códigos en [-7, 7]. fila8: un solo paso FP16 por cabeza y códigos de 8 bits.
// Divisiones exactas a propósito: con las de fast math el último bit no sale como en el conversor.

#include "kernels.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace helios {
namespace kernels {

namespace {

constexpr int KR_THREADS = 256;
constexpr int KR_MAX_CHUNK = 512;
constexpr float KR_EPS = 1e-12f;

// El FP16 más cercano que no se queda por debajo de x > 0.
__device__ __forceinline__ float half_at_least(float x) {
    unsigned short bits = __half_as_ushort(__float2half_rn(x));
    if (__half2float(__ushort_as_half(bits)) < x) ++bits;
    return __half2float(__ushort_as_half(bits));
}

// Un bloque por trozo de fila: seq_len filas, dos cachés (K y V) y los trozos de cada fila.
__global__ void kv_round_kernel(half* __restrict__ k_cache, half* __restrict__ v_cache, int seq_len, int row_dim,
                                int slots, int position, const int32_t* __restrict__ d_position, int chunk,
                                int group, float limit) {
    const int chunks = (row_dim + chunk - 1) / chunk;
    const int c = blockIdx.x % chunks;
    const int which = (blockIdx.x / chunks) % 2;
    const int row = blockIdx.x / (2 * chunks);
    if (row >= seq_len) return;
    const int slot = ((d_position ? *d_position : position) + row) % slots;
    half* x = (which ? v_cache : k_cache) + size_t(slot) * row_dim + size_t(c) * chunk;
    const int n = min(chunk, row_dim - c * chunk);
    const int groups = (n + group - 1) / group;

    __shared__ float s_step[KR_MAX_CHUNK / 32];
    __shared__ float s_peak;
    if (threadIdx.x < groups) {
        float top = 0.0f;
        for (int i = threadIdx.x * group; i < min(n, (threadIdx.x + 1) * group); ++i) top = fmaxf(top, fabsf(__half2float(x[i])));
        s_step[threadIdx.x] = __fdiv_rn(top, limit);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float peak = 0.0f;
        for (int g = 0; g < groups; ++g) peak = fmaxf(peak, s_step[g]);
        s_peak = peak > KR_EPS ? half_at_least(peak) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < groups) {
        const float q = s_peak > 0.0f ? fminf(255.0f, fmaxf(1.0f, ceilf(__fmul_rn(__fdiv_rn(s_step[threadIdx.x], s_peak), 255.0f)))) : 0.0f;
        s_step[threadIdx.x] = groups == 1 ? s_peak : __fdiv_rn(__fmul_rn(s_peak, q), 255.0f);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += KR_THREADS) {
        const float step = s_step[i / group];
        const float code = step > KR_EPS ? fminf(limit, fmaxf(-limit, roundf(__fdiv_rn(__half2float(x[i]), step)))) : 0.0f;
        x[i] = __float2half_rn(__fmul_rn(code, step));
    }
}

KvRound mode_from_env() {
    const char* value = std::getenv("HELIOS_KV_PRUEBA");
    return kv_round_mode(value ? value : "no");
}

KvRound& current_mode() {
    static KvRound mode = mode_from_env();
    return mode;
}

}  // namespace

KvRound kv_round_mode(const char* name) {
    const std::string value = name;
    if (value.empty() || value == "no") return KvRound::Off;
    if (value == "hq8") return KvRound::Hq8;
    if (value == "fila8") return KvRound::Row8;
    if (value == "hq4") return KvRound::Hq4;
    throw std::runtime_error("HELIOS_KV_PRUEBA: no, hq8, fila8 o hq4, no '" + value + "'");
}

void set_kv_round(KvRound mode) { current_mode() = mode; }

void launch_kv_round(half* k_cache, half* v_cache, int seq_len, int kv_heads, int head_dim, int slots, int position,
                     const int32_t* d_position, cudaStream_t stream) {
    const KvRound mode = current_mode();
    if (mode == KvRound::Off) return;
    if (head_dim > KR_MAX_CHUNK) throw std::runtime_error("kv_round: head_dim demasiado grande");
    const int chunk = mode == KvRound::Row8 ? head_dim : 256;
    const int group = mode == KvRound::Row8 ? head_dim : 32;
    const int row_dim = kv_heads * head_dim;
    const int blocks = seq_len * 2 * ((row_dim + chunk - 1) / chunk);
    kv_round_kernel<<<blocks, KR_THREADS, 0, stream>>>(k_cache, v_cache, seq_len, row_dim, slots, position, d_position,
                                                       chunk, group, mode == KvRound::Hq4 ? 7.0f : 127.0f);
}

}  // namespace kernels
}  // namespace helios
