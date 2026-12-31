// kernels/matmul/matmul_fq4.cu
// FQ4 (`fq4_g256`): los 4 bits con que se entrenó Muse Glimmer 1.5, tal como los publica Meta.
//
// Un tensor [N, K] son dos planos: los códigos [N, K/2] (nibble bajo = columna par) y detrás, por fila y grupo
// de 256, {escala, desplazamiento} FP16. Peso = (código + desplazamiento) · escala.
//
// El modelo se entrenó con las entradas en INT8, una escala por fila (token), y así se calcula aquí:
//
//   y[m, n] = ea[m] · Σ_g escala[n, g] · (Σ_k código · a[m, k] + desplazamiento[n, g] · suma[m, g])
//
// El producto de enteros es exacto y lo hacen las unidades tensoriales: dieciséis filas leen los pesos una
// sola vez, como una. Lo usa el borrador especulativo, que comprueba 16 tokens por vuelta.
//
// La entrada cuantizada guarda cada bloque de 256 en dos mitades, las columnas pares y las impares: así cada
// nibble de un byte de pesos multiplica a una mitad contigua y los pesos no se recolocan.
#include "kernels_matmul.hpp"
#include "cublas_context.hpp"
#include <cuda_fp16.h>
#include <cstdlib>
#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

constexpr int GROUP = 256;
constexpr int ROWS = 16;
// Desde tantas filas, descomprimir a FP16 y cuBLAS. HELIOS_FQ4_GEMM=N lo cambia, para medir.
const int FQ4_GEMM_MIN_ROWS = [] { const char* v = getenv("HELIOS_FQ4_GEMM"); return v && *v ? atoi(v) : 160; }();

// c += a · b, con a de 16 filas x 32 (s8) y b de 32 x 8 columnas (u8). a[0], a[2]: filas 0-7; a[1], a[3]: 8-15.
template <bool SECOND>
__device__ __forceinline__ void mma_s8u8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[0]), "+r"(c[1]) : "r"(a2), "r"(b1));
    if (SECOND) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[2]), "+r"(c[3]) : "r"(a1), "r"(b0));
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n" : "+r"(c[2]), "+r"(c[3]) : "r"(a3), "r"(b1));
    }
#endif
}

// Entero a FP32, exacto hasta 2^22: la conversión de siempre va a un cuarto del ritmo.
__device__ __forceinline__ float small_int(int v) { return __int_as_float(v + 0x4B400000) - 12582912.0f; }

__global__ void quantize_rows_kernel(const half* __restrict__ x, int8_t* __restrict__ codes, float* __restrict__ scales,
                                     int* __restrict__ sums, int K) {
    const int m = blockIdx.x, T = blockDim.x;
    __shared__ float s_max[32];
    const half* row = x + size_t(m) * K;
    float peak = 0.0f;
    for (int k = threadIdx.x; k < K; k += T) peak = fmaxf(peak, fabsf(__half2float(row[k])));
    for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFF, peak, o));
    if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = peak;
    __syncthreads();
    for (int w = 0; w < T / 32; w++) peak = fmaxf(peak, s_max[w]);
    const float scale = __half2float(__float2half_rn(fmaxf(peak / 127.0f, 5.9604644775390625e-8f)));
    if (threadIdx.x == 0) scales[m] = scale;
    const int G = K / GROUP;
    // Cada warp, un grupo; cada hilo, ocho columnas.
    for (int g = threadIdx.x >> 5; g < G; g += T / 32) {
        int sum = 0;
        for (int i = threadIdx.x & 31; i < GROUP; i += 32) {
            const int q = int(fminf(fmaxf(rintf(__half2float(row[g * GROUP + i]) / scale), -127.0f), 127.0f));
            codes[size_t(m) * K + g * GROUP + (i >> 1) + (i & 1) * 128] = int8_t(q);
            sum += q;
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
        if ((threadIdx.x & 31) == 0) sums[m * G + g] = sum;
    }
}

// SECOND: hay más de 8 filas en esta tanda de 16. TILES: columnas de salida por bloque, de 8 en 8. WARPS: tramos en
// que se parte K, uno por warp.
template <bool SECOND, int TILES, int WARPS>
__global__ void matmul_fq4_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scales, const int* __restrict__ sums,
                                  const uint8_t* __restrict__ w, half* __restrict__ out, int M, int K, int N) {
    const int G = K / GROUP, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, r = lane >> 2;
    const int m0 = blockIdx.y * ROWS, n0 = blockIdx.x * TILES * 8;
    const uint32_t* pairs = reinterpret_cast<const uint32_t*>(w + size_t(N) * (K / 2));
    const int rows[2] = {m0 + r, m0 + r + 8};
    const bool live[2] = {rows[0] < M, SECOND && rows[1] < M};
    __shared__ float s_part[WARPS][TILES * 4][32];

    float acc[TILES][4] = {};
    const int first = warp * G / WARPS, last = (warp + 1) * G / WARPS;
    for (int g = first; g < last; g++) {
        uint4 b[TILES][2];
        for (int t = 0; t < TILES; t++) {
            const uint4* p = reinterpret_cast<const uint4*>(w + size_t(n0 + 8 * t + r) * (K / 2) + g * 128);
            b[t][0] = p[q];
            b[t][1] = p[4 + q];
        }
        uint32_t head[TILES][2];
        for (int t = 0; t < TILES; t++)
            for (int i = 0; i < 2; i++) head[t][i] = pairs[size_t(n0 + 8 * t + 2 * q + i) * G + g];
        uint4 a[2][2][2];       // [fila][par o impar][mitad]
        float sum[2];
        for (int i = 0; i < 2; i++) {
            const uint4* p = reinterpret_cast<const uint4*>(codes + size_t(rows[i]) * K + g * GROUP);
            const uint4 zero = make_uint4(0, 0, 0, 0);
            for (int h = 0; h < 2; h++)
                for (int j = 0; j < 2; j++) a[i][h][j] = live[i] ? p[8 * h + 4 * j + q] : zero;
            sum[i] = live[i] ? float(sums[rows[i] * G + g]) : 0.0f;
        }
        for (int t = 0; t < TILES; t++) {
            int c[4] = {0, 0, 0, 0};
            for (int j = 0; j < 2; j++) {
                const uint4 v = b[t][j];
                constexpr uint32_t LOW = 0x0F0F0F0Fu;
                mma_s8u8<SECOND>(c, a[0][0][j].x, a[1][0][j].x, a[0][0][j].y, a[1][0][j].y, v.x & LOW, v.y & LOW);
                mma_s8u8<SECOND>(c, a[0][0][j].z, a[1][0][j].z, a[0][0][j].w, a[1][0][j].w, v.z & LOW, v.w & LOW);
                mma_s8u8<SECOND>(c, a[0][1][j].x, a[1][1][j].x, a[0][1][j].y, a[1][1][j].y, (v.x >> 4) & LOW, (v.y >> 4) & LOW);
                mma_s8u8<SECOND>(c, a[0][1][j].z, a[1][1][j].z, a[0][1][j].w, a[1][1][j].w, (v.z >> 4) & LOW, (v.w >> 4) & LOW);
            }
            for (int i = 0; i < 2; i++) {
                const __half2 h = *reinterpret_cast<const __half2*>(&head[t][i]);
                const float scale = __half2float(__low2half(h)), offset = __half2float(__high2half(h));
                acc[t][i] += (small_int(c[i]) + offset * sum[0]) * scale;
                if (SECOND) acc[t][2 + i] += (small_int(c[2 + i]) + offset * sum[1]) * scale;
            }
        }
    }
    for (int t = 0; t < TILES; t++)
        for (int i = 0; i < (SECOND ? 4 : 2); i++) s_part[warp][t * 4 + i][lane] = acc[t][i];
    __syncthreads();
    // Los tramos de K se suman siempre en el mismo orden.
    for (int t = warp; t < TILES; t += WARPS)
        for (int i = 0; i < (SECOND ? 4 : 2); i++) {
            const int n = n0 + 8 * t + 2 * q + (i & 1), m = rows[i >> 1];
            if (!live[i >> 1] || n >= N) continue;
            float y = 0.0f;
            for (int k = 0; k < WARPS; k++) y += s_part[k][t * 4 + i][lane];
            out[size_t(m) * N + n] = __float2half_rn(y * row_scales[m]);
        }
}

// Para las tandas largas: los pesos y la entrada ya cuantizada, en FP16 (cada hilo, ocho valores).
__global__ void dequant_fq4_kernel(const uint8_t* __restrict__ w, half* __restrict__ out, int K, int N) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x, total = size_t(N) * K / 8;
    if (i >= total) return;
    const uint32_t codes = reinterpret_cast<const uint32_t*>(w)[i];
    const half* pair = reinterpret_cast<const half*>(w + size_t(N) * (K / 2)) + (i / (GROUP / 8)) * 2;
    const float scale = __half2float(pair[0]), offset = __half2float(pair[1]);
    __half2 v[4];
    for (int j = 0; j < 4; j++) {
        v[j] = __floats2half2_rn((float((codes >> (8 * j)) & 15u) + offset) * scale, (float((codes >> (8 * j + 4)) & 15u) + offset) * scale);
    }
    reinterpret_cast<uint4*>(out)[i] = make_uint4(*reinterpret_cast<uint32_t*>(&v[0]), *reinterpret_cast<uint32_t*>(&v[1]),
                                                  *reinterpret_cast<uint32_t*>(&v[2]), *reinterpret_cast<uint32_t*>(&v[3]));
}

__global__ void dequant_input_kernel(const int8_t* __restrict__ codes, const float* __restrict__ scales, half* __restrict__ out, int K) {
    const int m = blockIdx.x;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int in_group = k % GROUP;
        const int8_t q = codes[size_t(m) * K + (k - in_group) + (in_group >> 1) + (in_group & 1) * 128];
        out[size_t(m) * K + k] = __float2half_rn(float(q) * scales[m]);
    }
}

// Una fila de la tabla por token, ocho columnas por hilo; un id fuera de la tabla da ceros, como en los demás.
__global__ void embedding_fq4_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ table, half* __restrict__ out,
                                     int vocab, int dim) {
    const int first = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (first >= dim) return;
    const int row = ids[blockIdx.x];
    half* dst = out + size_t(blockIdx.x) * dim + first;
    if (row < 0 || row >= vocab) {
        for (int i = 0; i < 8; i++) dst[i] = __float2half(0.0f);
        return;
    }
    const uint32_t codes = *reinterpret_cast<const uint32_t*>(table + size_t(row) * (dim / 2) + first / 2);
    const half* pair = reinterpret_cast<const half*>(table + size_t(vocab) * (dim / 2)) + (size_t(row) * (dim / GROUP) + first / GROUP) * 2;
    const float scale = __half2float(pair[0]), offset = __half2float(pair[1]);
    for (int i = 0; i < 8; i++) dst[i] = __float2half_rn((float((codes >> (4 * i)) & 15u) + offset) * scale);
}

}  // namespace

void launch_embedding_fq4(const int32_t* indices, const uint8_t* table, half* output, int batch_size, int seq_len,
                          int vocab_size, int dim, cudaStream_t stream) {
    const int tokens = batch_size * seq_len;
    if (tokens <= 0) return;
    embedding_fq4_kernel<<<dim3(tokens, (dim / 8 + 255) / 256), 256, 0, stream>>>(indices, table, output, vocab_size, dim);
}

size_t fq4_input_bytes(int M, int K) { return size_t(M) * (size_t(K) + sizeof(float) + size_t(K / GROUP) * sizeof(int)); }

void launch_quantize_fq4_input(const half* x, void* input, int M, int K, cudaStream_t stream) {
    auto* codes = static_cast<int8_t*>(input);
    auto* scales = reinterpret_cast<float*>(codes + size_t(M) * K);
    quantize_rows_kernel<<<M, 256, 0, stream>>>(x, codes, scales, reinterpret_cast<int*>(scales + M), K);
}

void launch_matmul_fq4(const void* input, const uint8_t* weights, half* out, int M, int K, int N, cudaStream_t stream) {
    const auto* codes = static_cast<const int8_t*>(input);
    const auto* scales = reinterpret_cast<const float*>(codes + size_t(M) * K);
    if (M >= FQ4_GEMM_MIN_ROWS) {
        half* plain = dequant_scratch(size_t(N) * K + size_t(M) * K);
        half* rows = plain + size_t(N) * K;
        const size_t blocks = (size_t(N) * K / 8 + 255) / 256;
        dequant_fq4_kernel<<<dim3(unsigned(blocks)), 256, 0, stream>>>(weights, plain, K, N);
        dequant_input_kernel<<<M, 256, 0, stream>>>(codes, scales, rows, K);
        // Hgemm, como el prefill de los demás formatos: acumula en FP16 (ver matmul_cublas.cu).
        const half one = __float2half(1.0f), zero = __float2half(0.0f);
        const auto handle = cublas_handle_for_stream(stream);
        if (cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, plain, K, rows, K, &zero, out, N) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("FQ4: cublasHgemm");
        }
        return;
    }
    // Medido con las matrices de Glimmer en Ada y Turing: K en 16 tramos deja los bloques cortos y bien repartidos
    // entre los SM; con 8, los de K larga iban a la mitad del ancho de banda.
    constexpr int WARPS = 16;
    const int tiles = M > 8 ? 2 : 1;
    const dim3 grid((N + tiles * 8 - 1) / (tiles * 8), (M + ROWS - 1) / ROWS);
    const auto kernel = M > 8 ? matmul_fq4_kernel<true, 2, WARPS> : matmul_fq4_kernel<false, 1, WARPS>;
    kernel<<<grid, WARPS * 32, 0, stream>>>(codes, scales, reinterpret_cast<const int*>(scales + M), weights, out, M, K, N);
}

}  // namespace kernels
}  // namespace helios
