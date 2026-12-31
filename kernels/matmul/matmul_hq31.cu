// MATMUL HQ3.1: 3-bit affine superblocks of 256 weights, with 4-bit group scales and mins.
//   hq31      groups of 8:  40 B header + 96 B of codes = 136 B (4.25 bits)
//   hq31_g16  groups of 16: 24 B header + 96 B of codes = 120 B (3.75 bits)
// Header: d_scale, d_min, min_base (FP16), 2 B padding, one 4-bit scale per group (the even
// group in the high nibble) and then one 4-bit min per group. Codes: 3 bytes per 8 weights,
// LSB first. weight = q * (d_scale * s/15) / 7 + min_base + d_min * m/15.
// Short batches loop a GEMV per row; from COMPACT_GEMM_THRESHOLD rows the matrix is expanded
// to FP16 once and cuBLAS multiplies it.

#include "hqs_common.cuh"
#include "hqs_compact_common.cuh"
#include "hq31_g16_gemv.cuh"
#include "hqs_tune.hpp"
#include "cublas_context.hpp"
#include "kernels_matmul.hpp"
#include "per_device.hpp"
#include <cuda_fp16.h>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace helios {
namespace kernels {

namespace {

template<int GROUP>
struct Hq31Layout {
    static constexpr int GROUPS = hqs::SUPER_BLOCK_SIZE / GROUP;
    static constexpr int MIN_OFFSET = 8 + GROUPS / 2;
    static constexpr int HEADER = MIN_OFFSET + GROUPS / 2;
    static constexpr int BLOCK = HEADER + hqs::HQ31_PAYLOAD;
    // Lanes 0..31 take 8 weights each; this many lanes share a group.
    static constexpr int LANES_PER_GROUP = GROUP / 8;
};
static_assert(Hq31Layout<8>::BLOCK == hqs::HQ31_BLOCK_SIZE, "hq31 is 136 bytes");
static_assert(Hq31Layout<16>::BLOCK == 120, "hq31_g16 is 120 bytes");

constexpr int HQ31_MAX_K_SHARED = 16384;
// En cuántas cadenas se reparte la suma de una fila (ver gemv_hq31_kernel).
constexpr int HQ31_SUM_CHAINS = 4;

// The coefficients of the 8 weights of `lane` and their packed 24-bit codes. The GEMV and the
// dequantization both build each weight as fmaf(q, scoeff, min_f), so they agree bit for bit.
template<int GROUP>
__device__ __forceinline__ uint32_t hq31_lane(const uint8_t* block, int lane,
                                              float& scoeff, float& min_f) {
    using L = Hq31Layout<GROUP>;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(block);
    const uint32_t h0 = words[0], h1 = words[1];
    const float d_scale = __half2float(__ushort_as_half(h0 & 0xFFFF));
    const float d_min = __half2float(__ushort_as_half(h0 >> 16));
    const float min_base = __half2float(__ushort_as_half(h1 & 0xFFFF));
    const int group = lane / L::LANES_PER_GROUP;
    const uint8_t sp = block[8 + (group >> 1)];
    const uint8_t mp = block[L::MIN_OFFSET + (group >> 1)];
    const uint8_t q_s = (group & 1) ? (sp & 0x0F) : (sp >> 4);
    const uint8_t q_m = (group & 1) ? (mp & 0x0F) : (mp >> 4);
    scoeff = d_scale * float(q_s) * (1.0f / 15.0f) * (1.0f / hqs::Q_MAX_3BIT);
    min_f = fmaf(d_min, float(q_m) * (1.0f / 15.0f), min_base);
    const int off = L::HEADER + lane * 3;
    return uint32_t(block[off]) | (uint32_t(block[off + 1]) << 8) | (uint32_t(block[off + 2]) << 16);
}

template<int GROUP, int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__global__ void gemv_hq31_kernel(const half* __restrict__ input, const uint8_t* __restrict__ weights,
                                 half* __restrict__ output, int K, int N) {
    using namespace hqs;
    using L = Hq31Layout<GROUP>;
    extern __shared__ half s_input[];
    {
        const int block_size = WARPS_PER_ROW * ROWS_PER_BLOCK * 32;
        const float4* src = reinterpret_cast<const float4*>(input);
        float4* dst = reinterpret_cast<float4*>(s_input);
        const int n_vec = K / 8;
        for (int i = threadIdx.x; i < n_vec; i += block_size) dst[i] = src[i];
        for (int i = n_vec * 8 + threadIdx.x; i < K; i += block_size) s_input[i] = input[i];
    }
    __syncthreads();

    const int threads_per_row = WARPS_PER_ROW * 32;
    const int row_group = threadIdx.x / threads_per_row;
    const int local_tid = threadIdx.x % threads_per_row;
    const int warp_in_group = local_tid / 32;
    const int lane = local_tid % 32;
    const int row = blockIdx.x * ROWS_PER_BLOCK + row_group;
    // Las filas que sobran en el último bloque no salen con `return`: tienen que llegar al
    // `__syncthreads()` de abajo como las demás. No leen pesos y no escriben.
    const bool live = row < N;

    float* s_partial = reinterpret_cast<float*>(s_input + K);
    const int total_sb = (K + SUPER_BLOCK_SIZE - 1) / SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = weights + (size_t)row * total_sb * L::BLOCK;

    // El orden de la suma es el mismo con cualquier WARPS_PER_ROW: los superbloques se
    // reparten en HQ31_SUM_CHAINS cadenas por su índice, cada cadena se reduce entre los 32
    // hilos por su lado y las cadenas se juntan en árbol (c0+c2)+(c1+c3). Un warp lleva
    // HQ31_SUM_CHAINS / WARPS_PER_ROW cadenas. Sin esto cada geometría redondeaba distinto y,
    // como `gemv_tuned` elige midiendo tiempos, el mismo modelo daba textos distintos de un
    // arranque a otro.
    constexpr int CHAINS = HQ31_SUM_CHAINS / WARPS_PER_ROW;
    static_assert(CHAINS >= 1 && CHAINS * WARPS_PER_ROW == HQ31_SUM_CHAINS,
                  "WARPS_PER_ROW tiene que dividir a HQ31_SUM_CHAINS");
    float acc[CHAINS];
    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) acc[c] = 0.0f;

    const auto superblock = [&](int sb, float& sum) {
        float scoeff, min_f;
        const uint32_t packed = hq31_lane<GROUP>(row_weights + (size_t)sb * L::BLOCK, lane, scoeff, min_f);
        const int k_base = sb * SUPER_BLOCK_SIZE + lane * 8;
        if (k_base + 8 <= K) {
            const half2* in2 = reinterpret_cast<const half2*>(s_input + k_base);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t q0 = (packed >> ((i * 2) * 3)) & 0x07;
                const uint32_t q1 = (packed >> ((i * 2 + 1) * 3)) & 0x07;
                const float2 x = __half22float2(in2[i]);
                sum = fmaf(fmaf(float(q0), scoeff, min_f), x.x, sum);
                sum = fmaf(fmaf(float(q1), scoeff, min_f), x.y, sum);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const int k_idx = k_base + i;
                if (k_idx < K) {
                    const uint32_t q = (packed >> (i * 3)) & 0x07;
                    sum = fmaf(fmaf(float(q), scoeff, min_f), __half2float(s_input[k_idx]), sum);
                }
            }
        }
    };
    // La cadena c de este warp lleva los superbloques warp_in_group + c*WARPS_PER_ROW (mod 4).
    for (int sb = warp_in_group; live && sb < total_sb; sb += HQ31_SUM_CHAINS) {
        #pragma unroll
        for (int c = 0; c < CHAINS; ++c) {
            const int at = sb + c * WARPS_PER_ROW;
            if (at < total_sb) superblock(at, acc[c]);
        }
    }

    #pragma unroll
    for (int c = 0; c < CHAINS; ++c) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            acc[c] += __shfl_down_sync(0xFFFFFFFF, acc[c], offset);
    }
    // Las cadenas de un mismo warp distan WARPS_PER_ROW: juntarlas aquí es el primer nivel
    // del árbol, el mismo que hace abajo la reducción entre warps cuando son cuatro.
    float joined = acc[0];
    if constexpr (CHAINS == 2) joined = acc[0] + acc[1];
    if constexpr (CHAINS == 4) joined = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    if (lane == 0) s_partial[row_group * WARPS_PER_ROW + warp_in_group] = joined;
    __syncthreads();
    if (warp_in_group == 0 && lane < WARPS_PER_ROW) {
        float value = s_partial[row_group * WARPS_PER_ROW + lane];
        // La máscara nombra solo los hilos que entran en la rama: con 0xFFFFFFFF el shuffle
        // espera a 32 de los que llegan WARPS_PER_ROW, que es comportamiento indefinido y ya
        // colgó hq41 y hq51 (matmul_hq41_hq51.cu).
        constexpr unsigned RED_MASK =
            (WARPS_PER_ROW >= 32) ? 0xFFFFFFFFu : ((1u << WARPS_PER_ROW) - 1u);
        #pragma unroll
        for (int offset = WARPS_PER_ROW / 2; offset > 0; offset >>= 1)
            value += __shfl_down_sync(RED_MASK, value, offset);
        if (lane == 0 && live) output[row] = __float2half(value);
    }
}

// The 8 weights of `lane` of a superblock in FP16, packed for one 16-byte store. Shared by the
// dequantization and the embedding, so both give the GEMV's values bit for bit.
template<int GROUP>
__device__ __forceinline__ uint4 hq31_eight(const uint8_t* block, int lane) {
    float scoeff, min_f;
    const uint32_t packed = hq31_lane<GROUP>(block, lane, scoeff, min_f);
    uint32_t out[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half lo = __float2half(fmaf(float((packed >> (i * 6)) & 7u), scoeff, min_f));
        const half hi = __float2half(fmaf(float((packed >> (i * 6 + 3)) & 7u), scoeff, min_f));
        out[i] = uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// One thread per 8 weights; K is a multiple of 256.
template<int GROUP>
__global__ void dequant_hq31_kernel(const uint8_t* __restrict__ weights, half* __restrict__ output,
                                    int K, int N) {
    using L = Hq31Layout<GROUP>;
    const int row = blockIdx.x;
    const int first = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (row >= N || first >= K) return;
    const uint8_t* block = weights + (size_t(row) * (K / 256) + first / 256) * L::BLOCK;
    *reinterpret_cast<uint4*>(output + size_t(row) * K + first) = hq31_eight<GROUP>(block, (first % 256) / 8);
}

// Embedding: one thread per 8 weights of a token's row, as dequant_hq31_kernel. Ids out of range
// give a zero row, like the other formats.
template<int GROUP>
__global__ void embedding_hq31_kernel(const int32_t* __restrict__ indices, const uint8_t* __restrict__ table,
                                      half* __restrict__ output, int vocab, int dim) {
    using L = Hq31Layout<GROUP>;
    const int token = blockIdx.x;
    const int first = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (first >= dim) return;
    const int row = indices[token];
    uint4* dst = reinterpret_cast<uint4*>(output + size_t(token) * dim + first);
    if (row < 0 || row >= vocab) { *dst = make_uint4(0, 0, 0, 0); return; }
    const uint8_t* block = table + (size_t(row) * (dim / 256) + first / 256) * L::BLOCK;
    *dst = hq31_eight<GROUP>(block, (first % 256) / 8);
}

// MoE experts in hq31_g16: one GEMV per chosen expert, with the address worked out here so that
// it holds in a CUDA Graph (`indices` is read on every run). One warp per row, RPB rows per block;
// each lane takes 8 weights of every superblock. With the expert cache, `weights` is the RAM copy
// and `cache` the VRAM slots: the map gives the slot (>= 0) or the place in the RAM copy (-1 - place).
// Each weight is fmaf(q, scoeff, min_f), as in the GEMV and the dequantization.
// NSB > 0: the row has exactly NSB superblocks and all their loads go out before any math (the
// `down` of 512 columns has two, the `gate_up` of 2048 eight); 0 loops over any count.
template<int GROUP, int RPB, bool VEC, int NSB>
__global__ void gemv_hq31_indexed_kernel(const half* __restrict__ input, const int32_t* __restrict__ indices,
                                         const uint8_t* __restrict__ weights, half* __restrict__ output,
                                         size_t expert_stride, int input_stride, int K, int N,
                                         const int32_t* __restrict__ slot_map,
                                         const uint8_t* __restrict__ cache) {
    using L = Hq31Layout<GROUP>;
    const int blocks_per_expert = (N + RPB - 1) / RPB;
    const int slot = blockIdx.x / blocks_per_expert;
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x % blocks_per_expert) * RPB + threadIdx.x / 32;
    if (row >= N) return;
    const int expert = indices[slot];
    const uint8_t* matrix = weights + size_t(expert) * expert_stride;
    if (slot_map) {
        const int cached = slot_map[expert];
        matrix = cached >= 0 ? cache + size_t(cached) * expert_stride
                             : weights + size_t(-1 - cached) * expert_stride;
    }
    const int total_sb = K / hqs::SUPER_BLOCK_SIZE;
    const uint8_t* row_weights = matrix + size_t(row) * total_sb * L::BLOCK;
    const half* x = input + size_t(slot) * input_stride;
    float acc = 0.0f;
    const auto one = [&](uint32_t packed, float scoeff, float min_f, int sb) {
        const int k = sb * hqs::SUPER_BLOCK_SIZE + lane * 8;
        half2 in[4];
        if constexpr (VEC) {
            *reinterpret_cast<uint4*>(in) = __ldg(reinterpret_cast<const uint4*>(x + k));
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) in[i] = __halves2half2(x[k + 2 * i], x[k + 2 * i + 1]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(in[i]);
            acc = fmaf(fmaf(float((packed >> (i * 6)) & 7u), scoeff, min_f), v.x, acc);
            acc = fmaf(fmaf(float((packed >> (i * 6 + 3)) & 7u), scoeff, min_f), v.y, acc);
        }
    };
    if constexpr (NSB > 0) {
        uint32_t packed[NSB];
        float scoeff[NSB], min_f[NSB];
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb)
            packed[sb] = hq31_lane<GROUP>(row_weights + size_t(sb) * L::BLOCK, lane, scoeff[sb], min_f[sb]);
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) one(packed[sb], scoeff[sb], min_f[sb], sb);
    } else {
        for (int sb = 0; sb < total_sb; ++sb) {
            float scoeff, min_f;
            const uint32_t packed = hq31_lane<GROUP>(row_weights + size_t(sb) * L::BLOCK, lane, scoeff, min_f);
            one(packed, scoeff, min_f, sb);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    if (lane == 0) output[size_t(slot) * N + row] = __float2half(acc);
}

template<int GROUP, int WPR, int RPB>
void launch_gemv(const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    const int blocks = (N + RPB - 1) / RPB;
    const size_t smem = K * sizeof(half) + RPB * WPR * sizeof(float);
    gemv_hq31_kernel<GROUP, WPR, RPB><<<blocks, WPR * RPB * 32, smem, stream>>>(input, weights, output, K, N);
}

using Launcher = void(*)(const half*, const uint8_t*, half*, int, int, cudaStream_t);

// Las geometrías entre las que se elige: warps por fila y filas por bloque. Todas dan el
// mismo resultado bit a bit (test_hq31_orden); solo cambia cuánto tardan. hq31_g16 usa el GEMV
// de hq31_g16_gemv.cuh: 1x8 y 2x4 ganan en gate/up y qkv, 4x2 con 2 vueltas en vuelo en down
// y 2x4 en el resto (tools/bench/bench_gemv_hq31.cu).
template<int GROUP>
Launcher gemv_geometry(int which) {
    static const Launcher variants[kernels::HQ31_GEMV_GEOMETRIES] = {
        launch_gemv<GROUP, 4, 4>, launch_gemv<GROUP, 2, 8>, launch_gemv<GROUP, 4, 1>};
    static const Launcher g16[kernels::HQ31_GEMV_GEOMETRIES] = {
        hq31_g16::launch_gemv<1, 8, 1>, hq31_g16::launch_gemv<2, 4, 1>, hq31_g16::launch_gemv<4, 2, 2>};
    return GROUP == 16 ? g16[which] : variants[which];
}

// Picks the fastest of three geometries for each device and shape, the first time it is seen.
template<int GROUP>
void gemv_tuned(const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    const Launcher variants[] = {gemv_geometry<GROUP>(0), gemv_geometry<GROUP>(1), gemv_geometry<GROUP>(2)};
    static std::unordered_map<uint64_t, int> cache;
    const uint64_t key = (uint64_t(PerDevice<int>::current_device()) << 58) |
                         (uint64_t(uint32_t(K)) << 32) | uint32_t(N);
    auto it = cache.find(key);
    if (it == cache.end()) {
        int best = 0;
        float best_ms = benchmark_cold_l2(variants[0], input, weights, output, K, N, stream);
        for (int i = 1; i < 3; ++i) {
            const float ms = benchmark_cold_l2(variants[i], input, weights, output, K, N, stream);
            if (ms < best_ms) { best = i; best_ms = ms; }
        }
        it = cache.emplace(key, best).first;
    }
    variants[it->second](input, weights, output, K, N, stream);
}

template<int GROUP>
void dequant(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    if (K <= 0 || N <= 0) return;
    if (K % 256) throw std::runtime_error("HQ3.1 dequantization requires K divisible by 256");
    dim3 grid(N, (K / 8 + 255) / 256);
    dequant_hq31_kernel<GROUP><<<grid, 256, 0, stream>>>(weights, output, K, N);
}

// Expands the matrix to FP16 in a per-device scratch and multiplies with cuBLAS (FP16
// accumulation, like the other compact formats in batched prefill).
template<int GROUP>
void matmul_cublas(const half* input, const uint8_t* weights, half* output, int M, int K, int N,
                   cudaStream_t stream) {
    // Scratch compartido por todos los formatos (cublas_context.hpp).
    half* scratch_data = dequant_scratch(size_t(N) * K);
    const auto handle = cublas_handle_for_stream(stream);
    if (!handle) throw std::runtime_error("HQ3.1 cuBLAS handle unavailable");
    dequant<GROUP>(weights, scratch_data, K, N, stream);
    const half alpha = __float2half(1.f), beta = __float2half(0.f);
    const auto result = cublasHgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                    scratch_data, K, input, K, &beta, output, N);
    if (result != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("HQ3.1 cublasHgemm failed");
}

template<int GROUP>
void matmul(const half* input, const uint8_t* weights, half* output, int M, int K, int N,
            cudaStream_t stream) {
    if (M <= 0 || K <= 0 || N <= 0) return;
    // The cuBLAS path needs whole superblocks; hq31 (groups of 8) keeps its old GEMV loop
    // for K that is not, as before.
    if (M >= COMPACT_GEMM_THRESHOLD && K % 256 == 0) {
        matmul_cublas<GROUP>(input, weights, output, M, K, N, stream);
        return;
    }
    if (GROUP != 8 && K % 256) throw std::runtime_error("hq31_g16 requires K divisible by 256");
    if (GROUP == 16 && !hq31_g16::input_ok(input)) {
        // El GEMV nuevo lee la entrada de 16 en 16 bytes; con otra alineación, el de antes.
        if (K > HQ31_MAX_K_SHARED) throw std::runtime_error("HQ3.1 GEMV K exceeds shared-memory limit");
        for (int m = 0; m < M; m++)
            launch_gemv<GROUP, 2, 8>(input + (size_t)m * K, weights, output + (size_t)m * N, K, N, stream);
        return;
    }
    if (GROUP == 8 && K > HQ31_MAX_K_SHARED) throw std::runtime_error("HQ3.1 GEMV K exceeds shared-memory limit");
    for (int m = 0; m < M; m++)
        gemv_tuned<GROUP>(input + (size_t)m * K, weights, output + (size_t)m * N, K, N, stream);
}

} // namespace

void launch_matmul_hq31(const half* input, const uint8_t* weights, half* output,
                        int M, int K, int N, cudaStream_t stream) {
    matmul<8>(input, weights, output, M, K, N, stream);
}

void launch_matmul_hq31_g16(const half* input, const uint8_t* weights, half* output,
                            int M, int K, int N, cudaStream_t stream) {
    matmul<16>(input, weights, output, M, K, N, stream);
}

void launch_gemv_hq31_geometry(int geometry, bool g16, const half* input, const uint8_t* weights, half* output,
                               int K, int N, cudaStream_t stream) {
    if (geometry < 0 || geometry >= HQ31_GEMV_GEOMETRIES) throw std::invalid_argument("hq31: geometría desconocida");
    (g16 ? gemv_geometry<16>(geometry) : gemv_geometry<8>(geometry))(input, weights, output, K, N, stream);
}

void launch_dequant_hq31(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    dequant<8>(weights, output, K, N, stream);
}

void launch_dequant_hq31_g16(const uint8_t* weights, half* output, int K, int N, cudaStream_t stream) {
    dequant<16>(weights, output, K, N, stream);
}

void launch_embedding_hq31_g16(const int32_t* indices, const uint8_t* table, half* output,
                               int batch_size, int seq_len, int vocab_size, int dim, cudaStream_t stream) {
    if (dim % hqs::SUPER_BLOCK_SIZE) throw std::invalid_argument("hq31_g16 embedding: dim múltiplo de 256");
    const int tokens = batch_size * seq_len;
    if (tokens <= 0) return;
    dim3 grid(tokens, (dim / 8 + 255) / 256);
    embedding_hq31_kernel<16><<<grid, 256, 0, stream>>>(indices, table, output, vocab_size, dim);
}

void launch_gemv_hq31_g16_indexed(const half* input, const int32_t* indices, const uint8_t* weights, half* output,
                                  size_t expert_stride, int input_stride, int slots, int K, int N,
                                  cudaStream_t stream, const int32_t* slot_map, const uint8_t* cache) {
    constexpr int ROWS = 8;
    if (K % hqs::SUPER_BLOCK_SIZE != 0)
        throw std::invalid_argument("MoE hq31_g16: hacen falta columnas múltiplo de 256");
    const int blocks = slots * ((N + ROWS - 1) / ROWS);
    const auto launch = [&](auto vec, auto nsb) {
        gemv_hq31_indexed_kernel<16, ROWS, decltype(vec)::value, decltype(nsb)::value>
            <<<blocks, ROWS * 32, 0, stream>>>(input, indices, weights, output, expert_stride, input_stride, K, N,
                                               slot_map, cache);
    };
    const auto by_length = [&](auto vec) {
        switch (K / hqs::SUPER_BLOCK_SIZE) {
            case 2: launch(vec, std::integral_constant<int, 2>{}); break;
            case 4: launch(vec, std::integral_constant<int, 4>{}); break;
            case 8: launch(vec, std::integral_constant<int, 8>{}); break;
            default: launch(vec, std::integral_constant<int, 0>{});
        }
    };
    // Each expert reads its input at input + slot * input_stride: the stride counts too.
    if ((reinterpret_cast<uintptr_t>(input) & 15u) == 0 && input_stride % 8 == 0) by_length(std::true_type{});
    else by_length(std::false_type{});
}

} // namespace kernels
} // namespace helios
