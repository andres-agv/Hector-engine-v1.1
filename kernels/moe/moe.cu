// kernels/moe/moe.cu
// ============================================================================
// GEMMA 4 MoE — router por token y expertos
// ============================================================================
//
// El router es definitivo. Con varios tokens los expertos se agrupan en la CPU y
// se lanza un GEMM por experto, así que esa ruta sincroniza y no entra en un CUDA
// Graph. Un solo token va por launch_moe_experts_decode, que sí entra.

#include "kernels.hpp"
#include "moe_prefill_host.hpp"
#include "moe_prefill_stage.hpp"
#include "hqs_v4_gemv.cuh"
#include "hqs_v4_short.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace helios {
namespace kernels {

namespace {

constexpr int MOE_MAX_TOP_K = 32;

// rms(x) * scale * factor en FP32, un bloque por token.
__global__ void moe_router_input_kernel(
    const half* __restrict__ hidden, const half* __restrict__ scale, float* __restrict__ output,
    int H, float eps, float factor
) {
    extern __shared__ float partial[];
    const half* x = hidden + size_t(blockIdx.x) * H;
    float* out = output + size_t(blockIdx.x) * H;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float value = __half2float(x[c]);
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    const float inverse_rms = 1.0f / sqrtf(partial[0] / float(H) + eps);
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        out[c] = __half2float(x[c]) * inverse_rms * __half2float(scale[c]) * factor;
    }
}

// Todo el router va en FP32 con un árbol de suma fijo: el octavo experto puede quedar
// casi empatado con el noveno, y redondear a FP16 elegía distinto según el camino
// del GEMM. Así un token da los mismos ids en decode, en lote y en cualquier GPU.
// Un warp por experto y token, 8 por bloque. Con VEC lee la entrada de 4 en 4 (float4) y los pesos de
// 4 en 4 (8 bytes): antes, un bloque de 128 hilos por experto leyendo de uno en uno tardaba 5,5 µs
// por capa con los 160 expertos de MiniCPM5 (2026-12-10).
template <bool VEC>
__global__ void moe_logits_kernel(
    const float* __restrict__ input, const half* __restrict__ weights,
    float* __restrict__ logits, int L, int E, int H
) {
    const int warp = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= L * E) return;
    const int token = warp / E, expert = warp % E;
    const float* x = input + size_t(token) * H;
    const half* w = weights + size_t(expert) * H;
    float sum = 0.0f;
    if constexpr (VEC) {
        for (int c = lane * 4; c < H; c += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x + c);
            const uint2 raw = *reinterpret_cast<const uint2*>(w + c);
            const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            sum = fmaf(xv.x, w01.x, sum);
            sum = fmaf(xv.y, w01.y, sum);
            sum = fmaf(xv.z, w23.x, sum);
            sum = fmaf(xv.w, w23.y, sum);
        }
    } else {
        for (int c = lane; c < H; c += 32) sum = fmaf(x[c], __half2float(w[c]), sum);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0) logits[size_t(token) * E + expert] = sum;
}

// Un hilo por token: con 128 expertos y top-8 son ~1000 operaciones, y un empate
// se resuelve solo porque se recorre por id ascendente con comparación estricta.
__global__ void moe_route_kernel(
    const float* __restrict__ logits, const half* __restrict__ expert_scale,
    int32_t* __restrict__ indices, float* __restrict__ weights,
    int L, int E, int K
) {
    const int token = blockIdx.x;
    if (token >= L) return;
    const float* row = logits + token * E;

    float top = -INFINITY;
    for (int e = 0; e < E; ++e) top = fmaxf(top, row[e]);
    // Softmax en fp32 como la referencia. Restar el máximo evita desbordar exp.
    float sum = 0.0f;
    float best[MOE_MAX_TOP_K];
    int best_id[MOE_MAX_TOP_K];
    // Con logits NaN ninguna comparación es cierta: los ids deben seguir siendo
    // válidos, porque el decode calcula con ellos direcciones de pesos.
    for (int k = 0; k < K; ++k) { best[k] = -1.0f; best_id[k] = k; }
    for (int e = 0; e < E; ++e) {
        const float value = expf(row[e] - top);
        sum += value;
        if (value > best[K - 1]) {
            int k = K - 1;
            while (k > 0 && value > best[k - 1]) {
                best[k] = best[k - 1];
                best_id[k] = best_id[k - 1];
                --k;
            }
            best[k] = value;
            best_id[k] = e;
        }
    }
    float kept = 0.0f;
    for (int k = 0; k < K; ++k) kept += best[k] / sum;
    for (int k = 0; k < K; ++k) {
        indices[token * K + k] = best_id[k];
        weights[token * K + k] = best[k] / sum / kept * __half2float(expert_scale[best_id[k]]);
    }
}

// Solo inspección: la misma softmax de moe_route_kernel, sin descartar expertos.
__global__ void moe_probabilities_kernel(
    const float* __restrict__ logits, float* __restrict__ probabilities, int L, int E
) {
    const int token = blockIdx.x;
    if (token >= L) return;
    const float* row = logits + token * E;
    float* out = probabilities + token * E;
    float top = -INFINITY;
    for (int e = 0; e < E; ++e) top = fmaxf(top, row[e]);
    float sum = 0.0f;
    for (int e = 0; e < E; ++e) {
        out[e] = expf(row[e] - top);
        sum += out[e];
    }
    for (int e = 0; e < E; ++e) out[e] /= sum;
}

__global__ void moe_gather_rows_kernel(
    const half* __restrict__ input, const int32_t* __restrict__ tokens,
    half* __restrict__ output, int M, int H
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(M) * H) return;
    const int row = int(i / H), column = int(i % H);
    output[i] = input[size_t(tokens[row]) * H + column];
}

// gate_up trae gate en la primera mitad de cada fila y up en la segunda. La salida
// tiene P columnas: las que pasan de I son el relleno de down y van a cero.
__global__ void moe_gate_up_mul_kernel(
    const half* __restrict__ gate_up, half* __restrict__ output, int M, int I, int P, MoeActivation act
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(M) * P) return;
    const int row = int(i / P), column = int(i % P);
    if (column >= I) {
        output[i] = __float2half(0.0f);
        return;
    }
    const float x = __half2float(gate_up[size_t(row) * 2 * I + column]);
    const float up = __half2float(gate_up[size_t(row) * 2 * I + I + column]);
    if (act.kind == 1) {
        output[i] = __float2half(x / (1.0f + expf(-x)) * up);
        return;
    }
    if (act.kind == 2) {
        // Inkling 2: la sigmoide ve la puerta sin recortar; los softcaps acotan el factor lineal y up.
        const float gate = act.gate_cap * tanhf(x / act.gate_cap) / (1.0f + expf(-x));
        output[i] = __float2half(gate * act.up_cap * tanhf(up / act.up_cap));
        return;
    }
    const float x3 = x * x * x;
    const float gelu = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x3)));
    output[i] = __float2half(gelu * up);
}

// Qwen: el enrutador lee la salida de la norma tal cual. Solo se pasa a FP32, que es donde
// trabaja moe_logits_kernel.
__global__ void moe_widen_kernel(const half* __restrict__ input, float* __restrict__ output, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __half2float(input[i]);
}


__global__ void moe_scatter_add_kernel(
    const half* __restrict__ rows, const int32_t* __restrict__ tokens,
    const float* __restrict__ row_weights, float* __restrict__ sums, int M, int H
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(M) * H) return;
    const int row = int(i / H), column = int(i % H);
    sums[size_t(tokens[row]) * H + column] += __half2float(rows[i]) * row_weights[row];
}

// Un GEMV por experto elegido, con la dirección calculada aquí dentro: en un CUDA
// Graph los argumentos quedan fijos, pero `indices` se lee en cada ejecución.
// input_stride 0 da la misma entrada a todos; si no, cada k trae su fila.
__global__ void moe_indexed_gemv_fp16_kernel(
    const half* __restrict__ input, const int32_t* __restrict__ indices,
    const half* __restrict__ weights, half* __restrict__ output,
    size_t expert_stride, int input_stride, int K, int rows, int columns,
    const int32_t* __restrict__ slot_map, const half* __restrict__ cache
) {
    extern __shared__ float partial[];
    const int position = blockIdx.x;
    const int k = position / rows, row = position % rows;
    const half* x = input + size_t(k) * input_stride;
    const int expert = indices[k];
    const half* matrix = weights + size_t(expert) * expert_stride;
    if (slot_map) {
        const int cached = slot_map[expert];
        matrix = cached >= 0 ? cache + size_t(cached) * expert_stride
                             : weights + size_t(-1 - cached) * expert_stride;
    }
    const half* w = matrix + size_t(row) * columns;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x) sum += __half2float(x[c]) * __half2float(w[c]);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[size_t(k) * rows + row] = __float2half(partial[0]);
}

__global__ void moe_weighted_sum_kernel(
    const half* __restrict__ rows, const float* __restrict__ weights,
    half* __restrict__ output, int K, int H
) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= size_t(H)) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += __half2float(rows[size_t(k) * H + column]) * weights[k];
    output[column] = __float2half(sum);
}

__global__ void pad_columns_fp16_kernel(
    const half* __restrict__ input, half* __restrict__ output, int M, int logical, int physical
) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(M) * physical) return;
    const int row = int(i / physical), column = int(i % physical);
    output[i] = column < logical ? input[size_t(row) * logical + column] : __float2half(0.0f);
}

__global__ void moe_narrow_kernel(const float* __restrict__ input, half* __restrict__ output, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __float2half(input[i]);
}

constexpr int MOE_BLOCK = 256;

int blocks_for(size_t count) { return int((count + MOE_BLOCK - 1) / MOE_BLOCK); }

// Scratch de la referencia, pedido y devuelto en el orden del stream: cudaFree esperaría a toda la
// GPU en cada capa.
template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    cudaStream_t stream = nullptr;
    DeviceBuffer(size_t count, cudaStream_t s) : stream(s) {
        if (cudaMallocAsync(&data, count * sizeof(T), stream) != cudaSuccess) {
            throw std::runtime_error("MoE: sin memoria de GPU para el scratch de referencia");
        }
    }
    ~DeviceBuffer() { if (data) cudaFreeAsync(data, stream); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("MoE ") + where + ": " + cudaGetErrorString(error));
    }
}

// Bytes de un experto de [rows, columns]: superbloques de 256 columnas (HQ44, HQ52, hq31_g16) o tramos
// de 32 (NVFP4, MXFP8).
size_t packed_stride(MoeWeights format, int rows, int columns) {
    if (moe_fp4_format(format)) return size_t(rows) * (columns / 32) * moe_fp4_block_bytes(format);
    const size_t block = format == MoeWeights::HQ44      ? size_t(hqs_v4::BLOCK_BYTES)
                         : format == MoeWeights::HQ31G16 ? size_t(120)
                                                         : size_t(hqs::HQ52_BLOCK_SIZE);
    return size_t(rows) * (columns / 256) * block;
}

// HQ44 usa 1x8u4 fijo: el sintonizador lanza y sincroniza, y eso no cabe en un
// grafo. Es el mejor en la 4070 Ti y queda a menos del 2 % en la 2080 Ti.
// HQ52 usa la geometría A del GEMV de siempre (un warp por fila).
void indexed_gemv(const half* input, const int32_t* indices, const void* matrix, MoeWeights format, half* output,
                  int input_stride, int K, int rows, int columns, cudaStream_t stream,
                  const int32_t* slot_map = nullptr, const void* cache = nullptr, const float* factor = nullptr) {
    if (moe_fp4_format(format)) {
        launch_gemv_fp4_indexed(input, indices, matrix, format, output, packed_stride(format, rows, columns), input_stride,
                                K, columns, rows, stream, slot_map, cache, factor);
        return;
    }
    if (format == MoeWeights::HQ31G16) {
        launch_gemv_hq31_g16_indexed(input, indices, static_cast<const uint8_t*>(matrix), output,
                                     packed_stride(format, rows, columns), input_stride, K, columns, rows, stream,
                                     slot_map, static_cast<const uint8_t*>(cache));
        return;
    }
    if (format == MoeWeights::HQ52) {
        if (columns % 256) throw std::invalid_argument("MoE decode: HQ52 exige columnas múltiplo de 256");
        launch_gemv_hq52_indexed(input, indices, static_cast<const uint8_t*>(matrix), output,
                                 packed_stride(format, rows, columns), input_stride, K, columns, rows, stream,
                                 slot_map, static_cast<const uint8_t*>(cache));
        return;
    }
    if (format == MoeWeights::HQ44) {
        if (columns % 256) throw std::invalid_argument("MoE decode: HQ44 exige columnas múltiplo de 256");
        // Cuántos superbloques pide cada warp de golpe: 4 si la fila los tiene. El `down` de los
        // expertos de 512 (Qwen 3.6, MiniCPM5) tiene dos, y con 4 caía al camino de uno en uno:
        // leía al 47 % del ancho de banda (2026-12-10, MiniCPM5 en la 4070 Ti).
        const int superblocks = columns / 256;
        if (hqs_v4::short_rows_fit(input, input_stride, columns, rows)) {
            hqs_v4::launch_gemv2_indexed_short(input, indices, static_cast<const uint8_t*>(matrix), output,
                                               packed_stride(format, rows, columns), input_stride, K, columns, rows,
                                               stream, slot_map, static_cast<const uint8_t*>(cache));
            return;
        }
        const auto launch = [&](auto u) {
            hqs_v4::launch_gemv2_indexed<1, 8, decltype(u)::value>(
                input, indices, static_cast<const uint8_t*>(matrix), output,
                packed_stride(format, rows, columns), input_stride, K, columns, rows, stream,
                slot_map, static_cast<const uint8_t*>(cache));
        };
        if (superblocks >= 4) launch(std::integral_constant<int, 4>{});
        else if (superblocks >= 2) launch(std::integral_constant<int, 2>{});
        else launch(std::integral_constant<int, 1>{});
        return;
    }
    const int threads = 128;
    moe_indexed_gemv_fp16_kernel<<<K * rows, threads, threads * sizeof(float), stream>>>(
        input, indices, static_cast<const half*>(matrix), output, size_t(rows) * columns, input_stride,
        K, rows, columns, slot_map, static_cast<const half*>(cache));
}

// Lo que la caché necesita saber de este token: qué experto se eligió en cada puesto y si
// hubo que leerlo de la RAM.
__global__ void moe_cache_record_kernel(const int32_t* __restrict__ indices, const int32_t* __restrict__ slot_map,
                                        int32_t* __restrict__ record, int K) {
    const int k = threadIdx.x;
    if (k >= K) return;
    const int expert = indices[k];
    record[k] = slot_map[expert] >= 0 ? expert : (expert | MOE_CACHE_MISS);
}

struct FetchHook {
    MoeFetchHook hook = nullptr;
    void* owner = nullptr;
};
std::mutex& fetch_mutex() { static std::mutex m; return m; }
std::unordered_map<const int32_t*, FetchHook>& fetch_hooks() {
    static std::unordered_map<const int32_t*, FetchHook> hooks;
    return hooks;
}

struct ReadyHook {
    MoeReadyHook hook = nullptr;
    void* owner = nullptr;
};
std::unordered_map<const int32_t*, ReadyHook>& ready_hooks() {
    static std::unordered_map<const int32_t*, ReadyHook> hooks;
    return hooks;
}

// Llama al enganche de subidas del mapa, si lo hay.
void moe_ready(const int32_t* slot_map, cudaStream_t stream) {
    ReadyHook found;
    {
        std::lock_guard<std::mutex> lock(fetch_mutex());
        auto it = ready_hooks().find(slot_map);
        if (it == ready_hooks().end()) return;
        found = it->second;
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capturing), "mirar si se captura");
    if (capturing != cudaStreamCaptureStatusNone) {
        throw std::runtime_error("MoE decode: las subidas en segundo plano no se pueden capturar en un CUDA Graph");
    }
    found.hook(found.owner, slot_map, stream);
}

}  // namespace

void moe_indexed_gemv(const half* input, const int32_t* indices, const void* matrix, MoeWeights format, half* output,
                      int input_stride, int K, int rows, int columns, cudaStream_t stream, const int32_t* slot_map,
                      const void* cache, const float* factor) {
    indexed_gemv(input, indices, matrix, format, output, input_stride, K, rows, columns, stream, slot_map, cache, factor);
}

void set_moe_ready_hook(const int32_t* slot_map, MoeReadyHook hook, void* owner) {
    std::lock_guard<std::mutex> lock(fetch_mutex());
    if (hook) ready_hooks()[slot_map] = {hook, owner};
    else ready_hooks().erase(slot_map);
}

void set_moe_fetch_hook(const int32_t* slot_map, MoeFetchHook hook, void* owner) {
    std::lock_guard<std::mutex> lock(fetch_mutex());
    if (hook) fetch_hooks()[slot_map] = {hook, owner};
    else fetch_hooks().erase(slot_map);
}

bool moe_fetch_registered(const int32_t* slot_map) {
    std::lock_guard<std::mutex> lock(fetch_mutex());
    return fetch_hooks().count(slot_map) != 0;
}

bool moe_fetch_any() {
    std::lock_guard<std::mutex> lock(fetch_mutex());
    return !fetch_hooks().empty();
}

bool moe_fetch(const int32_t* slot_map, const int32_t* host_indices, size_t count, MoeFetchResult* result) {
    FetchHook found;
    {
        std::lock_guard<std::mutex> lock(fetch_mutex());
        auto it = fetch_hooks().find(slot_map);
        if (it == fetch_hooks().end()) return false;
        found = it->second;
    }
    found.hook(found.owner, slot_map, host_indices, count, result);
    return true;
}

void launch_moe_router_input(const half* hidden, const half* scale, float* output, int L, int H,
                             float eps, float factor, cudaStream_t stream) {
    if (L <= 0 || H <= 0) throw std::invalid_argument("MoE router: dimensiones inválidas");
    const int threads = 128;
    moe_router_input_kernel<<<L, threads, threads * sizeof(float), stream>>>(hidden, scale, output, H, eps, factor);
}

void launch_moe_logits(const float* input, const half* weights, float* logits, int L, int E, int H,
                       cudaStream_t stream) {
    if (L <= 0 || E <= 0 || H <= 0) throw std::invalid_argument("MoE logits: dimensiones inválidas");
    const int blocks = (L * E + 7) / 8;
    const bool vec = H % 4 == 0 && (reinterpret_cast<uintptr_t>(input) & 15u) == 0 &&
                     (reinterpret_cast<uintptr_t>(weights) & 7u) == 0;
    if (vec) moe_logits_kernel<true><<<blocks, 256, 0, stream>>>(input, weights, logits, L, E, H);
    else moe_logits_kernel<false><<<blocks, 256, 0, stream>>>(input, weights, logits, L, E, H);
}

void launch_moe_route(const float* logits, const half* expert_scale, int32_t* indices, float* weights,
                      int L, int E, int K, cudaStream_t stream) {
    if (L <= 0 || E <= 0 || K <= 0 || K > E || K > MOE_MAX_TOP_K) {
        throw std::invalid_argument("MoE route: dimensiones inválidas");
    }
    if (E <= 256) launch_moe_route_softmax(logits, expert_scale, indices, weights, L, E, K, stream);
    else moe_route_kernel<<<L, 1, 0, stream>>>(logits, expert_scale, indices, weights, L, E, K);
}

void launch_moe_experts_decode(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, MoeWeights gate_up_format, const void* down, MoeWeights down_format,
                               half* gate_up_scratch, half* hidden_scratch, half* rows_scratch, half* output,
                               int K, int H, int I, int P, cudaStream_t stream, MoeActivation act,
                               const MoeExpertCache* cache, MoeFactors factors) {
    if (K <= 0 || H <= 0 || I <= 0 || P < I) throw std::invalid_argument("MoE decode: dimensiones inválidas");
    if (cache) {
        if (K > 256) throw std::invalid_argument("MoE decode: demasiados expertos por token para la caché");
        if (!cache->settled) {
            if (MoeHostCompute* host = moe_host_compute(cache->slot_map)) {
                launch_moe_experts_hybrid(*host, input, indices, weights, gate_up, gate_up_format, down, down_format,
                                          gate_up_scratch, hidden_scratch, rows_scratch, output, K, H, I, P, stream, act,
                                          *cache, factors);
                return;
            }
            moe_ready(cache->slot_map, stream);
        }
        if (!cache->settled && moe_fetch_registered(cache->slot_map)) {
            // Mapeo (o reserva): los que faltan se traen antes de calcular.
            cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
            check(cudaStreamIsCapturing(stream, &capturing), "mirar si se captura");
            if (capturing != cudaStreamCaptureStatusNone) {
                throw std::runtime_error("MoE decode: el modo mapeo no se puede capturar en un CUDA Graph");
            }
            int32_t host_indices[256];
            check(cudaMemcpyAsync(host_indices, indices, size_t(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                  "leer los expertos del token");
            check(cudaStreamSynchronize(stream), "esperar al router");
            MoeFetchResult fetched;
            moe_fetch(cache->slot_map, host_indices, size_t(K), &fetched);
            if (fetched.ready) {
                moe_cache_record_kernel<<<1, K, 0, stream>>>(indices, cache->slot_map, cache->record, K);
                launch_moe_experts_split(input, host_indices, fetched, weights, gate_up, gate_up_format, down, down_format,
                                         gate_up_scratch, hidden_scratch, rows_scratch, output, K, H, I, P, stream, act,
                                         *cache, factors);
                return;
            }
        }
        if (!cache->settled) moe_cache_record_kernel<<<1, K, 0, stream>>>(indices, cache->slot_map, cache->record, K);
        indexed_gemv(input, indices, gate_up, gate_up_format, gate_up_scratch, 0, K, 2 * I, H, stream,
                     cache->slot_map, cache->gate_up, factors.gate_up);
        moe_gate_up_mul_kernel<<<blocks_for(size_t(K) * P), MOE_BLOCK, 0, stream>>>(
            gate_up_scratch, hidden_scratch, K, I, P, act);
        indexed_gemv(hidden_scratch, indices, down, down_format, rows_scratch, P, K, H, P, stream,
                     cache->slot_map, cache->down, factors.down);
        moe_weighted_sum_kernel<<<blocks_for(H), MOE_BLOCK, 0, stream>>>(rows_scratch, weights, output, K, H);
        return;
    }
    indexed_gemv(input, indices, gate_up, gate_up_format, gate_up_scratch, 0, K, 2 * I, H, stream, nullptr, nullptr,
                 factors.gate_up);
    moe_gate_up_mul_kernel<<<blocks_for(size_t(K) * P), MOE_BLOCK, 0, stream>>>(
        gate_up_scratch, hidden_scratch, K, I, P, act);
    indexed_gemv(hidden_scratch, indices, down, down_format, rows_scratch, P, K, H, P, stream, nullptr, nullptr,
                 factors.down);
    moe_weighted_sum_kernel<<<blocks_for(H), MOE_BLOCK, 0, stream>>>(rows_scratch, weights, output, K, H);
}

namespace {

// Cuándo un experto pasa de GEMV a GEMM: MOE_GEMM_MIN_ROWS, en kernels_moe.hpp.

void expert_matmul(const half* input, const void* weights, MoeWeights format, size_t expert, size_t stride,
                   half* dequant, half* output, int M, int K, int N, cudaStream_t stream, float factor = 1.0f) {
    if (moe_fp4_format(format)) {
        if (M <= kFp4FewRows) {
            launch_matmul_fp4_few(input, static_cast<const uint8_t*>(weights) + expert * stride, format, output, M, K, N,
                                  factor, stream);
            return;
        }
        // Descomprimidos sin el factor (exacto en FP16); el factor va en FP32 dentro del GEMM.
        launch_dequant_fp4(static_cast<const uint8_t*>(weights) + expert * stride, format, dequant, N, K, stream);
        launch_matmul_fp16_cublas_scaled(input, dequant, output, M, K, N, factor, stream);
        return;
    }
    if (format != MoeWeights::FP16) {
        const uint8_t* matrix = static_cast<const uint8_t*>(weights) + expert * stride;
        const bool hq44 = format == MoeWeights::HQ44, hq31 = format == MoeWeights::HQ31G16;
        if (M < MOE_GEMM_MIN_ROWS) {
            if (hq44) launch_matmul_hq44(input, matrix, output, M, K, N, stream);
            else if (hq31) launch_matmul_hq31_g16(input, matrix, output, M, K, N, stream);
            else launch_matmul_hq52(input, matrix, output, M, K, N, stream);
            return;
        }
        if (hq44) launch_dequant_hq44(matrix, dequant, K, N, stream);
        else if (hq31) launch_dequant_hq31_g16(matrix, dequant, K, N, stream);
        else launch_dequant_hq52(matrix, dequant, K, N, stream);
        launch_matmul_fp16_cublas(input, dequant, output, M, K, N, stream);
    } else {
        launch_matmul_fp16_cublas(input, static_cast<const half*>(weights) + expert * stride, output,
                                  M, K, N, stream);
    }
}

}  // namespace

void launch_moe_probabilities(const float* logits, float* probabilities, int L, int E, cudaStream_t stream) {
    if (L <= 0 || E <= 0) throw std::invalid_argument("MoE probabilidades: dimensiones inválidas");
    moe_probabilities_kernel<<<L, 1, 0, stream>>>(logits, probabilities, L, E);
}

void launch_moe_gate_up_mul(const half* gate_up, half* output, int M, int I, int P, cudaStream_t stream, MoeActivation act) {
    if (M <= 0 || I <= 0 || P < I) throw std::invalid_argument("MoE gate_up: dimensiones inválidas");
    moe_gate_up_mul_kernel<<<blocks_for(size_t(M) * P), MOE_BLOCK, 0, stream>>>(gate_up, output, M, I, P, act);
}

void launch_moe_widen(const half* input, float* output, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    moe_widen_kernel<<<blocks_for(count), MOE_BLOCK, 0, stream>>>(input, output, count);
}

void launch_pad_columns_fp16(const half* input, half* output, int M, int logical, int physical,
                             cudaStream_t stream) {
    if (M <= 0 || logical <= 0 || physical < logical) {
        throw std::invalid_argument("pad_columns: dimensiones inválidas");
    }
    pad_columns_fp16_kernel<<<blocks_for(size_t(M) * physical), MOE_BLOCK, 0, stream>>>(
        input, output, M, logical, physical);
}

void run_moe_experts_reference(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, MoeWeights gate_up_format, const void* down, MoeWeights down_format,
                               half* output, int L, int E, int K, int H, int I, int P, cudaStream_t stream,
                               MoeActivation act, const MoeExpertCache* cache, MoeFactors factors) {
    if (L <= 0 || E <= 0 || K <= 0 || H <= 0 || I <= 0 || P < I) {
        throw std::invalid_argument("MoE expertos: dimensiones inválidas");
    }
    check(cudaStreamSynchronize(stream), "esperar al router");
    std::vector<int32_t> host_indices(size_t(L) * K);
    std::vector<float> host_weights(size_t(L) * K);
    check(cudaMemcpy(host_indices.data(), indices, host_indices.size() * sizeof(int32_t),
                     cudaMemcpyDeviceToHost), "leer índices");
    check(cudaMemcpy(host_weights.data(), weights, host_weights.size() * sizeof(float),
                     cudaMemcpyDeviceToHost), "leer pesos");

    // Con caché: los que están en VRAM se leen de allí, y los demás de su copia en RAM, una
    // vez por tanda. La tanda no mueve la caché: casi todos los expertos salen elegidos.
    std::vector<int32_t> slot_of;
    if (cache) {
        // Modo mapeo: los que faltan en esta tanda se traen al anillo y el mapa se apunta a él.
        moe_fetch(cache->slot_map, host_indices.data(), host_indices.size());
        slot_of.resize(size_t(E));
        check(cudaMemcpy(slot_of.data(), cache->slot_map, slot_of.size() * sizeof(int32_t),
                         cudaMemcpyDeviceToHost), "leer el mapa de la caché");
    }
    // Los factores de cada experto (NVFP4), en la CPU: van como alpha de cada GEMM.
    std::vector<float> gate_up_factor(size_t(E), 1.0f), down_factor(size_t(E), 1.0f);
    if (factors.gate_up) {
        check(cudaMemcpy(gate_up_factor.data(), factors.gate_up, size_t(E) * sizeof(float), cudaMemcpyDeviceToHost),
              "leer los factores");
    }
    if (factors.down) {
        check(cudaMemcpy(down_factor.data(), factors.down, size_t(E) * sizeof(float), cudaMemcpyDeviceToHost),
              "leer los factores");
    }
    // Los tokens y pesos de todos los expertos, agrupados por experto en un solo vector (`start[e]`
    // marca dónde empieza cada uno) y subidos de una vez: cada experto lee su tramo y ninguno pisa el
    // del anterior, así que no hay que esperar a la GPU entre expertos.
    const size_t picks = size_t(L) * K;
    std::vector<size_t> start(size_t(E) + 1, 0);
    for (size_t i = 0; i < picks; ++i) {
        const int32_t expert = host_indices[i];
        if (expert < 0 || expert >= E) throw std::runtime_error("MoE expertos: índice fuera de rango");
        ++start[size_t(expert) + 1];
    }
    for (int e = 0; e < E; ++e) start[size_t(e) + 1] += start[size_t(e)];
    std::vector<int32_t> tokens(picks);
    std::vector<float> token_weights(picks);
    std::vector<size_t> fill(start.begin(), start.end() - 1);
    for (int token = 0; token < L; ++token) {
        for (int k = 0; k < K; ++k) {
            const size_t i = size_t(token) * K + k;
            const size_t at = fill[size_t(host_indices[i])]++;
            tokens[at] = token;
            token_weights[at] = host_weights[i];
        }
    }

    const size_t max_rows = size_t(L);
    DeviceBuffer<float> sums(size_t(L) * H, stream);
    DeviceBuffer<half> gathered(max_rows * H, stream), gate_up_out(max_rows * 2 * I, stream), hidden(max_rows * P, stream),
        rows(max_rows * H, stream);
    DeviceBuffer<half> dequant(std::max(size_t(2) * I * H, size_t(H) * P), stream);
    DeviceBuffer<int32_t> device_tokens(picks, stream);
    DeviceBuffer<float> device_weights(picks, stream);
    check(cudaMemsetAsync(sums.data, 0, size_t(L) * H * sizeof(float), stream), "limpiar suma");
    check(cudaMemcpyAsync(device_tokens.data, tokens.data(), picks * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
          "subir tokens");
    check(cudaMemcpyAsync(device_weights.data, token_weights.data(), picks * sizeof(float), cudaMemcpyHostToDevice,
                          stream), "subir pesos");

    // Unidades de cada puntero: bytes en los formatos por bloques, elementos en FP16.
    MoePrefillHostRun host;   // prefill corto: los que no están en VRAM, en la CPU (moe_prefill_host.cu)
    const bool on_host = cache && moe_prefill_host_plan(host, *cache, slot_of, start, tokens, token_weights, input, L, E, H,
                                                         gate_up_format, down_format);
    const size_t gate_up_stride = gate_up_format == MoeWeights::FP16 ? size_t(2) * I * H
                                                                     : packed_stride(gate_up_format, 2 * I, H);
    const size_t down_stride = down_format == MoeWeights::FP16 ? size_t(H) * P : packed_stride(down_format, H, P);
    MoePrefillStage stage(cache, slot_of, start, on_host ? &host.on_host : nullptr, gate_up, gate_up_format,
                          gate_up_stride, down, down_format, down_stride, stream);   // los de RAM, por un búfer de VRAM
    for (int expert = 0; expert < E; ++expert) {
        const int M = int(start[size_t(expert) + 1] - start[size_t(expert)]);
        if (M == 0 || (on_host && host.on_host[size_t(expert)])) continue;
        const int32_t* expert_tokens = device_tokens.data + start[size_t(expert)];
        const float* expert_weights = device_weights.data + start[size_t(expert)];
        const size_t count = size_t(M) * H, inner = size_t(M) * P;
        moe_gather_rows_kernel<<<blocks_for(count), MOE_BLOCK, 0, stream>>>(
            input, expert_tokens, gathered.data, M, H);
        // Con caché, el mapa trae el hueco de VRAM o, en negativo, el sitio en la copia de RAM.
        const bool cached = cache && slot_of[size_t(expert)] >= 0;
        size_t place = !cache ? size_t(expert)
                     : cached ? size_t(slot_of[size_t(expert)]) : size_t(-1 - slot_of[size_t(expert)]);
        const auto from = stage.take(expert, cached ? cache->gate_up : gate_up, cached ? cache->down : down, place);
        expert_matmul(gathered.data, from.gate_up, gate_up_format, place, gate_up_stride, dequant.data,
                      gate_up_out.data, M, H, 2 * I, stream, gate_up_factor[size_t(expert)]);
        moe_gate_up_mul_kernel<<<blocks_for(inner), MOE_BLOCK, 0, stream>>>(gate_up_out.data, hidden.data, M, I, P,
                                                                            act);
        expert_matmul(hidden.data, from.down, down_format, place, down_stride, dequant.data, rows.data,
                      M, P, H, stream, down_factor[size_t(expert)]);
        moe_scatter_add_kernel<<<blocks_for(count), MOE_BLOCK, 0, stream>>>(
            rows.data, expert_tokens, expert_weights, sums.data, M, H);
        stage.done();
    }
    if (on_host) moe_prefill_host_finish(host, sums.data, L, H, I, P, act, stream);
    const size_t total = size_t(L) * H;
    moe_narrow_kernel<<<blocks_for(total), MOE_BLOCK, 0, stream>>>(sums.data, output, total);
    // Una espera por capa, no por experto: la caché de expertos sube a sus huecos desde otro stream y
    // no debe pisar uno que esta capa aún lee.
    check(cudaStreamSynchronize(stream), "esperar al resultado");
}

}  // namespace kernels
}  // namespace helios
