// kernels/moe/moe_split.cu
// La capa de expertos en dos pasadas mientras suben los que faltaban (launch_moe_experts_split).
//
// Con reserva e intercambio antes de calcular (expert_cache.hpp), la subida de los que faltan se
// llevaba unos 4 ms de cada token del Qwen4 35B en la 2080 Ti con la tarjeta parada: el enganche subía y
// después se calculaba. Ahora el enganche deja las subidas en un stream aparte y aquí se calculan antes
// los puestos que ya estaban en VRAM; la GPU espera al evento de la subida solo para los demás.
//
// Cada pasada es el mismo GEMV indexado de siempre sobre una parte de los puestos (residentes primero,
// luego los que suben), y cada puesto escribe su fila en el sitio que le toca en ese orden. La suma
// ponderada lee las filas en el orden original de los puestos, así que el resultado es el de una sola
// pasada, bit a bit.

#include "kernels.hpp"

#include <cuda_fp16.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace helios {
namespace kernels {
namespace {

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("MoE en dos pasadas: ") + where + ": " + cudaGetErrorString(error));
}

// Igual que moe_weighted_sum_kernel (moe.cu), pero la fila del puesto k es rows[row_of[k]].
__global__ void moe_weighted_sum_ordered_kernel(const half* __restrict__ rows, const int32_t* __restrict__ row_of,
                                                const float* __restrict__ weights, half* __restrict__ output, int K, int H) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= size_t(H)) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += __half2float(rows[size_t(row_of[k]) * H + column]) * weights[k];
    output[column] = __float2half(sum);
}

// [2 * 256] enteros por tarjeta: los expertos en el orden de las pasadas y la fila de cada puesto.
int32_t* device_order() {
    static std::mutex mutex;
    static std::unordered_map<int, int32_t*> buffers;
    int device = 0;
    check(cudaGetDevice(&device), "mirar la tarjeta");
    std::lock_guard<std::mutex> lock(mutex);
    int32_t*& buffer = buffers[device];
    if (!buffer) check(cudaMalloc(&buffer, 2 * 256 * sizeof(int32_t)), "reservar el orden");
    return buffer;
}

}  // namespace

void launch_moe_experts_split(const half* input, const int32_t* host_indices, const MoeFetchResult& fetched,
                              const float* weights, const void* gate_up, MoeWeights gate_up_format,
                              const void* down, MoeWeights down_format,
                              half* gate_up_scratch, half* hidden_scratch, half* rows_scratch, half* output,
                              int K, int H, int I, int P, cudaStream_t stream, MoeActivation act,
                              const MoeExpertCache& cache, MoeFactors factors) {
    if (K <= 0 || K > 256) throw std::invalid_argument("MoE en dos pasadas: K fuera de rango");
    // order[0..K): los expertos, primero los que estaban; order[K + k]: la fila del puesto k.
    static thread_local int32_t order[2 * 256];
    int resident = 0;
    for (int k = 0; k < K; ++k) {
        if (!fetched.missing[k]) {
            order[K + k] = resident;
            order[resident++] = host_indices[k];
        }
    }
    int at = resident;
    for (int k = 0; k < K; ++k) {
        if (fetched.missing[k]) {
            order[K + k] = at;
            order[at++] = host_indices[k];
        }
    }
    int32_t* device = device_order();
    check(cudaMemcpyAsync(device, order, size_t(2 * K) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "subir el orden");
    const auto pass = [&](int first, int count) {
        if (count <= 0) return;
        moe_indexed_gemv(input, device + first, gate_up, gate_up_format, gate_up_scratch + size_t(first) * 2 * I, 0,
                         count, 2 * I, H, stream, cache.slot_map, cache.gate_up, factors.gate_up);
        launch_moe_gate_up_mul(gate_up_scratch + size_t(first) * 2 * I, hidden_scratch + size_t(first) * P, count, I, P,
                               stream, act);
        moe_indexed_gemv(hidden_scratch + size_t(first) * P, device + first, down, down_format,
                         rows_scratch + size_t(first) * H, P, count, H, P, stream, cache.slot_map, cache.down, factors.down);
    };
    pass(0, resident);
    check(cudaStreamWaitEvent(stream, fetched.ready, 0), "esperar a la subida");
    pass(resident, K - resident);
    constexpr int THREADS = 256;
    moe_weighted_sum_ordered_kernel<<<(H + THREADS - 1) / THREADS, THREADS, 0, stream>>>(rows_scratch, device + K, weights,
                                                                                        output, K, H);
}

}  // namespace kernels
}  // namespace helios
