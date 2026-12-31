// kernels/moe/moe_host.cu
// Decode de un MoE repartido entre la GPU y la CPU: los expertos que están en la VRAM los calcula
// la tarjeta y, a la vez, el resto quien lleva la caché (src/experts/expert_cache_cpu.cpp).
//
// La tarjeta deja en RAM anclada la entrada, los ids y los pesos del enrutador; la CPU espera, dice
// cuáles van a la GPU, los lanza y calcula los suyos mientras tanto. La suma de la CPU vuelve por
// RAM anclada y se añade a la salida. Lo anclado solo lo escribe la CPU con el stream parado: cada
// capa empieza esperando a la anterior.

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
    if (error != cudaSuccess) throw std::runtime_error(std::string("MoE en CPU, ") + where + ": " + cudaGetErrorString(error));
}

// input en palabras de 4 bytes; ids y pesos, uno por hilo.
__global__ void moe_host_publish_kernel(const uint32_t* __restrict__ input, const int32_t* __restrict__ indices,
                                        const float* __restrict__ weights, uint32_t* __restrict__ host_input,
                                        int32_t* __restrict__ host_indices, float* __restrict__ host_weights,
                                        int words, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) host_input[i] = input[i];
    if (i < K) {
        host_indices[i] = indices[i];
        host_weights[i] = weights[i];
    }
}

__global__ void moe_host_add_kernel(const float* __restrict__ sums, half* __restrict__ output, int H, bool alone) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    output[h] = __float2half(alone ? sums[h] : __half2float(output[h]) + sums[h]);
}

std::mutex& host_mutex() { static std::mutex m; return m; }
std::unordered_map<const int32_t*, MoeHostCompute*>& hosts() {
    static std::unordered_map<const int32_t*, MoeHostCompute*> map;
    return map;
}

}  // namespace

MoeHostBuffers::MoeHostBuffers(int H, int K) {
    const size_t h = size_t(H), k = size_t(K);
    // Todo son campos de 4 bytes menos la entrada, que va delante y ocupa un número par de FP16.
    const size_t bytes = (h + 1) / 2 * 4 + (h + 4 * k) * 4;
    check(cudaHostAlloc(&base_, bytes, cudaHostAllocMapped), "anclar el intercambio");
    if (cudaMalloc(&device_indices, 2 * k * 4) != cudaSuccess) {
        cudaFreeHost(base_);
        throw std::runtime_error("MoE en CPU: sin memoria de GPU para los ids");
    }
    device_weights = reinterpret_cast<float*>(device_indices + k);
    input = static_cast<uint16_t*>(base_);
    sums = reinterpret_cast<float*>(static_cast<uint8_t*>(base_) + (h + 1) / 2 * 4);
    indices = reinterpret_cast<int32_t*>(sums + h);
    weights = reinterpret_cast<float*>(indices + k);
    gpu_indices = indices + 2 * k;      // ids y pesos seguidos: suben en una copia
    gpu_weights = weights + 2 * k;
}

MoeHostBuffers::~MoeHostBuffers() {
    cudaFree(device_indices);
    cudaFreeHost(base_);
}

void set_moe_host_compute(const int32_t* slot_map, MoeHostCompute* host) {
    std::lock_guard<std::mutex> lock(host_mutex());
    if (host) hosts()[slot_map] = host;
    else hosts().erase(slot_map);
}

MoeHostCompute* moe_host_compute(const int32_t* slot_map) {
    std::lock_guard<std::mutex> lock(host_mutex());
    const auto it = hosts().find(slot_map);
    return it == hosts().end() ? nullptr : it->second;
}

void launch_moe_experts_hybrid(MoeHostCompute& host, const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, MoeWeights gate_up_format, const void* down, MoeWeights down_format,
                               half* gate_up_scratch, half* hidden_scratch, half* rows_scratch, half* output,
                               int K, int H, int I, int P, cudaStream_t stream, MoeActivation act,
                               const MoeExpertCache& cache, MoeFactors factors) {
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capturing), "mirar si se captura");
    if (capturing != cudaStreamCaptureStatusNone) {
        throw std::runtime_error("MoE en CPU: no se puede capturar en un CUDA Graph");
    }
    if (H % 2) throw std::invalid_argument("MoE en CPU: H impar");
    MoeHostBuffers& b = host.buffers(H, K);
    constexpr int THREADS = 256;
    moe_host_publish_kernel<<<(H / 2 + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(input), indices, weights, reinterpret_cast<uint32_t*>(b.input), b.indices, b.weights,
        H / 2, K);
    check(cudaStreamSynchronize(stream), "esperar al enrutador");

    const int on_gpu = host.split(cache.slot_map, b, K);
    if (on_gpu > 0) {
        check(cudaMemcpyAsync(b.device_indices, b.gpu_indices, size_t(K + on_gpu) * 4,
                              cudaMemcpyHostToDevice, stream), "subir los ids");
        MoeExpertCache settled = cache;
        settled.settled = true;
        launch_moe_experts_decode(input, b.device_indices, b.device_weights, gate_up, gate_up_format, down, down_format,
                                  gate_up_scratch, hidden_scratch, rows_scratch, output, on_gpu, H, I, P, stream, act,
                                  &settled, factors);
    }
    if (on_gpu == K) return;
    // En Windows lo lanzado puede quedarse en una cola hasta que alguien pregunta: se pregunta ahora
    // para que la tarjeta trabaje mientras la CPU calcula.
    if (on_gpu > 0) (void)cudaStreamQuery(stream);
    host.compute(cache.slot_map, b, MoeHostShape{H, I, P, gate_up_format, down_format, act});
    moe_host_add_kernel<<<(H + THREADS - 1) / THREADS, THREADS, 0, stream>>>(b.sums, output, H, on_gpu == 0);
}

}  // namespace kernels
}  // namespace helios
