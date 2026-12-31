// kernels/moe/moe_prefill_host.cu
// El plan y el cierre del prefill corto con expertos en la CPU (kernels/moe/moe_prefill_host.hpp).

#include "moe_prefill_host.hpp"

#include <cuda_fp16.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace helios {
namespace kernels {
namespace {

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("MoE prefill en CPU: ") + where + ": " + cudaGetErrorString(error));
}

std::mutex& hosts_mutex() { static std::mutex m; return m; }
std::unordered_map<const int32_t*, MoePrefillHost*>& hosts() {
    static std::unordered_map<const int32_t*, MoePrefillHost*> map;
    return map;
}

__global__ void moe_add_kernel(float* __restrict__ sums, const float* __restrict__ add, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) sums[i] += add[i];
}

}  // namespace

void set_moe_prefill_host(const int32_t* slot_map, MoePrefillHost* host) {
    std::lock_guard<std::mutex> lock(hosts_mutex());
    if (host) hosts()[slot_map] = host;
    else hosts().erase(slot_map);
}

MoePrefillHost* moe_prefill_host(const int32_t* slot_map) {
    std::lock_guard<std::mutex> lock(hosts_mutex());
    const auto it = hosts().find(slot_map);
    return it == hosts().end() ? nullptr : it->second;
}

bool moe_prefill_host_plan(MoePrefillHostRun& run, const MoeExpertCache& cache, const std::vector<int32_t>& slot_of,
                           const std::vector<size_t>& start, const std::vector<int32_t>& tokens,
                           const std::vector<float>& weights, const half* input, int L, int E, int H,
                           MoeWeights gate_up, MoeWeights down) {
    run.host = moe_prefill_host(cache.slot_map);
    if (!run.host || slot_of.size() != size_t(E) || L <= 0 || !run.host->accepts(gate_up, down)) return false;
    const int max_tokens = run.host->max_tokens();
    const size_t picks = tokens.size();   // L · K
    if (max_tokens > 0 ? L > max_tokens : picks >= size_t(MOE_GEMM_MIN_ROWS) * size_t(E)) return false;
    run.gate_up = gate_up;
    run.down = down;
    run.slot_map = cache.slot_map;
    run.on_host.assign(size_t(E), 0);
    run.picks.clear();
    for (int e = 0; e < E; ++e) {
        const int count = int(start[size_t(e) + 1] - start[size_t(e)]);
        if (count == 0 || slot_of[size_t(e)] >= 0) continue;
        run.on_host[size_t(e)] = 1;
        run.picks.push_back({e, &tokens[start[size_t(e)]], &weights[start[size_t(e)]], count});
    }
    if (run.picks.empty()) return false;
    run.input.resize(size_t(L) * H);
    check(cudaMemcpy(run.input.data(), input, run.input.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "bajar la entrada");
    return true;
}

void moe_prefill_host_finish(MoePrefillHostRun& run, float* device_sums, int L, int H, int I, int P, MoeActivation act,
                             cudaStream_t stream) {
    const size_t total = size_t(L) * H;
    run.sums.assign(total, 0.0f);
    // En Windows lo lanzado puede quedarse en una cola hasta que alguien pregunta: que la GPU empiece ya.
    (void)cudaStreamQuery(stream);
    run.host->compute(run.slot_map, run.picks.data(), int(run.picks.size()), run.input.data(), L, H, I, P, run.gate_up,
                      run.down, act, run.sums.data());
    float* add = nullptr;
    check(cudaMallocAsync(&add, total * sizeof(float), stream), "reservar la suma");
    check(cudaMemcpyAsync(add, run.sums.data(), total * sizeof(float), cudaMemcpyHostToDevice, stream), "subir la suma");
    constexpr int THREADS = 256;
    moe_add_kernel<<<unsigned((total + THREADS - 1) / THREADS), THREADS, 0, stream>>>(device_sums, add, total);
    check(cudaFreeAsync(add, stream), "soltar la suma");
}

}  // namespace kernels
}  // namespace helios
