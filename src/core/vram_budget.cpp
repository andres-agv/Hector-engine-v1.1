#include "vram_budget.hpp"

#include "platform.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace helios {
namespace {

// El LUID de la tarjeta actual, que es como Windows la nombra en sus contadores.
const unsigned char* device_luid() {
    thread_local int cached_device = -1;
    thread_local unsigned char luid[8] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return luid;
    if (device != cached_device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) std::memcpy(luid, prop.luid, sizeof(luid));
        cached_device = device;
    }
    return luid;
}

}  // namespace

uint64_t vram_used_by_other_processes() { return platform::gpu_vram_used_by_others(device_luid()); }

uint64_t free_vram_bytes() {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return 0;
    // Lo que no usa nadie en la tarjeta. CUDA unas veces ve a los demás procesos y otras no:
    // lo menor de las dos cuentas vale en los dos casos.
    const unsigned char* luid = device_luid();
    const uint64_t size = platform::gpu_dedicated_bytes(luid), used = platform::gpu_adapter_dedicated_usage(luid);
    if (!size || !used) return free;
    const uint64_t unused = size > used ? size - used : 0;
    return std::min<uint64_t>(free, unused);
}

uint64_t pinned_ram_budget_bytes() { return platform::gpu_shared_budget_bytes(device_luid()); }

uint64_t process_shared_gpu_bytes() { return platform::gpu_process_shared_usage(device_luid()); }

}  // namespace helios
