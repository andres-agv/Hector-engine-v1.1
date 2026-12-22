// src/expert_memory.cpp

#include "expert_memory.hpp"
#include "expert_cache.hpp"
#include "moe_cpu.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace helios {

// ¿La tarjeta lee memoria paginable (un fichero mapeado)? Solo con el driver de Linux.
static bool pageable_memory_readable() {
    int device = 0, pageable = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device);
    }
    (void)cudaGetLastError();
    return pageable != 0;
}

ExpertMemoryNeeds expert_memory_needs(const HnfLoader& loader, uint32_t slots, uint32_t experts,
                                      uint32_t top_k, bool split) {
    ExpertMemoryNeeds needs;
    needs.can_map = pageable_memory_readable();
#ifdef _WIN32
    // Medido en la RTX 5070 Laptop con 6 y 10 GB de RAM libres (2026-12-22): el disco iba un 28 y un 17 %
    // por detrás del mapeo. Solo forzado hasta que gane allí.
    needs.disk_auto = false;
#endif
    needs.can_cpu = !split && moe_cpu::supported();
    needs.mostly_cached = slots * 2 >= experts;
    const char* mapped = getenv("HELIOS_EMBED_MMAP");
    const bool embed_mapped = mapped && *mapped == '1' && needs.can_map;
    uint64_t base = 0, base_largest = 0, full_largest = 0;
    uint64_t ring_gate_up = 0, ring_down = 0;
    std::map<std::string, std::pair<uint64_t, uint64_t>> layer_sizes;   // por capa: gate_up y down
    for (const TensorEntry& tensor : loader.tensors()) {
        if (tensor.block != "text_model" || !loader.tensor_lives_in_host_ram(tensor)) continue;
        if (loader.is_cached_expert(tensor)) {
            needs.full += tensor.size;
            needs.expert_bytes += tensor.size;
            if (tensor.name.find("gate_up") != std::string::npos) ++needs.expert_layers;
            if (moe_cpu::format_named(tensor.dtype) == moe_cpu::Format::None) needs.can_cpu = false;
            full_largest = std::max<uint64_t>(full_largest, tensor.size);
            const bool up = tensor.name.find("gate_up") != std::string::npos;
            auto& sizes = layer_sizes[tensor.name.substr(0, tensor.name.find(".moe."))];
            (up ? sizes.first : sizes.second) = tensor.size;
            if (experts) needs.reserve += tensor.size / experts * (experts - (slots - 1));
            if (experts && slots < experts) {
                uint64_t& ring = tensor.name.find("gate_up") != std::string::npos ? ring_gate_up : ring_down;
                ring = std::max<uint64_t>(ring, tensor.size / experts * (experts - slots));
            }
        } else if (!(HnfLoader::is_ngram_table(tensor) ? needs.can_map || HnfLoader::ngram_table_mode() != HnfLoader::NgramTable::Pinned
                                                       : embed_mapped)) {
            // La tabla de n-gramas va mapeada salvo con HELIOS_PLE_TABLA=anclada; las de embeddings,
            // con HELIOS_EMBED_MMAP.
            base += tensor.size;
            base_largest = std::max<uint64_t>(base_largest, tensor.size);
        }
    }
    needs.base = base + base_largest;
    if (needs.full) {
        needs.full += full_largest;
        needs.reserve += uint64_t(64) << 20;
        needs.ring = ring_gate_up + ring_down + (uint64_t(64) << 20);
    }
    needs.can_reserve = slots > top_k && slots < experts;
    needs.can_ring = slots >= top_k && slots < experts && !loader.file_path().empty();
    if (needs.can_ring && slots > top_k + 1) {
        std::set<std::pair<uint64_t, uint64_t>> sizes;   // cada tamaño lleva su RAM (expert_cache_disk.hpp)
        for (const auto& [name, size] : layer_sizes) sizes.insert(size);
        for (const auto& [up, down] : sizes) {
            needs.disk_min += (split ? 2 : 1) * (up + down) / experts * (experts - slots + 2 + ExpertCache::kDiskSpareFrames);
        }
    }
    return needs;
}

}  // namespace helios
