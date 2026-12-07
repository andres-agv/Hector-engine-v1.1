// hnf_loader_vision.cpp
// Torre visual de Gemma 4: mapeada del fichero (por defecto) o entera en un bloque
// de VRAM, y la ventana de VRAM a la que sube cada fase cuando va mapeada.

#include "hnf_loader.hpp"
#include "platform.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <vector>

namespace helios {

bool HnfLoader::load_vision_mapped(BlockID id, Engine& engine) {
    const std::string target = block_name(id);
    auto& state = block_states_[id];
    int device = 0;
    int pageable = 0;
    int concurrent = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&concurrent,
                               cudaDevAttrConcurrentManagedAccess,
                               device) != cudaSuccess) {
        last_error_ = "cannot query the device for the visual mmap";
        return false;
    }

    const BlockEntry& block = blocks_[id];
    if (file_path_.empty()) {
        last_error_ = "cannot determine page geometry for visual mmap";
        return false;
    }
    if (block.size == 0 || block.size > std::numeric_limits<size_t>::max()) {
        last_error_ = "visual mmap size overflows this platform";
        return false;
    }
    const platform::Mapping file_mapping = platform::map_file_readonly(
        file_path_, block.offset, static_cast<size_t>(block.size));
    if (!file_mapping) {
        last_error_ = "cannot create file-backed visual mapping";
        return false;
    }
    void* const mapping = file_mapping.base;
    const size_t map_size = file_mapping.size;

    // Page-cache hints concern disk/RAM. CUDA advice concerns where
    // the GPU-visible pages live; do not use ReadMostly because that would
    // deliberately duplicate the whole tower in device memory.
    platform::advise(mapping, map_size, platform::Advice::Sequential);
    platform::advise(mapping, map_size, platform::Advice::WillNeed);
    void* block_data = file_mapping.data;
    const cudaMemLocation host_location{cudaMemLocationTypeHost, 0};
    const cudaMemLocation device_location{cudaMemLocationTypeDevice, device};
    // Without HMM (Windows) the mapping is ordinary host memory: the phase
    // pipeline copies from it as from any buffer, and there is nothing to advise.
    const bool hmm = pageable && concurrent;
    const cudaError_t prefer_status = !hmm ? cudaSuccess : cudaMemAdvise(
        block_data, static_cast<size_t>(block.size),
        cudaMemAdviseSetPreferredLocation, host_location);
    const cudaError_t access_status = hmm && prefer_status == cudaSuccess
        ? cudaMemAdvise(block_data, static_cast<size_t>(block.size),
                        cudaMemAdviseSetAccessedBy, device_location)
        : prefer_status;
    if (prefer_status != cudaSuccess || access_status != cudaSuccess) {
        const cudaError_t failure = prefer_status != cudaSuccess
            ? prefer_status : access_status;
        last_error_ = "cannot apply host-resident CUDA advice to visual mmap: " +
                      std::string(cudaGetErrorString(failure));
        cudaGetLastError();
        platform::unmap(mapping, map_size);
        return false;
    }

    bool owner_registered = false;
    auto rollback = [&]() {
        for (auto it = state.tensor_names.rbegin();
             it != state.tensor_names.rend(); ++it) {
            engine.tensors().remove(*it);
        }
        if (!owner_registered) platform::unmap(mapping, map_size);
        state = BlockState{};
    };
    for (const auto& entry : tensors_) {
        if (entry.block != target) continue;
        const DTypeID dtype = dtype_from_string(entry.dtype);
        size_t numel = 1;
        bool valid_shape = true;
        for (uint32_t dimension : entry.shape) {
            if (dimension == 0 ||
                numel > std::numeric_limits<size_t>::max() / dimension) {
                valid_shape = false;
                break;
            }
            numel *= dimension;
        }
        const size_t expected_size = dtype == DTYPE_INVALID
            ? 0 : dtype_size(dtype, numel);
        const uint64_t relative = entry.offset - block.offset;
        if (!valid_shape || expected_size == 0 ||
            entry.size != expected_size || entry.offset < block.offset ||
            relative > block.size || entry.size > block.size - relative ||
            engine.tensors().exists(entry.name)) {
            last_error_ = "invalid tensor in mapped Gemma 4 vision block: " +
                          entry.name;
            rollback();
            return false;
        }
        TensorInfo info;
        info.ptr = static_cast<uint8_t*>(block_data) + relative;
        info.shape = entry.shape;
        info.dtype = dtype;
        info.size_bytes = static_cast<size_t>(entry.size);
        info.owns_memory = !owner_registered;
        info.file_mapped = true;
        info.allocation_ptr = info.owns_memory ? mapping : nullptr;
        info.allocation_size = info.owns_memory ? map_size : 0;
        engine.tensors().register_tensor(entry.name, std::move(info));
        owner_registered = true;
        state.tensor_names.push_back(entry.name);
        ++state.tensor_count;
    }
    state.loaded = true;
    std::cout << "  [MMAP] vision (" << block.size / (1024 * 1024)
              << (hmm ? " MB, host-preferred sequential HMM)"
                      : " MB, host mapping copied per phase)") << std::endl;
    return true;
}

bool HnfLoader::load_vision_contiguous(BlockID id, Engine& engine) {
    const std::string target = block_name(id);
    auto& state = block_states_[id];
    const BlockEntry& block = blocks_[id];
    void* allocation = nullptr;
    const cudaError_t allocation_status =
        cudaMalloc(&allocation, static_cast<size_t>(block.size));
    if (allocation_status != cudaSuccess) {
        last_error_ = "cudaMalloc failed for contiguous Gemma 4 vision block: " +
                      std::string(cudaGetErrorString(allocation_status));
        return false;
    }

    bool owner_registered = false;
    auto rollback = [&]() {
        for (auto it = state.tensor_names.rbegin();
             it != state.tensor_names.rend(); ++it) {
            engine.tensors().remove(*it);
        }
        if (!owner_registered) cudaFree(allocation);
        state = BlockState{};
    };

    for (const auto& entry : tensors_) {
        if (entry.block != target) continue;
        const DTypeID dtype = dtype_from_string(entry.dtype);
        size_t numel = 1;
        bool valid_shape = true;
        for (uint32_t dimension : entry.shape) {
            if (dimension == 0 ||
                numel > std::numeric_limits<size_t>::max() / dimension) {
                valid_shape = false;
                break;
            }
            numel *= dimension;
        }
        const size_t expected_size = dtype == DTYPE_INVALID
            ? 0 : dtype_size(dtype, numel);
        const uint64_t relative = entry.offset - block.offset;
        if (!valid_shape || expected_size == 0 ||
            entry.size != expected_size || entry.offset < block.offset ||
            relative > block.size || entry.size > block.size - relative ||
            engine.tensors().exists(entry.name)) {
            last_error_ = "invalid tensor in contiguous Gemma 4 vision block: " +
                          entry.name;
            rollback();
            return false;
        }

        std::vector<uint8_t> host(static_cast<size_t>(entry.size));
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(entry.offset));
        file_.read(reinterpret_cast<char*>(host.data()),
                   static_cast<std::streamsize>(host.size()));
        void* destination = static_cast<uint8_t*>(allocation) + relative;
        if (!file_.good() ||
            cudaMemcpy(destination, host.data(), host.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            last_error_ = "failed to copy contiguous Gemma 4 vision tensor: " +
                          entry.name;
            rollback();
            return false;
        }

        TensorInfo info;
        info.ptr = destination;
        info.shape = entry.shape;
        info.dtype = dtype;
        info.size_bytes = static_cast<size_t>(entry.size);
        info.owns_memory = !owner_registered;
        info.allocation_ptr = info.owns_memory ? allocation : nullptr;
        info.allocation_size = info.owns_memory
            ? static_cast<size_t>(block.size) : 0;
        engine.tensors().register_tensor(entry.name, std::move(info));
        owner_registered = true;
        state.tensor_names.push_back(entry.name);
        state.vram_bytes += entry.size;
        ++state.tensor_count;
    }
    state.loaded = true;
    return true;
}

bool HnfLoader::stage_mapped_prefix(BlockID id, Engine& engine,
                                    const std::string& prefix,
                                    cudaStream_t stream) {
    if (id >= HNF_BLOCK_COUNT || !block_states_[id].loaded) {
        last_error_ = "cannot stage an unloaded block";
        return false;
    }
    auto& state = block_states_[id];
    if (!state.staged_tensor_ptrs.empty()) {
        last_error_ = "a mapped staging window is already active";
        return false;
    }
    const std::string target = block_name(id);
    std::vector<const TensorEntry*> selected;
    uint64_t first_offset = std::numeric_limits<uint64_t>::max();
    uint64_t last_offset = 0;
    const TensorEntry* first_entry = nullptr;
    for (const auto& entry : tensors_) {
        if (entry.block != target || entry.name.rfind(prefix, 0) != 0) continue;
        TensorInfo* tensor = engine.tensors().get(entry.name);
        if (!tensor || !tensor->file_mapped || !tensor->ptr) {
            // A normal VRAM block needs no staging at all.
            if (selected.empty()) return true;
            last_error_ = "mapped staging prefix mixes storage types: " + prefix;
            return false;
        }
        selected.push_back(&entry);
        if (entry.offset < first_offset) {
            first_offset = entry.offset;
            first_entry = &entry;
        }
        last_offset = std::max(last_offset, entry.offset + entry.size);
    }
    if (selected.empty()) return true;
    if (!first_entry || last_offset <= first_offset ||
        last_offset - first_offset > std::numeric_limits<size_t>::max()) {
        last_error_ = "invalid mapped staging range for prefix: " + prefix;
        return false;
    }
    const size_t bytes = static_cast<size_t>(last_offset - first_offset);
    if (bytes > state.staging_capacity) {
        if (state.staging_ptr) cudaFree(state.staging_ptr);
        state.staging_ptr = nullptr;
        state.staging_capacity = 0;
        const cudaError_t allocation = cudaMalloc(&state.staging_ptr, bytes);
        if (allocation != cudaSuccess) {
            last_error_ = "cannot allocate visual staging window: " +
                          std::string(cudaGetErrorString(allocation));
            return false;
        }
        state.staging_capacity = bytes;
    }
    TensorInfo* first_tensor = engine.tensors().get(first_entry->name);
    if (!first_tensor) {
        last_error_ = "mapped staging lost its first tensor";
        return false;
    }
    // Names belonging to one visual phase are contiguous in deterministic
    // HNF layout, so hundreds of tiny tensors/clamps become one PCIe copy.
    const cudaError_t copy = cudaMemcpyAsync(
        state.staging_ptr, first_tensor->ptr, bytes,
        cudaMemcpyDefault, stream);
    if (copy != cudaSuccess) {
        last_error_ = "cannot copy visual staging window: " +
                      std::string(cudaGetErrorString(copy));
        cudaGetLastError();
        return false;
    }
    state.staged_tensor_ptrs.reserve(selected.size());
    for (const TensorEntry* entry : selected) {
        TensorInfo* tensor = engine.tensors().get(entry->name);
        state.staged_tensor_ptrs.emplace_back(entry->name, tensor->ptr);
        tensor->ptr = static_cast<uint8_t*>(state.staging_ptr) +
            static_cast<size_t>(entry->offset - first_offset);
    }
    return true;
}

bool HnfLoader::unstage_mapped_prefix(BlockID id, Engine& engine) {
    if (id >= HNF_BLOCK_COUNT) return false;
    auto& state = block_states_[id];
    for (const auto& original : state.staged_tensor_ptrs) {
        TensorInfo* tensor = engine.tensors().get(original.first);
        if (!tensor) {
            last_error_ = "cannot restore staged tensor: " + original.first;
            return false;
        }
        tensor->ptr = original.second;
    }
    state.staged_tensor_ptrs.clear();
    return true;
}

bool HnfLoader::release_mapped_staging(BlockID id, Engine& engine) {
    if (id >= HNF_BLOCK_COUNT) return false;
    auto& state = block_states_[id];
    if (!state.staged_tensor_ptrs.empty() &&
        !unstage_mapped_prefix(id, engine)) {
        return false;
    }
    if (state.staging_ptr) {
        const cudaError_t status = cudaFree(state.staging_ptr);
        if (status != cudaSuccess) {
            last_error_ = "cannot release mapped staging window: " +
                          std::string(cudaGetErrorString(status));
            return false;
        }
    }
    state.staging_ptr = nullptr;
    state.staging_capacity = 0;
    return true;
}

} // namespace helios
