// hnf_loader_blocks.cpp
// Carga y descarga de un bloque entero (texto, visión...) en el motor.

#include "hnf_loader.hpp"
#include "gemma4_vision_validator.hpp"
#include <cstdlib>
#include <iostream>

namespace helios {

// ============================================================================
// BLOCK OPERATIONS
// ============================================================================

bool HnfLoader::load_block(BlockID id, Engine& engine) {
    if (file_path_.empty()) return false;
    if (id >= HNF_BLOCK_COUNT || blocks_[id].size == 0) return false;
    if (block_states_[id].loaded) return true;
    // Con el fichero soltado (release_file), se abre para esta carga y se vuelve a soltar.
    struct Reopened {
        std::ifstream* file = nullptr;
        ~Reopened() { if (file) file->close(); }
    } reopened;
    struct Direct {
        BulkReader& reader;
        ~Direct() { reader.close(); }
    } direct{bulk_};
    // Leyendo directo, el fichero no puede quedarse abierto con caché: ni ahora ni después, que del
    // mismo fichero leen también los expertos.
    if (bulk_.open(file_path_)) {
        release_file();
        reopened.file = &file_;   // por si read_bytes tiene que volver a él
    } else if (!file_.is_open()) {
        file_.clear();
        file_.open(file_path_, std::ios::binary);
        if (!file_.is_open()) return false;
        reopened.file = &file_;
    }

    size_t scratch_budget = 0;
    if (id == BLOCK_VISION && has_gemma4_vision_config_) {
        const Gemma4VisionValidationReport report =
            validate_gemma4_vision_tensors(*this);
        if (!report.ok()) {
            last_error_ = "invalid Gemma 4 vision block: " + report.errors.front();
            std::cerr << "HnfLoader: " << last_error_ << std::endl;
            return false;
        }
        scratch_budget = static_cast<size_t>(report.scratch_upper_bound_bytes);

        const bool mmap_requested = vision_in_ram_requested() && !file_path_.empty();
        if (!mmap_requested) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
            if (status != cudaSuccess || report.weight_bytes > free_bytes) {
                last_error_ = "insufficient VRAM for Gemma 4 vision weights (need " +
                              std::to_string(report.weight_bytes) + ", free " +
                              std::to_string(free_bytes) + ")";
                std::cerr << "HnfLoader: " << last_error_ << std::endl;
                return false;
            }
        }
    }

    if (!load_block_tensors(id, engine)) return false;
    block_states_[id].scratch_budget_bytes = scratch_budget;
    return true;
}

bool HnfLoader::load_block(const std::string& name, Engine& engine) {
    return load_block(block_id_from_name(name), engine);
}

bool HnfLoader::unload_block(BlockID id, Engine& engine) {
    if (id >= HNF_BLOCK_COUNT) return false;
    auto& s = block_states_[id];
    if (!s.loaded) return true;
    if (!unstage_mapped_prefix(id, engine) ||
        !release_mapped_staging(id, engine)) {
        return false;
    }
    // Contiguous blocks place ownership on their first registered tensor, so
    // remove in reverse order and release the backing allocation last.
    for (auto it = s.tensor_names.rbegin(); it != s.tensor_names.rend(); ++it) {
        engine.tensors().remove(*it);
    }
    s = BlockState{};
    return true;
}

bool HnfLoader::unload_block(const std::string& name, Engine& engine) {
    return unload_block(block_id_from_name(name), engine);
}

bool HnfLoader::load_block_tensors(BlockID id, Engine& engine) {
    std::string target = block_name(id);
    auto& state = block_states_[id];
    state = BlockState{};

    // Default path (HELIOS_VISION_MMAP=0 opts out): keep the visual block file-backed.
    // On Linux its addresses are exposed through HMM. Text and KV remain resident in VRAM; the
    // runner copies only one execution phase at a time into a small reusable
    // device window. Host-preferred advice prevents the inactive 321 MiB tower
    // from migrating into VRAM under memory pressure.
    const bool vision_mmap_requested = id == BLOCK_VISION &&
        has_gemma4_vision_config_ && vision_in_ram_requested() &&
        !file_path_.empty();
    if (vision_mmap_requested) return load_vision_mapped(id, engine);

    // Gemma 4 vision contains 448 learned scalar clamps. One cudaMalloc per
    // tensor inflated a 321 MiB block to roughly 452 MiB on the test GPU.
    // Preserve all 659 registry entries as views into one owned allocation.
    if (id == BLOCK_VISION && has_gemma4_vision_config_) return load_vision_contiguous(id, engine);
    
    for (const auto& entry : tensors_) {
        if (entry.block != target) continue;
        if (tensor_filter_ && !tensor_filter_(entry)) continue;
        if (!load_tensor(file_, entry, engine.tensors())) {
            for (const auto& n : state.tensor_names) engine.tensors().remove(n);
            state = BlockState{};
            return false;
        }
        state.tensor_names.push_back(entry.name);
        state.vram_bytes += entry.size;
        state.tensor_count++;
    }
    const char* fuse_qkv = getenv("HELIOS_FUSE_QKV");
    const char* fuse_gate_up = getenv("HELIOS_FUSE_GATE_UP");
    if ((fuse_qkv && fuse_qkv[0] == '1') ||
        (fuse_gate_up && fuse_gate_up[0] == '1')) {
        fuse_qkv_weights(engine, state);
    }
    state.loaded = true;
    return true;
}

} // namespace helios
