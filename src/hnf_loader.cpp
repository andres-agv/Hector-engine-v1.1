// hnf_loader.cpp
// ============================================================================
// HNF v9.1 LOADER - Implementation (REFACTORED)
// ============================================================================
// CHANGES:
//   - Single apply_text_config_bin(cfg, target) — no duplication
//   - JSON parser processes ALL block configs (text, vision, cortex, code)
//   - Uses block_id_from_name() consistently in load_tensor()
//   - Removed apply_cortex_config_bin/apply_code_config_bin wrappers

#include "hnf_loader.hpp"
#include "gemma4_vision_validator.hpp"
#include "hnf10.hpp"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <map>
#include <cmath>
#include <limits>
#include "platform.hpp"

namespace helios {

namespace detail {

namespace {

bool ends_with(const std::string& value, const char* suffix) {
    const size_t suffix_size = std::strlen(suffix);
    return value.size() >= suffix_size &&
           value.compare(value.size() - suffix_size, suffix_size, suffix) == 0;
}

} // namespace

bool embedding_is_lookup_only(
    const TensorEntry& entry,
    const std::vector<TensorEntry>& manifest) {
    if (!ends_with(entry.name, "token_embedding.weight")) {
        return false;
    }

    // PLE is always a lookup table; it never participates in the output GEMV.
    if (entry.name.find(".ple.") != std::string::npos) {
        return true;
    }

    // The main table is lookup-only only while a distinct output projection
    // exists in the same HNF block. Without it, GraphBuilder deliberately
    // reuses the embedding as lm_head and the full tensor must stay in VRAM.
    return std::any_of(manifest.begin(), manifest.end(), [&](const TensorEntry& tensor) {
        return tensor.block == entry.block && ends_with(tensor.name, "lm_head.weight");
    });
}

} // namespace detail

// ============================================================================
// CONSTRUCTOR / DESTRUCTOR
// ============================================================================

HnfLoader::HnfLoader() {
    memset(blocks_, 0, sizeof(blocks_));
}

HnfLoader::~HnfLoader() { close(); }

// ============================================================================
// FILE OPERATIONS
// ============================================================================

bool HnfLoader::open(const std::string& path) {
    close();
    config_.params.clear();
    block_configs_.clear();
    gemma4_config_ = Gemma4Config{};
    has_gemma4_config_ = false;
    gemma4_vision_config_ = Gemma4VisionConfig{};
    has_gemma4_vision_config_ = false;
    last_error_.clear();
    file_.open(path, std::ios::binary);
    if (!file_.is_open()) { std::cerr << "HnfLoader: Cannot open: " << path << std::endl; return false; }
    file_path_ = path;
    format_major_ = 0;
    chat_template_.clear();

    if (hnf10::is_hnf10(file_)) {
        if (!open_hnf10(file_)) {
            std::cerr << "HnfLoader: " << last_error_ << std::endl;
            close();
            return false;
        }
        load_tokenizer();
        return true;
    }
    last_error_ = "no es un HNFv10: un HNFv9 se pasa con `hnf10 migrate` (Hector-convert-v10)";
    std::cerr << "HnfLoader: " << last_error_ << std::endl;
    close();
    return false;
}

bool HnfLoader::open_hnf10(std::ifstream& f) {
    hnf10::Contents contents;
    if (!hnf10::read(f, contents, last_error_)) return false;
    file_size_ = contents.file_size;
    for (uint32_t i = 0; i < HNF_BLOCK_COUNT; ++i) { blocks_[i] = BlockEntry{i, i, 0, 0, 0}; block_vram_[i] = 0; block_working_[i] = 0; block_weight_[i] = 0; }
    const hnf10::Component* text = nullptr;
    std::map<uint32_t, std::string> block_of;   // id de componente -> nombre de bloque de sus tensores
    for (const auto& c : contents.components) {
        uint32_t block = HNF_BLOCK_COUNT;
        switch (c.kind) {
            case hnf10::TEXT: block = BLOCK_TEXT_MODEL; text = &c; block_of[c.id] = "text_model"; break;
            case hnf10::VISION: block = BLOCK_VISION; block_of[c.id] = "vision"; break;
            case hnf10::DIFFUSION: block = BLOCK_DIFFUSION; block_of[c.id] = "diffusion"; break;
            case hnf10::AUTOENCODER: block = BLOCK_AUTOENCODER; block_of[c.id] = "autoencoder"; break;
            case hnf10::TOKENIZER: block = BLOCK_TOKENIZER; break;
            case hnf10::CONFIG: block = BLOCK_EXEC_HINTS_BIN; break;
            case hnf10::TEMPLATE: {
                chat_template_.resize(c.size);
                f.clear();
                f.seekg(std::streamoff(c.offset));
                f.read(chat_template_.data(), std::streamsize(c.size));
                if (!f.good()) { last_error_ = "no leo la plantilla de chat del HNFv10"; return false; }
                continue;
            }
            default:
                if (c.required) { last_error_ = "HNFv10: el motor aún no carga componentes de tipo " + std::to_string(c.kind) + " (" + c.name + ")"; return false; }
                continue;
        }
        if (blocks_[block].size != 0) { last_error_ = "HNFv10: dos componentes del mismo tipo: " + c.name; return false; }
        blocks_[block] = BlockEntry{block, block, c.offset, c.size, 0};
        block_vram_[block] = c.weight_bytes + c.working_bytes;
        block_working_[block] = c.working_bytes;
        block_weight_[block] = c.weight_bytes;
    }
    // Puede no haber texto: un HNF solo de visión acompaña a otro de texto (--multimodal).
    (void)text;
    tensors_.clear();
    for (const auto& t : contents.tensors) {
        const auto owner = block_of.find(t.component);
        if (owner == block_of.end()) { last_error_ = "HNFv10: tensor de un componente sin pesos: " + t.name; return false; }
        TensorEntry entry;
        entry.name = t.name;
        entry.dtype = t.dtype;
        entry.block = owner->second;
        entry.shape = t.shape;
        entry.offset = t.offset;
        entry.size = t.size;
        tensors_.push_back(std::move(entry));
    }
    if (!read_execution_hints(f)) return false;
    // Propiedades de la configuración: solo campos que el binario no trae (una autoridad).
    for (const auto& p : contents.properties) {
        ConfigValue value;
        switch (p.type) {
            case 1: value = p.boolean; break;
            case 2: value = p.integer; break;
            case 3: value = p.real; break;
            case 4: value = p.text; break;
            default: continue;
        }
        if (config_.has(p.key)) { last_error_ = "HNFv10: " + p.key + " está a la vez en la configuración binaria y en propiedades"; return false; }
        config_.set(p.key, value);
        block_configs_[BLOCK_TEXT_MODEL].set(p.key, value);
    }
    format_major_ = 10;
    return true;
}

void HnfLoader::close() { if (file_.is_open()) file_.close(); file_path_.clear(); }

// ============================================================================
// TOKENIZER
// ============================================================================

void HnfLoader::load_tokenizer() {
    htf_loaded_ = false; htf_data_.clear(); tokenizers_.clear();
    const BlockEntry& block = blocks_[BLOCK_TOKENIZER];
    if (block.size == 0 || !file_.is_open()) return;
    
    htf_data_.resize(block.size);
    file_.seekg(block.offset);
    file_.read(reinterpret_cast<char*>(htf_data_.data()), block.size);
    if (!file_.good()) { htf_data_.clear(); return; }
    
    htf_loaded_ = true;
    // Trigger lazy-load of text tokenizer
    tokenizer("text");
}

HTFTokenizer* HnfLoader::tokenizer(const std::string& domain) {
    if (!htf_loaded_ || htf_data_.empty()) return nullptr;
    auto it = tokenizers_.find(domain);
    if (it != tokenizers_.end()) return &it->second;
    HTFTokenizer tok;
    if (tok.load(htf_data_.data(), htf_data_.size(), domain)) {
        tokenizers_[domain] = std::move(tok);
        return &tokenizers_[domain];
    }
    return nullptr;
}

const HTFTokenizer* HnfLoader::tokenizer(const std::string& domain) const {
    if (!htf_loaded_ || htf_data_.empty()) return nullptr;
    auto it = tokenizers_.find(domain);
    if (it != tokenizers_.end()) return &it->second;
    HTFTokenizer tok;
    if (tok.load(htf_data_.data(), htf_data_.size(), domain)) {
        tokenizers_[domain] = std::move(tok);
        return &tokenizers_[domain];
    }
    return nullptr;
}

bool HnfLoader::has_tokenizer(const std::string& domain) const {
    if (!htf_loaded_) return false;
    if (tokenizers_.count(domain)) return true;
    return tokenizer(domain) != nullptr;
}

std::vector<std::string> HnfLoader::tokenizer_domains() const {
    std::vector<std::string> domains;
    if (!htf_loaded_ || htf_data_.size() < 32) return domains;
    uint8_t num = htf_data_[8];
    size_t offset = 32;
    for (int i = 0; i < num && offset + 32 <= htf_data_.size(); i++, offset += 32) {
        switch (htf_data_[offset]) {
            case 0x00: domains.push_back("text"); break;
            case 0x01: domains.push_back("vision"); break;
            case 0x02: domains.push_back("audio"); break;
            case 0x03: domains.push_back("code"); break;
            case 0x04: domains.push_back("cortex"); break;
            default: domains.push_back("unknown"); break;
        }
    }
    return domains;
}

// ============================================================================
// BLOCK ID CONVERSION
// ============================================================================

BlockID HnfLoader::block_id_from_name(const std::string& name) const {
    if (name == "text_model") return BLOCK_TEXT_MODEL;
    if (name == "vision") return BLOCK_VISION;
    if (name == "audio") return BLOCK_AUDIO;
    if (name == "video") return BLOCK_VIDEO;
    if (name == "spatial_3d") return BLOCK_SPATIAL_3D;
    if (name == "diffusion") return BLOCK_DIFFUSION;
    if (name == "autoencoder") return BLOCK_AUTOENCODER;
    if (name == "cortex") return BLOCK_CORTEX;
    if (name == "code_exec") return BLOCK_CODE_EXEC;
    if (name == "tokenizer") return BLOCK_TOKENIZER;
    if (name == "execution_hints") return BLOCK_EXEC_HINTS;
    if (name == "exec_hints_bin") return BLOCK_EXEC_HINTS_BIN;
    if (name == "tools") return BLOCK_TOOLS;
    if (name == "expert_router") return BLOCK_EXPERT_ROUTER;
    return BLOCK_RESERVED_1;
}

// ============================================================================
// BLOCK OPERATIONS
// ============================================================================

bool HnfLoader::load_block(BlockID id, Engine& engine) {
    if (!file_.is_open()) return false;
    if (id >= HNF_BLOCK_COUNT || blocks_[id].size == 0) return false;
    if (block_states_[id].loaded) return true;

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

bool embeddings_in_ram_requested() {
    const char* value = std::getenv("HELIOS_EMBED_IN_RAM");
    return !value || value[0] != '0';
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

bool HnfLoader::is_block_loaded(BlockID id) const { return id < HNF_BLOCK_COUNT && block_states_[id].loaded; }
size_t HnfLoader::block_vram_usage(BlockID id) const { return id < HNF_BLOCK_COUNT ? block_states_[id].vram_bytes : 0; }
size_t HnfLoader::block_tensor_count(BlockID id) const { return id < HNF_BLOCK_COUNT ? block_states_[id].tensor_count : 0; }

std::vector<const TensorEntry*> HnfLoader::tensors_for_block(BlockID id) const {
    std::vector<const TensorEntry*> r;
    std::string target = block_name(id);
    for (const auto& t : tensors_) if (t.block == target) r.push_back(&t);
    return r;
}

std::vector<const TensorEntry*> HnfLoader::tensors_for_block(const std::string& name) const {
    return tensors_for_block(block_id_from_name(name));
}

bool HnfLoader::read_tensor_data(const TensorEntry& entry, void* output,
                                 size_t bytes) const {
    if (!output || bytes != entry.size || file_path_.empty()) return false;
    std::ifstream input(file_path_, std::ios::binary);
    if (!input.is_open()) return false;
    input.seekg(static_cast<std::streamoff>(entry.offset));
    input.read(static_cast<char*>(output), static_cast<std::streamsize>(bytes));
    return input.good();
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
    if (vision_mmap_requested) {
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

    // Gemma 4 vision contains 448 learned scalar clamps. One cudaMalloc per
    // tensor inflated a 321 MiB block to roughly 452 MiB on the test GPU.
    // Preserve all 659 registry entries as views into one owned allocation.
    if (id == BLOCK_VISION && has_gemma4_vision_config_) {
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

// Concatena varios tensores por la dimension de salida en uno solo.
//
// Funciona a nivel de bytes porque los formatos compactos son row-major con los
// bloques a lo largo de K: cada fila de salida ocupa K/256 bloques
// consecutivos, asi que pegar las filas de unos detras de otros da exactamente
// el tensor [sum(N), K] que espera el kernel. Devuelve false sin tocar nada si
// las formas no encajan.
bool HnfLoader::concat_tensors(Engine& engine, BlockState& state,
                               const std::vector<std::string>& partes,
                               const std::string& destino) {
    auto& reg = engine.tensors();
    std::vector<const TensorInfo*> t;
    size_t bytes = 0;
    uint32_t filas = 0;
    for (const auto& n : partes) {
        const TensorInfo* p = reg.get(n);
        if (!p || p->shape.size() != 2 || p->host_mapped || p->file_mapped) return false;
        if (!t.empty() && (p->dtype != t[0]->dtype || p->shape[1] != t[0]->shape[1])) return false;
        t.push_back(p);
        bytes += p->size_bytes;
        filas += p->shape[0];
    }
    if (t.empty()) return false;

    void* fused = nullptr;
    if (cudaMalloc(&fused, bytes) != cudaSuccess) {
        std::cerr << "HnfLoader: sin VRAM para fusionar " << destino
                  << "; se sigue sin fusionar" << std::endl;
        return false;
    }
    uint8_t* dst = static_cast<uint8_t*>(fused);
    for (const auto* p : t) {
        if (cudaMemcpy(dst, p->ptr, p->size_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(fused);
            return false;
        }
        dst += p->size_bytes;
    }

    TensorInfo info;
    info.ptr = fused;
    info.shape = {filas, t[0]->shape[1]};
    info.dtype = t[0]->dtype;
    info.size_bytes = bytes;
    info.owns_memory = true;
    info.allocation_ptr = fused;
    reg.register_tensor(destino, info);
    state.tensor_names.push_back(destino);

    // Los originales ya no los mira nadie: el grafo elige la ruta fusionada en
    // cuanto existe el tensor destino.
    for (const auto& n : partes) {
        reg.remove(n);
        auto& v = state.tensor_names;
        v.erase(std::remove(v.begin(), v.end(), n), v.end());
    }
    return true;
}

// Concatena q/k/v y gate/up de cada capa en tensores fusionados.
//
// El grafo YA sabe usarlo (arch.has_fused_qkv -> un matmul + SPLIT_QKV, que en
// decode es zero-copy). Lo unico que faltaba era producir el tensor.
//
// Se puede concatenar a nivel de bytes porque los formatos compactos son
// row-major con bloques a lo largo de K: cada fila de salida ocupa K/256
// bloques consecutivos, asi que pegar las filas de k y v detras de las de q da
// exactamente el tensor [Nq+Nk+Nv, K] que espera el kernel.
//
// Motivo: k y v son matrices pequenas (N=1024) que no llegan a llenar la GPU y
// se quedan limitadas por ocupacion. Medido en aislamiento sobre HQ4.1:
// 3 matmuls 38,63 us frente a 33,04 us fusionados, un -14,5%.
// ============================================================================
// LOADING (legacy all-at-once)
// ============================================================================

bool HnfLoader::load(const std::string& path, Engine& engine) {
    close();
    file_path_ = path;
    config_.params.clear();
    block_configs_.clear();
    gemma4_config_ = Gemma4Config{};
    has_gemma4_config_ = false;
    gemma4_vision_config_ = Gemma4VisionConfig{};
    has_gemma4_vision_config_ = false;
    last_error_.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) { file_path_.clear(); return false; }
    if (!hnf10::is_hnf10(f)) {
        last_error_ = "no es un HNFv10: un HNFv9 se pasa con `hnf10 migrate` (Hector-convert-v10)";
        file_path_.clear();
        return false;
    }
    if (!open_hnf10(f)) { file_path_.clear(); return false; }
    if (has_gemma4_vision_config_) {
        const Gemma4VisionValidationReport report =
            validate_gemma4_vision_tensors(*this);
        if (!report.ok()) {
            last_error_ = "invalid Gemma 4 vision block: " + report.errors.front();
            file_path_.clear();
            return false;
        }
    }
    return load_tensors(f, engine);
}

void HnfLoader::fuse_qkv_weights(Engine& engine, BlockState& state) {
    if (has_gemma4_config()) {
        fuse_gemma4_weights(engine, state);
        return;
    }

    const char* qkv_env = getenv("HELIOS_FUSE_QKV");
    const char* gate_up_env = getenv("HELIOS_FUSE_GATE_UP");
    const bool fuse_qkv = qkv_env && qkv_env[0] == '1';
    // Compatibilidad: antes HELIOS_FUSE_QKV fusionaba tambien gate/up. Un
    // HELIOS_FUSE_GATE_UP explicito permite medir y controlar ambas rutas por
    // separado sin cambiar los comandos de benchmark ya documentados.
    const bool fuse_gate_up = gate_up_env
        ? gate_up_env[0] == '1'
        : fuse_qkv;

    uint32_t qkv_fusionadas = 0;
    uint32_t gate_up_fusionadas = 0;
    for (uint32_t layer = 0;; ++layer) {
        const std::string b = "text.layer" + std::to_string(layer) + ".";
        if (!engine.tensors().exists(b + "attn.q_proj.weight") &&
            !engine.tensors().exists(b + "mlp.gate.weight")) break;

        // El orden importa: SPLIT_QKV espera q|k|v y add_split_half gate|up.
        if (fuse_qkv &&
            concat_tensors(engine, state,
                           {b + "attn.q_proj.weight", b + "attn.k_proj.weight",
                            b + "attn.v_proj.weight"}, b + "attn.qkv_proj.weight")) {
            qkv_fusionadas++;
        }
        if (fuse_gate_up &&
            concat_tensors(engine, state,
                           {b + "mlp.gate.weight", b + "mlp.up.weight"},
                           b + "mlp.gate_up.weight")) {
            gate_up_fusionadas++;
        }
    }
    if (qkv_fusionadas || gate_up_fusionadas) {
        std::cout << "  [FUSE] q/k/v=" << qkv_fusionadas
                  << " capas, gate/up=" << gate_up_fusionadas
                  << " capas" << std::endl;
    }
}


// Gemma 4: el grafo mira por capa si existe el tensor fusionado y, si existe, hace
// un solo GEMV y lee q/k/v (o gate/up) como trozos de su salida.
//
// - Las capas con KV compartido solo proyectan q: no se fusionan, o el GEMV
//   calcularia k y v para nada.
// - attention_k_eq_v (sin v_proj): V sale de la misma proyeccion que K, y hoy el
//   grafo ya la calcula dos veces. Se pega q|k|k, que hace lo mismo en un GEMV;
//   k ocupa dos veces, unos MB por capa global.
// - Se recorren todas las capas del modelo y no se para en el primer hueco: con
//   el texto repartido en dos GPU, el cargador de la segunda empieza a mitad.
void HnfLoader::fuse_gemma4_weights(Engine& engine, BlockState& state) {
    const char* qkv_env = getenv("HELIOS_FUSE_QKV");
    const char* gate_up_env = getenv("HELIOS_FUSE_GATE_UP");
    const bool fuse_qkv = qkv_env && qkv_env[0] == '1';
    const bool fuse_gate_up = gate_up_env ? gate_up_env[0] == '1' : fuse_qkv;
    const Gemma4Config& gemma = gemma4_config();
    const uint32_t layers = static_cast<uint32_t>(gemma.layers.size());
    const uint32_t first_shared = layers - std::min(gemma.num_kv_shared_layers, layers);

    uint32_t qkv_fusionadas = 0, gate_up_fusionadas = 0;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const std::string b = "text.layer" + std::to_string(layer) + ".";
        if (fuse_qkv && layer < first_shared && engine.tensors().exists(b + "attn.q_proj.weight")) {
            const std::string k = b + "attn.k_proj.weight";
            const std::string v = gemma.layers[layer].k_eq_v() ? k : b + "attn.v_proj.weight";
            if (concat_tensors(engine, state, {b + "attn.q_proj.weight", k, v},
                               b + "attn.qkv_proj.weight")) {
                qkv_fusionadas++;
            }
        }
        if (fuse_gate_up && engine.tensors().exists(b + "mlp.gate.weight") &&
            concat_tensors(engine, state, {b + "mlp.gate.weight", b + "mlp.up.weight"},
                           b + "mlp.gate_up.weight")) {
            gate_up_fusionadas++;
        }
    }
    if (qkv_fusionadas || gate_up_fusionadas) {
        std::cout << "  [FUSE] Gemma 4 q/k/v=" << qkv_fusionadas
                  << " capas, gate/up=" << gate_up_fusionadas << " capas" << std::endl;
    }
}


bool HnfLoader::load_metadata(const std::string& path) {
    close();
    file_path_ = path;
    config_.params.clear();
    block_configs_.clear();
    gemma4_config_ = Gemma4Config{};
    has_gemma4_config_ = false;
    gemma4_vision_config_ = Gemma4VisionConfig{};
    has_gemma4_vision_config_ = false;
    last_error_.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) { file_path_.clear(); return false; }
    if (!hnf10::is_hnf10(f)) {
        last_error_ = "no es un HNFv10: un HNFv9 se pasa con `hnf10 migrate` (Hector-convert-v10)";
        file_path_.clear();
        return false;
    }
    if (!open_hnf10(f)) {
        file_path_.clear();
        return false;
    }
    return true;
}

// ============================================================================
// HEADER / BLOCK TABLE / MANIFEST
// ============================================================================

// ============================================================================
// EXECUTION HINTS - PRIORIDAD: BINARIO [0xB] > JSON [0xA]
// ============================================================================

bool HnfLoader::read_execution_hints(std::ifstream& f) {
    // La configuración binaria es obligatoria y la única fuente de configuración.
    if (blocks_[BLOCK_EXEC_HINTS_BIN].size == 0) {
        last_error_ = "HNFv10 sin componente de configuración";
        return false;
    }
    if (!read_execution_hints_binary(f)) {
        if (last_error_.empty()) last_error_ = "invalid binary execution hints";
        std::cerr << "HnfLoader: " << last_error_ << std::endl;
        return false;
    }
    return true;
}

bool HnfLoader::read_execution_hints_binary(std::ifstream& f) {
    const BlockEntry& block = blocks_[BLOCK_EXEC_HINTS_BIN];
    if (block.size < sizeof(ExecutionHintsBin)) return false;
    
    std::vector<uint8_t> data(block.size);
    f.clear(); f.seekg(block.offset);
    f.read(reinterpret_cast<char*>(data.data()), block.size);
    if (!f.good()) return false;
    
    return parse_execution_hints_binary(data.data(), data.size());
}

bool HnfLoader::parse_execution_hints_binary(const uint8_t* data, size_t size) {
    if (size < sizeof(ExecutionHintsBin)) {
        last_error_ = "binary execution hints header is truncated";
        return false;
    }

    ExecutionHintsBin hints{};
    std::memcpy(&hints, data, sizeof(hints));
    if (hints.magic != HINTS_MAGIC) {
        last_error_ = "binary execution hints have invalid magic";
        return false;
    }
    if (hints.version_major != 1) {
        last_error_ = "unsupported binary execution hints major version";
        return false;
    }

    auto range_fits = [size](uint32_t offset, size_t bytes) {
        const size_t start = static_cast<size_t>(offset);
        return start <= size && bytes <= size - start;
    };

    TextModelConfigBin text_config{};
    bool has_text_config = false;
    if (hints.text_offset > 0) {
        if (!range_fits(hints.text_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary text config is outside the hints block";
            return false;
        }
        std::memcpy(&text_config, data + hints.text_offset, sizeof(text_config));
        has_text_config = true;

        if (text_config.arch == ARCH_GEMMA4 &&
            !parse_gemma4_extension(data, size, hints, text_config)) {
            return false;
        }
    } else if (hints.num_text_models != 0) {
        last_error_ = "binary hints declare a text model without a text config";
        return false;
    }
    
    // Text → config_ (default) AND block_configs_[TEXT]
    if (has_text_config) {
        apply_text_config_bin(text_config, config_);
        apply_text_config_bin(text_config, block_configs_[BLOCK_TEXT_MODEL]);
    }
    // Vision
    if (hints.vision_offset > 0) {
        if (hints.num_vision_models != 1) {
            last_error_ = "binary vision config requires exactly one vision model";
            return false;
        }
        if (!range_fits(hints.vision_offset, sizeof(VisionModelConfigBin))) {
            last_error_ = "binary vision config is outside the hints block";
            return false;
        }
        VisionModelConfigBin vision_config{};
        std::memcpy(&vision_config, data + hints.vision_offset, sizeof(vision_config));
        if (vision_config.encoder_type > VISION_ENCODER_GEMMA4) {
            last_error_ = "binary vision config has an unknown encoder type";
            return false;
        }
        if (vision_config.encoder_type == VISION_ENCODER_GEMMA4 &&
            !parse_gemma4_vision_extension(data, size, hints, vision_config)) {
            return false;
        }
        if (vision_config.encoder_type != VISION_ENCODER_GEMMA4) {
            uint32_t unexpected_offset = 0;
            uint32_t unexpected_size = 0;
            std::memcpy(&unexpected_offset, hints.reserved + 12,
                        sizeof(unexpected_offset));
            std::memcpy(&unexpected_size, hints.reserved + 16,
                        sizeof(unexpected_size));
            if (unexpected_offset != 0 || unexpected_size != 0) {
                last_error_ = "non-Gemma vision config carries an unexpected GM4V pointer";
                return false;
            }
        }
        apply_vision_config_bin(vision_config);
    } else if (hints.num_vision_models != 0) {
        last_error_ = "binary hints declare a vision model without a vision config";
        return false;
    } else {
        uint32_t unexpected_offset = 0;
        uint32_t unexpected_size = 0;
        std::memcpy(&unexpected_offset, hints.reserved + 12,
                    sizeof(unexpected_offset));
        std::memcpy(&unexpected_size, hints.reserved + 16,
                    sizeof(unexpected_size));
        if (unexpected_offset != 0 || unexpected_size != 0) {
            last_error_ = "binary hints carry GM4V without a vision config";
            return false;
        }
    }
    // Cortex → block_configs_[CORTEX] (single call, no wrapper)
    if (hints.cortex_offset > 0) {
        if (!range_fits(hints.cortex_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary cortex config is outside the hints block";
            return false;
        }
        TextModelConfigBin cortex_config{};
        std::memcpy(&cortex_config, data + hints.cortex_offset, sizeof(cortex_config));
        apply_text_config_bin(cortex_config, block_configs_[BLOCK_CORTEX]);
    }
    // Code → block_configs_[CODE_EXEC] (single call, no wrapper)
    if (hints.code_offset > 0) {
        if (!range_fits(hints.code_offset, sizeof(TextModelConfigBin))) {
            last_error_ = "binary code config is outside the hints block";
            return false;
        }
        TextModelConfigBin code_config{};
        std::memcpy(&code_config, data + hints.code_offset, sizeof(code_config));
        apply_text_config_bin(code_config, block_configs_[BLOCK_CODE_EXEC]);
    }
    
    config_.set("text_enabled", (hints.flags & 0x0001) != 0);
    config_.set("vision_enabled", (hints.flags & 0x0002) != 0);
    config_.set("audio_enabled", (hints.flags & 0x0004) != 0);
    config_.set("code_enabled", (hints.flags & 0x0008) != 0);
    config_.set("cortex_enabled", (hints.flags & 0x0010) != 0);
    return true;
}

static bool parse_gemma4_moe_matrix(const Gemma4MoeMatrixBin& bin, uint32_t role,
                                    uint64_t rows, uint64_t cols, uint32_t experts,
                                    Gemma4MoeMatrix& matrix) {
    constexpr uint64_t limit = std::numeric_limits<uint64_t>::max();
    const bool hq44 = bin.storage == GEMMA4_MOE_STORAGE_HQ44;
    const bool hq8 = bin.storage == GEMMA4_MOE_STORAGE_HQ8;
    if (bin.role != role || bin.storage > GEMMA4_MOE_STORAGE_HQ8 ||
        (hq8 && role != GEMMA4_MOE_ROLE_SHARED_DOWN) ||
        bin.layout != (hq44 ? 1u : hq8 ? 2u : 0u) || bin.rows != rows || bin.logical_cols != cols ||
        bin.physical_rows != rows || bin.physical_cols != (cols + 255) / 256 * 256 ||
        bin.experts != experts) {
        return false;
    }
    if (role == GEMMA4_MOE_ROLE_GATE_UP && rows % 2 != 0) {
        return false;
    }

    uint64_t row_bytes = 0;
    switch (bin.storage) {
        case GEMMA4_MOE_STORAGE_FP32: row_bytes = uint64_t{bin.physical_cols} * 4; break;
        case GEMMA4_MOE_STORAGE_HQ44: row_bytes = uint64_t{bin.physical_cols} / 256 * 152; break;
        case GEMMA4_MOE_STORAGE_HQ8:  row_bytes = uint64_t{bin.physical_cols} / 256 * 272; break;
        default:                      row_bytes = uint64_t{bin.physical_cols} * 2; break;
    }
    if (bin.row_bytes != row_bytes || rows > limit / row_bytes ||
        bin.expert_stride != row_bytes * rows || bin.expert_stride > limit / experts) {
        return false;
    }

    matrix.storage = bin.storage;
    matrix.rows = bin.rows;
    matrix.logical_cols = bin.logical_cols;
    matrix.physical_cols = bin.physical_cols;
    matrix.experts = bin.experts;
    matrix.row_bytes = bin.row_bytes;
    matrix.expert_stride = bin.expert_stride;
    return true;
}

bool HnfLoader::parse_gemma4_extension(const uint8_t* data, size_t size,
                                       const ExecutionHintsBin& hints,
                                       const TextModelConfigBin& text_config) {
    if (std::memcmp(hints.reserved + 8, "GM4X", 4) != 0) {
        last_error_ = "Gemma 4 binary hints are missing the GM4X marker";
        return false;
    }

    uint32_t extension_offset = 0;
    uint32_t extension_size = 0;
    std::memcpy(&extension_offset, hints.reserved, sizeof(extension_offset));
    std::memcpy(&extension_size, hints.reserved + 4, sizeof(extension_size));

    const size_t start = static_cast<size_t>(extension_offset);
    const size_t bytes = static_cast<size_t>(extension_size);
    if (start > size || bytes > size - start || bytes < sizeof(Gemma4ExtensionHeaderBin)) {
        last_error_ = "GM4X extension is outside the binary hints block";
        return false;
    }

    Gemma4ExtensionHeaderBin header{};
    std::memcpy(&header, data + start, sizeof(header));
    if (std::memcmp(header.magic, "GM4X", 4) != 0) {
        last_error_ = "GM4X extension has invalid magic";
        return false;
    }
    if (header.version != 1 && header.version != 2) {
        last_error_ = "unsupported GM4X version";
        return false;
    }
    const bool has_moe = header.version == 2;
    const size_t header_size =
        has_moe ? sizeof(Gemma4ExtensionV2HeaderBin) : sizeof(header);
    const size_t record_size =
        has_moe ? sizeof(Gemma4LayerConfigV2Bin) : sizeof(Gemma4LayerConfigBin);
    if (header.layer_record_size != record_size) {
        last_error_ = "unsupported GM4X layer record size";
        return false;
    }
    if (((header.flags & GEMMA4_EXT_FLAG_MOE) != 0) != has_moe) {
        last_error_ = "GM4X MoE flag does not match its version";
        return false;
    }
    if (header.layer_count == 0 || header.layer_count != text_config.num_hidden_layers) {
        last_error_ = "GM4X layer count does not match the text config";
        return false;
    }
    if (bytes < header_size) {
        last_error_ = "GM4X extension header is truncated";
        return false;
    }

    const size_t record_count = static_cast<size_t>(header.layer_count);
    if (record_count > (bytes - header_size) / record_size) {
        last_error_ = "GM4X layer records are truncated";
        return false;
    }
    const size_t required_size = header_size + record_count * record_size;
    if (required_size != bytes) {
        last_error_ = "GM4X extension size does not match its layer records";
        return false;
    }
    if (has_moe) {
        Gemma4ExtensionV2HeaderBin v2{};
        std::memcpy(&v2, data + start, sizeof(v2));
        if (v2.base.reserved != sizeof(v2) ||
            v2.descriptor_size != sizeof(Gemma4MoeMatrixBin) ||
            v2.descriptors_per_layer != 3 || v2.extension_size != bytes ||
            v2.expert_order != 1 || v2.gate_up_order != 1 || v2.reserved != 0) {
            last_error_ = "GM4X v2 header has invalid fields";
            return false;
        }
    }

    Gemma4Config parsed{};
    parsed.version = header.version;
    parsed.flags = header.flags;
    parsed.global_head_dim = header.global_head_dim;
    parsed.ple_hidden_size = header.ple_hidden_size;
    parsed.num_kv_shared_layers = header.num_kv_shared_layers;
    parsed.layers.reserve(record_count);

    for (size_t i = 0; i < record_count; ++i) {
        Gemma4LayerConfigBin record{};
        const size_t record_offset = start + header_size + i * record_size;
        std::memcpy(&record, data + record_offset, sizeof(record));

        if (record.attention_kind > 1 || record.rope_type > ROPE_PROPORTIONAL ||
            record.head_dim == 0 || record.intermediate_size == 0 ||
            !std::isfinite(record.rope_theta) || record.rope_theta <= 0.0f ||
            !std::isfinite(record.partial_rotary_factor) ||
            record.partial_rotary_factor <= 0.0f) {
            last_error_ = "GM4X layer " + std::to_string(i) + " has invalid fields";
            return false;
        }

        Gemma4LayerConfig layer{};
        layer.attention_kind = record.attention_kind;
        layer.sliding_window = record.sliding_window;
        layer.head_dim = record.head_dim;
        layer.intermediate_size = record.intermediate_size;
        layer.rope_type = record.rope_type;
        layer.flags = record.flags;
        layer.rope_theta = record.rope_theta;
        layer.partial_rotary_factor = record.partial_rotary_factor;
        layer.kv_share_group = record.kv_share_group;
        layer.num_kv_heads = record.num_kv_heads;

        if (has_moe) {
            Gemma4LayerConfigV2Bin moe{};
            std::memcpy(&moe, data + record_offset, sizeof(moe));
            if (i == 0) {
                parsed.moe_experts = moe.experts;
                parsed.moe_top_k = moe.top_k;
                parsed.moe_intermediate_size = moe.intermediate_size;
            }
            const bool valid =
                moe.experts != 0 && moe.top_k != 0 && moe.top_k <= moe.experts &&
                moe.intermediate_size != 0 && moe.descriptor_mask == 7 &&
                moe.descriptor_count == 3 && moe.reserved == 0 &&
                moe.experts == parsed.moe_experts &&
                moe.top_k == parsed.moe_top_k &&
                moe.intermediate_size == parsed.moe_intermediate_size &&
                parse_gemma4_moe_matrix(moe.gate_up, GEMMA4_MOE_ROLE_GATE_UP,
                                        moe.intermediate_size * uint64_t{2},
                                        text_config.hidden_size, moe.experts,
                                        layer.moe_gate_up) &&
                parse_gemma4_moe_matrix(moe.down, GEMMA4_MOE_ROLE_DOWN,
                                        text_config.hidden_size,
                                        moe.intermediate_size, moe.experts,
                                        layer.moe_down) &&
                parse_gemma4_moe_matrix(moe.shared_down, GEMMA4_MOE_ROLE_SHARED_DOWN,
                                        text_config.hidden_size,
                                        record.intermediate_size, 1,
                                        layer.moe_shared_down);
            if (!valid) {
                last_error_ = "GM4X layer " + std::to_string(i) + " has invalid MoE fields";
                return false;
            }
        }
        parsed.layers.push_back(layer);
    }

    gemma4_config_ = std::move(parsed);
    has_gemma4_config_ = true;
    return true;
}

bool HnfLoader::parse_gemma4_vision_extension(
    const uint8_t* data, size_t size, const ExecutionHintsBin& hints,
    const VisionModelConfigBin& vision_config) {
    uint32_t extension_offset = 0;
    uint32_t extension_size = 0;
    std::memcpy(&extension_offset, hints.reserved + 12, sizeof(extension_offset));
    std::memcpy(&extension_size, hints.reserved + 16, sizeof(extension_size));

    const size_t start = static_cast<size_t>(extension_offset);
    const size_t bytes = static_cast<size_t>(extension_size);
    if (start > size || bytes > size - start ||
        bytes != sizeof(Gemma4VisionExtensionBin)) {
        last_error_ = "GM4V extension is missing, truncated, or has the wrong size";
        return false;
    }

    const auto overlaps = [](size_t a_start, size_t a_size,
                             size_t b_start, size_t b_size) {
        return a_start < b_start + b_size && b_start < a_start + a_size;
    };
    if (overlaps(start, bytes, 0, sizeof(ExecutionHintsBin)) ||
        overlaps(start, bytes, hints.vision_offset,
                 sizeof(VisionModelConfigBin)) ||
        (hints.text_offset > 0 &&
         overlaps(start, bytes, hints.text_offset, sizeof(TextModelConfigBin)))) {
        last_error_ = "GM4V extension overlaps a binary hints record";
        return false;
    }
    if (std::memcmp(hints.reserved + 8, "GM4X", 4) == 0) {
        uint32_t text_extension_offset = 0;
        uint32_t text_extension_size = 0;
        std::memcpy(&text_extension_offset, hints.reserved,
                    sizeof(text_extension_offset));
        std::memcpy(&text_extension_size, hints.reserved + 4,
                    sizeof(text_extension_size));
        if (overlaps(start, bytes, text_extension_offset,
                     text_extension_size)) {
            last_error_ = "GM4V extension overlaps the GM4X extension";
            return false;
        }
    }

    Gemma4VisionExtensionBin extension{};
    std::memcpy(&extension, data + start, sizeof(extension));
    if (std::memcmp(extension.magic, "GM4V", 4) != 0) {
        last_error_ = "GM4V extension has invalid magic";
        return false;
    }
    if (extension.version != 1 ||
        extension.record_size != sizeof(Gemma4VisionExtensionBin)) {
        last_error_ = "unsupported GM4V version or record size";
        return false;
    }

    // Clamps aprendidos (E2B/E4B) y standardize (26B) dependen de la torre; el
    // resto del contrato es común.
    constexpr uint32_t required_flags =
        GEMMA4_VISION_FLAG_DYNAMIC_TOKENS |
        GEMMA4_VISION_FLAG_LEARNED_XY_POS |
        GEMMA4_VISION_FLAG_ROPE_2D |
        GEMMA4_VISION_FLAG_NONCAUSAL |
        GEMMA4_VISION_FLAG_CONVERT_RGB |
        GEMMA4_VISION_FLAG_RESCALE |
        GEMMA4_VISION_FLAG_RESIZE |
        GEMMA4_VISION_FLAG_ANTIALIAS |
        GEMMA4_VISION_FLAG_QK_NORM_WEIGHTED |
        GEMMA4_VISION_FLAG_V_NORM_WEIGHTLESS |
        GEMMA4_VISION_FLAG_POOL_NORM_WEIGHTLESS |
        GEMMA4_VISION_FLAG_POOL_FP32_SQRT_HIDDEN |
        GEMMA4_VISION_FLAG_INPUT_MINUS_ONE_ONE;
    constexpr uint32_t supported_flags = required_flags |
        GEMMA4_VISION_FLAG_CLIPPED_LINEARS | GEMMA4_VISION_FLAG_STANDARDIZE;
    if ((extension.flags & required_flags) != required_flags ||
        (extension.flags & ~supported_flags) != 0) {
        last_error_ = "GM4V flags request an unsupported vision contract";
        return false;
    }

    const auto finite_positive = [](float value) {
        return std::isfinite(value) && value > 0.0f;
    };
    const uint64_t attention_width =
        static_cast<uint64_t>(vision_config.num_attention_heads) * extension.head_dim;
    if (vision_config.hidden_size == 0 || vision_config.num_hidden_layers == 0 ||
        vision_config.num_attention_heads == 0 || vision_config.intermediate_size == 0 ||
        vision_config.num_channels != 3 || vision_config.projector_type != 0 ||
        extension.num_key_value_heads != vision_config.num_attention_heads ||
        attention_width != vision_config.hidden_size ||
        extension.position_embedding_size == 0 || extension.pooling_kernel_size == 0 ||
        extension.max_soft_tokens == 0 || extension.projection_dim == 0 ||
        extension.patch_size == 0 || extension.patch_size != vision_config.patch_size ||
        extension.projection_dim != vision_config.projection_dim ||
        extension.max_soft_tokens != vision_config.num_image_tokens ||
        extension.image_token_id != vision_config.image_token_id ||
        extension.image_token_id < 0 || extension.boi_token_id < 0 ||
        extension.eoi_token_id < 0 || extension.pad_token_id < 0 ||
        !finite_positive(extension.rope_theta) ||
        !finite_positive(extension.attention_scale) ||
        !finite_positive(extension.rms_norm_eps) ||
        !finite_positive(extension.rescale_factor) ||
        std::fabs(extension.rms_norm_eps - vision_config.layer_norm_eps) > 1.0e-12f ||
        std::fabs(extension.attention_scale - 1.0f) > 1.0e-6f ||
        extension.resize_multiple != extension.patch_size * extension.pooling_kernel_size ||
        extension.resample != 3 || extension.activation != 1 ||
        extension.patch_order != 1 ||
        extension.position_order != 1 || extension.reserved != 0) {
        last_error_ = "GM4V fields are inconsistent or unsupported";
        return false;
    }

    Gemma4VisionConfig parsed{};
    parsed.version = extension.version;
    parsed.flags = extension.flags;
    parsed.num_key_value_heads = extension.num_key_value_heads;
    parsed.head_dim = extension.head_dim;
    parsed.position_embedding_size = extension.position_embedding_size;
    parsed.pooling_kernel_size = extension.pooling_kernel_size;
    parsed.max_soft_tokens = extension.max_soft_tokens;
    parsed.projection_dim = extension.projection_dim;
    parsed.patch_size = extension.patch_size;
    parsed.image_token_id = extension.image_token_id;
    parsed.boi_token_id = extension.boi_token_id;
    parsed.eoi_token_id = extension.eoi_token_id;
    parsed.pad_token_id = extension.pad_token_id;
    parsed.rope_theta = extension.rope_theta;
    parsed.attention_scale = extension.attention_scale;
    parsed.rms_norm_eps = extension.rms_norm_eps;
    parsed.rescale_factor = extension.rescale_factor;
    parsed.resize_multiple = extension.resize_multiple;
    parsed.resample = extension.resample;
    parsed.activation = extension.activation;
    parsed.patch_order = extension.patch_order;
    parsed.position_order = extension.position_order;
    gemma4_vision_config_ = parsed;
    has_gemma4_vision_config_ = true;
    return true;
}

// ============================================================================
// APPLY CONFIG — SINGLE GENERIC VERSION
// ============================================================================

void HnfLoader::apply_text_config_bin(const TextModelConfigBin& cfg, ModelConfig& target) {
    static const char* arch_names[] = {
        "unknown","llama","llama2","llama3","qwen","qwen2",
        "phi3","phi4","gemma","gemma2","mistral","mixtral","deepseek","clip","siglip","gemma4"
    };
    const uint32_t arch_index = cfg.arch <= ARCH_GEMMA4 ? cfg.arch : ARCH_UNKNOWN;
    target.set("arch", std::string(arch_names[arch_index]));
    
    static const char* dtype_names[] = {"fp16","bf16","fp32"};
    target.set("dtype", std::string(dtype_names[std::min(cfg.dtype, 2u)]));
    
    target.set("num_hidden_layers", (int64_t)cfg.num_hidden_layers);
    target.set("hidden_size", (int64_t)cfg.hidden_size);
    target.set("intermediate_size", (int64_t)cfg.intermediate_size);
    target.set("vocab_size", (int64_t)cfg.vocab_size);
    target.set("max_position_embeddings", (int64_t)cfg.max_position_embeddings);
    target.set("num_attention_heads", (int64_t)cfg.num_attention_heads);
    target.set("num_key_value_heads", (int64_t)cfg.num_key_value_heads);
    target.set("head_dim", (int64_t)cfg.head_dim);
    
    static const char* attn_types[] = {"mha","gqa","mqa"};
    target.set("attention_type", std::string(attn_types[std::min(cfg.attention_type, 2u)]));
    
    static const char* mlp_types[] = {"swiglu","swiglu_fused","geglu","gated","standard"};
    target.set("mlp_type", std::string(mlp_types[std::min(cfg.mlp_type, 4u)]));
    
    // Map MLP type to activation
    static const char* mlp_acts[] = {"silu","silu","gelu","silu","gelu"};
    target.set("mlp_activation", std::string(mlp_acts[std::min(cfg.mlp_type, 4u)]));
    
    static const char* norm_types[] = {"rmsnorm","layernorm"};
    target.set("norm_type", std::string(norm_types[std::min(cfg.norm_type, 1u)]));
    target.set("rms_norm_eps", (double)cfg.rms_norm_eps);
    
    static const char* rope_types[] = {"default","llama3","linear","dynamic","yarn","longrope","su","none","proportional"};
    const uint32_t rope_index = cfg.rope_type <= ROPE_PROPORTIONAL ? cfg.rope_type : ROPE_DEFAULT;
    target.set("rope_type", std::string(rope_types[rope_index]));
    target.set("rope_theta", (double)cfg.rope_theta);
    target.set("rope_scaling_factor", (double)cfg.rope_scaling_factor);
    target.set("partial_rotary_factor", (double)cfg.partial_rotary_factor);
    target.set("rope_dim", (int64_t)cfg.rope_dim);
    
    target.set("attention_bias", (cfg.flags & CFG_FLAG_ATTENTION_BIAS) != 0);
    target.set("mlp_bias", (cfg.flags & CFG_FLAG_MLP_BIAS) != 0);
    target.set("norm_bias", (cfg.flags & CFG_FLAG_NORM_BIAS) != 0);
    target.set("use_qk_norm", (cfg.flags & CFG_FLAG_USE_QK_NORM) != 0);
    target.set("parallel_attention", (cfg.flags & CFG_FLAG_PARALLEL_ATTENTION) != 0);
    target.set("tie_word_embeddings", (cfg.flags & CFG_FLAG_TIE_EMBEDDINGS) != 0);
}

void HnfLoader::apply_vision_config_bin(const VisionModelConfigBin& cfg) {
    ModelConfig& vc = block_configs_[BLOCK_VISION];
    static const char* enc_types[] = {"clip","siglip","vit","eva","gemma4"};
    const uint32_t encoder = cfg.encoder_type <= VISION_ENCODER_GEMMA4
        ? cfg.encoder_type : VISION_ENCODER_CLIP;
    vc.set("encoder_type", std::string(enc_types[encoder]));
    vc.set("image_size", (int64_t)cfg.image_size);
    vc.set("patch_size", (int64_t)cfg.patch_size);
    vc.set("hidden_size", (int64_t)cfg.hidden_size);
    vc.set("num_hidden_layers", (int64_t)cfg.num_hidden_layers);
    vc.set("num_attention_heads", (int64_t)cfg.num_attention_heads);
    vc.set("intermediate_size", (int64_t)cfg.intermediate_size);
    vc.set("num_channels", (int64_t)cfg.num_channels);
    vc.set("layer_norm_eps", (double)cfg.layer_norm_eps);
    vc.set("projection_dim", (int64_t)cfg.projection_dim);
    vc.set("num_image_tokens", (int64_t)cfg.num_image_tokens);
    vc.set("image_token_id", (int64_t)cfg.image_token_id);
    if (has_gemma4_vision_config_) {
        const Gemma4VisionConfig& gemma = gemma4_vision_config_;
        vc.set("num_key_value_heads", (int64_t)gemma.num_key_value_heads);
        vc.set("head_dim", (int64_t)gemma.head_dim);
        vc.set("position_embedding_size", (int64_t)gemma.position_embedding_size);
        vc.set("pooling_kernel_size", (int64_t)gemma.pooling_kernel_size);
        vc.set("max_soft_tokens", (int64_t)gemma.max_soft_tokens);
        vc.set("rope_theta", (double)gemma.rope_theta);
        vc.set("attention_scale", (double)gemma.attention_scale);
        vc.set("rms_norm_eps", (double)gemma.rms_norm_eps);
        vc.set("resize_multiple", (int64_t)gemma.resize_multiple);
    }
}

// ============================================================================
// JSON EXECUTION HINTS — NOW PROCESSES ALL BLOCKS
// ============================================================================

// ============================================================================
// DTYPE CONVERSION
// ============================================================================

DTypeID HnfLoader::dtype_from_string(const std::string& name) const {
    const std::string s = DTypeRegistry::canonical_name(name);
    if (s == "fp32") return dtype::FP32();
    if (s == "fp16") return dtype::FP16();
    if (s == "bf16") return dtype::BF16();
    // hq4k y hq5k (cabecera de 128 B, 8,0 y 9,0 bpw) se retiraron el
    // 2026-08-01: ningun HNF los usaba y obligaban a duplicar cada mejora del
    // cuantizador. Un fichero antiguo que los traiga da DTYPE_INVALID y el
    // loader lo rechaza con mensaje claro, en vez de malinterpretar los bytes.
    if (s == "hq31") return dtype::HQ31();
    if (s == "hq41") return dtype::HQ41();
    if (s == "hq51") return dtype::HQ51();
    if (s == "hq62") return dtype::HQ62();
    if (s == "hq42") return dtype::HQ42();
    if (s == "hq52") return dtype::HQ52();
    const auto candidate = DTypeRegistry::instance().get_id(s);
    if (dtype::hqs_v3(candidate)) return candidate;
    if (s == "hq44") return dtype::HQ44();
    if (s == "hq8") return dtype::HQ8();
    if (s == "q8_b32") return dtype::Q8B32();
    if (s == "iq4nl_b32") return dtype::IQ4NLB32();
    if (s == "int8") return dtype::INT8();
    if (s == "int32") return dtype::INT32();
    return DTYPE_INVALID;
}

// ============================================================================
// TENSOR LOADING — USES block_id_from_name() CONSISTENTLY
// ============================================================================

bool HnfLoader::load_tensors(std::ifstream& f, Engine& engine) {
    for (const auto& entry : tensors_) {
        if (!load_tensor(f, entry, engine.tensors())) {
            std::cerr << "HnfLoader: Failed: " << entry.name << std::endl;
            return false;
        }
    }
    return true;
}

bool HnfLoader::load_tensor(std::ifstream& f, const TensorEntry& entry,
                            TensorRegistry& registry) {
    const DTypeID dtype = dtype_from_string(entry.dtype);
    if (dtype == DTYPE_INVALID) {
        std::cerr << "HnfLoader: Unknown dtype: " << entry.dtype
                  << " (" << entry.name << ")" << std::endl;
        return false;
    }
    size_t numel = 1;
    for (uint32_t dim : entry.shape) {
        if (dim == 0 || numel > std::numeric_limits<size_t>::max() / dim) {
            std::cerr << "HnfLoader: Invalid shape: " << entry.name << std::endl;
            return false;
        }
        numel *= dim;
    }
    // Rango 3 solo para los expertos MoE HQ44 empaquetados: [E, filas, columnas].
    const bool packed_experts = dtype == helios::dtype::HQ44() && entry.shape.size() == 3;
    if ((helios::dtype::hqs_v3(dtype) || dtype == helios::dtype::HQ44() || dtype == helios::dtype::HQ8()) &&
        ((entry.shape.size() != 2 && !packed_experts) || entry.shape.back() % 256 != 0)) {
        std::cerr << "HnfLoader: x.3 requires a matrix with complete row blocks: " << entry.name << std::endl;
        return false;
    }
    if ((dtype == helios::dtype::Q8B32() || dtype == helios::dtype::IQ4NLB32()) &&
        (entry.shape.size() != 2 || entry.shape.back() % 32 != 0)) {
        std::cerr << "HnfLoader: a block-32 table needs rows of a multiple of 32: " << entry.name << std::endl;
        return false;
    }
    const size_t expected_size = dtype_size(dtype, numel);
    if (expected_size == 0 || entry.size != expected_size) {
        std::cerr << "HnfLoader: Size mismatch: " << entry.name
                  << " manifest=" << entry.size
                  << " expected=" << expected_size << std::endl;
        return false;
    }

    // Use block_id_from_name() — single source of truth, covers all blocks
    BlockID block_id = block_id_from_name(entry.block);
    if (block_id == BLOCK_RESERVED_1) {
        std::cerr << "HnfLoader: Unknown block: " << entry.block << std::endl;
        return false;
    }
    
    const BlockEntry& block = blocks_[block_id];
    if (block.size == 0) {
        std::cerr << "HnfLoader: Block is empty: " << entry.block << std::endl;
        return false;
    }

    // Expertos de un MoE con caché y reserva o mapeo: no se leen aquí. La caché de expertos
    // los trae del fichero directamente a la VRAM y a la reserva (o los deja en el fichero
    // mapeado), así que la copia completa no llega a ocupar RAM (antes se anclaba entera y
    // la reserva se llenaba desde ella: el Qwen 3.6 35B pedía 20 + 13,7 GiB a la vez y
    // dejaba un equipo de 30 GB sin memoria).
    const bool cached_expert = is_cached_expert(entry);
    if (cached_expert && (expert_memory_ == ExpertMemory::Reserva || expert_memory_ == ExpertMemory::Mapeo)) {
        TensorInfo info;
        info.shape = entry.shape;
        info.dtype = dtype;
        info.size_bytes = entry.size;
        registry.register_tensor(entry.name, info);
        return true;
    }

    // ¿Este tensor vive en RAM? La tabla de embeddings ocupa 1.16 GB en un 8B
    // pero por token solo se lee UNA fila (8 KB). Tenerla en VRAM es malgastar
    // memoria carísima: en RAM anclada+mapeada la GPU lee esa fila por PCIe en
    // ~0.3 µs sobre los ~18.000 µs que dura un token (0.002% de coste).
    // Los pesos que SÍ se leen enteros cada token (capas, lm_head) jamás:
    // PCIe es 15× más lento que la VRAM.
    const char* mmap_env = getenv("HELIOS_EMBED_MMAP");
    const bool mmap_requested = mmap_env && *mmap_env == '1';
    // Por defecto; HELIOS_EMBED_IN_RAM=0 la deja en VRAM.
    const char* off = getenv("HELIOS_EMBED_IN_RAM");
    const bool offload_explicit = (off && *off == '1') || mmap_requested;
    const bool embedding_candidate =
        entry.name.find("token_embedding") != std::string::npos;
    // Verifier-only escape hatch: the all-FP16 Gemma 4 control otherwise
    // misses an 8 GiB card by its distinct 768 MiB output head. Reading that
    // full matrix through HMM is intentionally slow and never enabled by the
    // production offload flag alone.
    const char* verify_head_env = getenv("HELIOS_VERIFY_LM_HEAD_MMAP");
    const bool verify_head_mmap = mmap_requested && verify_head_env &&
        *verify_head_env == '1' && entry.name.size() >= 14 &&
        entry.name.compare(entry.name.size() - 14, 14, "lm_head.weight") == 0;
    bool to_host = verify_head_mmap || tensor_lives_in_host_ram(entry);
    if (offload_explicit && embedding_candidate && !to_host &&
        entry.name.find(".ple.") == std::string::npos) {
        std::cout << "  [VRAM] " << entry.name
                  << " compartido con lm_head; no se puede mapear a RAM"
                  << std::endl;
    }

    void* d_ptr = nullptr;
    void* allocation_ptr = nullptr;
    size_t allocation_size = 0;
    bool file_mapped = false;
    bool host_only = false;
    cudaError_t err = cudaSuccess;

    // Linux HMM permite que un kernel CUDA lea directamente un mmap pageable.
    // El puntero es estable (compatible con CUDA Graph), pero solo se vuelven
    // residentes las paginas de las filas realmente consultadas.
    const bool map_expert = cached_expert && expert_memory_ == ExpertMemory::Fichero;
    const bool map_table = is_ngram_table(entry);
    if (to_host && (mmap_requested || map_expert || map_table) && !file_path_.empty()) {
        int device = 0;
        int pageable = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess,
                                   device);
        }
        if (pageable && !(map_table && ngram_table_mode() == NgramTable::Cpu)) {
            const platform::Mapping mapping = platform::map_file_readonly(
                file_path_, entry.offset, static_cast<size_t>(entry.size));
            if (mapping) {
                platform::advise(mapping.base, mapping.size, platform::Advice::Random);
                allocation_ptr = mapping.base;
                allocation_size = mapping.size;
                d_ptr = mapping.data;
                file_mapped = true;
                std::cout << "  [MMAP] " << entry.name << " ("
                          << entry.size / (1024 * 1024)
                          << " MB, paginas bajo demanda)" << std::endl;
            }
        }
        if (!file_mapped && map_table && ngram_table_mode() != NgramTable::Pinned) {
            // La GPU no lee el mapeo: la CPU copia las filas de cada llamada (PleStaging).
            const platform::Mapping mapping = platform::map_file_readonly(
                file_path_, entry.offset, static_cast<size_t>(entry.size));
            if (mapping) {
                platform::advise(mapping.base, mapping.size, platform::Advice::Random);
                allocation_ptr = mapping.base;
                allocation_size = mapping.size;
                d_ptr = mapping.data;
                file_mapped = true;
                host_only = true;
                std::cout << "  [MMAP] " << entry.name << " ("
                          << entry.size / (1024 * 1024)
                          << " MB, filas copiadas por la CPU)" << std::endl;
            }
        }
        if (!file_mapped) {
            if (map_expert) {
                // Se eligió este modo porque la RAM no da para anclarlos: caer a la RAM
                // anclada dejaría el sistema sin memoria.
                std::cerr << "HnfLoader: no pude mapear " << entry.name
                          << " y no hay RAM para anclarlo" << std::endl;
                return false;
            }
            std::cerr << "HnfLoader: mmap pageable no disponible para "
                      << entry.name << " — usando RAM mapeada" << std::endl;
        }
    }

    std::vector<uint8_t> host_data;
    if (!file_mapped) {
        const uint64_t abs_offset = entry.offset;
        f.clear();
        f.seekg(static_cast<std::streamoff>(abs_offset), std::ios::beg);
        if (!f.good()) {
            std::cerr << "HnfLoader: Seek failed: " << entry.name
                      << " (offset=" << abs_offset << ")" << std::endl;
            return false;
        }
        host_data.resize(entry.size);
        f.read(reinterpret_cast<char*>(host_data.data()), entry.size);
        if (!f) {
            std::cerr << "HnfLoader: Read failed: " << entry.name << std::endl;
            return false;
        }
    }

    if (to_host && !file_mapped) {
        void* h_ptr = nullptr;
        err = cudaHostAlloc(&h_ptr, entry.size, cudaHostAllocMapped);
        if (err == cudaSuccess) {
            memcpy(h_ptr, host_data.data(), entry.size);
            err = cudaHostGetDevicePointer(&d_ptr, h_ptr, 0);
        }
        if (err != cudaSuccess) {
            if (h_ptr) cudaFreeHost(h_ptr);
            std::cerr << "HnfLoader: host-mapped alloc failed para " << entry.name
                      << " — cayendo a VRAM" << std::endl;
            to_host = false;
        } else {
            allocation_ptr = h_ptr;
            // Los del filtro son cientos (un DiT entero) y se resumen al subir por fases.
            if (!host_ram_filter_ || !host_ram_filter_(entry))
            std::cout << "  [RAM] " << entry.name << " ("
                      << entry.size / (1024 * 1024) << " MB fuera de VRAM)" << std::endl;
        }
    }
    // HELIOS_EXPERTOS_GESTIONADOS: los expertos de un MoE en memoria gestionada de CUDA. El
    // driver sube a la tarjeta las páginas de los expertos que se usan y, cuando falta
    // VRAM, devuelve a RAM las de los que llevan más tiempo sin usarse. El puntero no
    // cambia, así que los grafos de decode siguen valiendo. Es para un modelo cuyos
    // expertos no caben todos: cuáles se usan depende del texto, y una lista fija de
    // expertos fuera de la VRAM fallaría una de cada diez elecciones al cambiar de tema.
    const char* managed_env = getenv("HELIOS_EXPERTOS_GESTIONADOS");
    const bool managed = !to_host && managed_env && std::atoi(managed_env) > 0 &&
        entry.name.find(".moe.experts.") != std::string::npos;
    if (managed) {
        err = cudaMallocManaged(&d_ptr, entry.size, cudaMemAttachGlobal);
        if (err != cudaSuccess) {
            std::cerr << "HnfLoader: cudaMallocManaged failed for " << entry.name << ": "
                      << cudaGetErrorString(err) << std::endl;
            return false;
        }
        // Nacen en RAM y suben a la tarjeta que las toque. No se les fija ubicación
        // preferida: cudaMemAdvise cambió de firma entre CUDA 12 y 13.
        std::memcpy(d_ptr, host_data.data(), entry.size);
        allocation_ptr = d_ptr;
    } else if (!to_host) {
        err = cudaMalloc(&d_ptr, entry.size);
        if (err != cudaSuccess) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            cudaMemGetInfo(&free_bytes, &total_bytes);
            std::cerr << "HnfLoader: cudaMalloc failed for " << entry.name
                      << " (" << entry.size << " bytes, "
                      << free_bytes << " free): " << cudaGetErrorString(err)
                      << std::endl;
            return false;
        }
        allocation_ptr = d_ptr;
        err = cudaMemcpy(d_ptr, host_data.data(), entry.size, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(d_ptr);
            std::cerr << "HnfLoader: cudaMemcpy failed" << std::endl;
            return false;
        }
    }

    TensorInfo info;
    info.ptr = d_ptr;
    info.shape = entry.shape;
    info.dtype = dtype;
    info.size_bytes = entry.size;
    info.owns_memory = true;
    info.host_mapped = to_host && !file_mapped;
    info.file_mapped = file_mapped;
    info.host_only = host_only;
    info.allocation_ptr = allocation_ptr;
    info.allocation_size = allocation_size;
    
    registry.register_tensor(entry.name, info);
    return true;
}

// ============================================================================
// DEBUG OUTPUT
// ============================================================================

void HnfLoader::print_info() const {
    std::cout << "=== HNFv" << format_major_ << " ===" << std::endl;
    std::cout << "File size: " << (file_size_ / 1024 / 1024) << " MB" << std::endl;
    std::cout << std::endl;
    
    std::cout << "=== Blocks ===" << std::endl;
    for (int i = 0; i < HNF_BLOCK_COUNT; i++) {
        if (blocks_[i].size > 0) {
            std::cout << "  0x" << std::hex << i << std::dec 
                      << " " << std::setw(16) << std::left << block_name(i)
                      << " size=" << std::setw(12) << blocks_[i].size
                      << " offset=" << blocks_[i].offset << std::endl;
        }
    }
    std::cout << std::endl;
    
    // Print configs for each block that has one
    struct { BlockID id; const char* label; } configs[] = {
        {BLOCK_TEXT_MODEL, "TEXT"}, {BLOCK_CORTEX, "CORTEX"},
        {BLOCK_CODE_EXEC, "CODE"}, {BLOCK_VISION, "VISION"},
    };
    
    for (const auto& c : configs) {
        auto it = block_configs_.find(c.id);
        const ModelConfig& cfg = (c.id == BLOCK_TEXT_MODEL) ? config_ : 
                                  (it != block_configs_.end() ? it->second : config_);
        if (!cfg.has("arch") && c.id != BLOCK_TEXT_MODEL) continue;
        if (c.id != BLOCK_TEXT_MODEL && it == block_configs_.end()) continue;
        
        std::cout << "=== " << c.label << " Model Config ===" << std::endl;
        if (cfg.has("arch")) std::cout << "  Architecture: " << cfg.arch() << std::endl;
        if (cfg.has("num_hidden_layers")) std::cout << "  Layers: " << cfg.num_hidden_layers() << std::endl;
        if (cfg.has("hidden_size")) std::cout << "  Hidden: " << cfg.hidden_size() << std::endl;
        if (cfg.has("intermediate_size")) std::cout << "  Intermediate: " << cfg.intermediate_size() << std::endl;
        if (cfg.has("vocab_size")) std::cout << "  Vocab: " << cfg.vocab_size() << std::endl;
        if (cfg.has("num_attention_heads")) {
            std::cout << "  Heads: " << cfg.num_attention_heads();
            if (cfg.has("num_key_value_heads")) std::cout << " (KV: " << cfg.num_key_value_heads() << ")";
            std::cout << std::endl;
        }
        if (cfg.has("attention_type")) std::cout << "  Attention: " << cfg.attention_type() << std::endl;
        if (cfg.has("norm_type")) std::cout << "  Norm: " << cfg.norm_type() << " (eps=" << cfg.rms_norm_eps() << ")" << std::endl;
        if (cfg.has("rope_theta")) std::cout << "  RoPE: theta=" << cfg.rope_theta() << std::endl;
        if (cfg.has("mlp_type")) std::cout << "  MLP: " << cfg.get<std::string>("mlp_type", "") << std::endl;
        std::cout << std::endl;
    }
}

void HnfLoader::print_tensors() const {
    std::cout << "=== Tensors (" << tensors_.size() << ") ===" << std::endl;
    size_t total = 0;
    for (const auto& t : tensors_) {
        total += t.size;
        std::cout << "  " << std::setw(50) << std::left << t.name 
                  << " " << std::setw(6) << t.dtype << " [";
        for (size_t i = 0; i < t.shape.size(); i++) {
            if (i > 0) std::cout << ", ";
            std::cout << t.shape[i];
        }
        std::cout << "]  " << (t.size / 1024) << " KB" << std::endl;
    }
    std::cout << "\nTotal: " << (total / 1024 / 1024) << " MB" << std::endl;
}

void HnfLoader::print_loaded_blocks() const {
    std::cout << "=== Loaded Blocks ===" << std::endl;
    size_t total = 0;
    bool any = false;
    for (int i = 0; i < HNF_BLOCK_COUNT; i++) {
        if (block_states_[i].loaded) {
            any = true;
            std::cout << "  " << std::setw(16) << std::left << block_name(i)
                      << " tensors=" << std::setw(4) << block_states_[i].tensor_count
                      << " VRAM=" << (block_states_[i].vram_bytes / 1024 / 1024) << " MB" << std::endl;
            total += block_states_[i].vram_bytes;
        }
    }
    if (!any) std::cout << "  (none)" << std::endl;
    else std::cout << "  Total VRAM: " << (total / 1024 / 1024) << " MB" << std::endl;
}

} // namespace helios
