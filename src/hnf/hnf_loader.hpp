// hnf_loader.hpp
// ============================================================================
// HNF v9 LOADER - Carga modelos HELIOS Neural Format
// ============================================================================
// Lee HNF v9, carga tensores a GPU, registra en TensorRegistry.
// Los pesos HQ4.1/HQ5.1 se cargan SIN dequantizar (fused en kernel).
//

#pragma once

#include <algorithm>
#include <cstdlib>
#include "bulk_reader.hpp"
#include "engine.hpp"
#include "host_ram.hpp"
#include "htf_tokenizer.hpp"
#include "hnf_format.hpp"
#include "hnf_gemma4_config.hpp"
#include "hnf_model_config.hpp"
#include <functional>
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <utility>

namespace helios {

// Las tablas de embeddings que solo se consultan por filas van a RAM anclada: por token se
// lee una fila. HELIOS_EMBED_IN_RAM=0 las deja en VRAM.
bool embeddings_in_ram_requested();

// La torre de visión se queda en RAM, mapeada del HNF, y cada fase sube a una ventana
// pequeña de VRAM. HELIOS_VISION_MMAP=0 recupera la carga entera en VRAM.
inline bool vision_in_ram_requested() {
    const char* value = std::getenv("HELIOS_VISION_MMAP");
    return !value || value[0] != '0';
}

class MappedWeightPipeline;

namespace detail {

// True only when an embedding tensor is used exclusively for row lookups and
// is therefore safe to place in mapped host memory. A tied main embedding
// without a separate lm_head is read in full during every decode step.
bool embedding_is_lookup_only(
    const TensorEntry& entry,
    const std::vector<TensorEntry>& manifest);

} // namespace detail

// ============================================================================
// BLOCK STATE (for tracking loaded blocks)
// ============================================================================

struct BlockState {
    bool loaded = false;
    size_t vram_bytes = 0;
    size_t tensor_count = 0;
    size_t scratch_budget_bytes = 0;
    std::vector<std::string> tensor_names;  // For unloading
    // Single-window backend retained as the zero-risk fallback of the generic
    // mapped-weight pipeline. Double buffering owns its slots in the pipeline.
    void* staging_ptr = nullptr;
    size_t staging_capacity = 0;
    std::vector<std::pair<std::string, void*>> staged_tensor_ptrs;
};

// ============================================================================
// HNF LOADER
// ============================================================================

class HnfLoader {
public:
    HnfLoader();
    ~HnfLoader();
    
    // ========================================
    // FILE OPERATIONS
    // ========================================
    
    // Open HNF file and load metadata (required before load_block)
    bool open(const std::string& path);
    
    // Close file handle
    void close();
    
    // Check if file is open
    bool is_open() const { return file_.is_open(); }

    // Suelta el fichero con el modelo cargado; load_block lo reabre solo mientras lee. En modo disco: en
    // Windows, un descriptor con caché abierto frena la lectura directa de los expertos (file_rows.hpp).
    void release_file() { if (file_.is_open()) file_.close(); }
    
    // ========================================
    // BLOCK OPERATIONS (CK interface)
    // ========================================
    
    // Load specific block to GPU
    // CK calls this when switching modality
    bool load_block(BlockID block_id, Engine& engine);
    // Con el modelo partido, cada GPU sube solo los tensores de sus capas.
    void set_tensor_filter(std::function<bool(const TensorEntry&)> filter) {
        tensor_filter_ = std::move(filter);
    }
    bool load_block(const std::string& block_name, Engine& engine);
    // Los tensores que cumplan esto se cargan en RAM anclada (cudaHostAlloc) y no en la
    // VRAM: los que se suben por fases con HostWeightStreamer. Vacío: ninguno.
    void set_host_ram_filter(std::function<bool(const TensorEntry&)> filter) {
        host_ram_filter_ = std::move(filter);
    }
    bool has_host_ram_filter() const { return bool(host_ram_filter_); }
    
    // Unload specific block from GPU (free VRAM)
    // CK calls this before loading a different modality
    bool unload_block(BlockID block_id, Engine& engine);
    bool unload_block(const std::string& block_name, Engine& engine);

    // Query block state
    bool is_block_loaded(BlockID block_id) const;
    size_t block_vram_usage(BlockID block_id) const;
    size_t block_tensor_count(BlockID block_id) const;
    
    // ========================================
    // LEGACY LOADING (load all at once)
    // ========================================
    
    // Load ALL tensors into engine (not recommended for multimodal)
    bool load(const std::string& path, Engine& engine);
    
    // Load only header/manifest (for inspection)
    bool load_metadata(const std::string& path);
    
    // ========================================
    // ACCESS (after open or load_metadata)
    // ========================================
    
    // Versión mayor del contenedor abierto (10) y tamaño que declara su cabecera.
    uint32_t format_major() const { return format_major_; }
    // VRAM que pide un bloque: sus pesos más su memoria de trabajo en los máximos que
    // declara el HNF (§8 de HNFV10.md). 0 si el bloque no existe o no la declara.
    uint64_t block_vram_bytes(BlockID block) const {
        return block < HNF_BLOCK_COUNT ? block_vram_[block] : 0;
    }
    // Solo la memoria de trabajo: lo que ocupa un bloque cuyos pesos se quedan en RAM.
    uint64_t block_working_bytes(BlockID block) const {
        return block < HNF_BLOCK_COUNT ? block_working_[block] : 0;
    }
    // Lo que la torre visual gasta de VRAM de verdad. Con la torre en RAM (por defecto;
    // HELIOS_VISION_MMAP=0 la sube entera) sus pesos se
    // quedan en el HNF mapeado y a la gráfica solo sube una fase cada vez, a una ventana
    // pequeña: lo que ocupa es su memoria de trabajo más esa ventana. El reparto contaba
    // también los pesos, y con el 26B a 40.960 dejaba fuera la visión por 1 GB que no gasta
    // en cuanto el escritorio pedía unos cientos de megas (2026-11-14).
    static constexpr uint64_t kVisionStageBytes = 64ull << 20;
    static bool vision_mmap_requested() {
        return vision_in_ram_requested();
    }
    uint64_t vision_vram_bytes() const {
        const uint64_t total = block_vram_[BLOCK_VISION];
        if (total == 0 || !vision_mmap_requested() || !has_gemma4_vision_config_) return total;
        return total - block_weight_[BLOCK_VISION] + kVisionStageBytes;
    }
    // ¿Este tensor se queda en RAM en vez de subir a la gráfica? Es la misma regla que
    // aplica la carga (tabla de embeddings de solo consulta, con HELIOS_EMBED_MMAP o
    // HELIOS_EMBED_IN_RAM). Quien reparte VRAM antes de cargar tiene que preguntarlo:
    // contarla como VRAM dejaba fuera la torre visual del E4B por 1,6 GB que no ocupa.
    static bool embed_offload_requested() {
        // Por defecto van a RAM; HELIOS_EMBED_IN_RAM=0 las deja en VRAM.
        const char* mmap_env = getenv("HELIOS_EMBED_MMAP");
        return embeddings_in_ram_requested() || (mmap_env && *mmap_env == '1');
    }
    bool tensor_lives_in_host_ram(const TensorEntry& entry) const {
        // Con caché de expertos, los expertos de un MoE quedan fuera de la VRAM y allí solo
        // está la caché (expert_cache.hpp). Lo decide la colocación del modelo.
        if (is_cached_expert(entry)) return true;
        if (host_ram_filter_ && host_ram_filter_(entry)) return true;
        if (is_ngram_table(entry)) return true;
        return embed_offload_requested() &&
               entry.name.find("token_embedding") != std::string::npos &&
               detail::embedding_is_lookup_only(entry, tensors_);
    }
    // La tabla de n-gramas del Qwen4 (unos 160 millones de filas de 128 en el 35B): de cada
    // token se leen 16 filas, así que nunca sube a la VRAM. Va mapeada del fichero y la CPU
    // copia las filas de cada llamada a un búfer anclado pequeño (kernels::PleStaging), que
    // las pide al sistema todas de golpe. En Linux con HMM la GPU podría leer el mapeo ella
    // misma (HELIOS_PLE_TABLA=gpu, el valor por defecto hasta el 2026-12-20), pero cada fila
    // que no está en la caché de disco es un fallo de página que trae mucho más de lo que
    // pide: con texto nuevo leía ~15 veces más del disco y el decode iba a la mitad.
    // HELIOS_PLE_TABLA=anclada la ancla entera donde no hay HMM: sin esperas, pero 11 GB no
    // entran en el tope de memoria compartida de Windows con 32 GB.
    static bool is_ngram_table(const TensorEntry& entry) {
        static constexpr char kSuffix[] = ".ple.ngram_table.weight";
        constexpr size_t n = sizeof(kSuffix) - 1;
        return entry.name.size() >= n && entry.name.compare(entry.name.size() - n, n, kSuffix) == 0;
    }
    // En Windows y en modo disco las filas se leen con lectura directa (FileRows): un mapeo del fichero
    // frena las de los expertos. En Linux no, y el mapeo va algo mejor (menos de un 1 %).
    // HELIOS_PLE_TABLA=directa|mapeada fuerzan una u otra.
    enum class NgramTable { Cpu, Gpu, Pinned, Direct, Mapped };
    static NgramTable ngram_table_mode() {
        const char* value = getenv("HELIOS_PLE_TABLA");
        if (!value) return NgramTable::Cpu;
        const std::string mode(value);
        if (mode == "anclada") return NgramTable::Pinned;
        if (mode == "gpu") return NgramTable::Gpu;
        if (mode == "directa") return NgramTable::Direct;
        if (mode == "mapeada") return NgramTable::Mapped;
        return NgramTable::Cpu;
    }
    // Un tensor de expertos de un MoE que va con caché de expertos.
    bool is_cached_expert(const TensorEntry& entry) const {
        return expert_cache_slots_ > 0 && entry.name.find(".moe.experts.") != std::string::npos;
    }
    // Huecos por capa de la caché de expertos con la que se va a cargar; 0 es sin caché.
    void set_expert_cache_slots(uint32_t slots) { expert_cache_slots_ = slots; }
    uint32_t expert_cache_slots() const { return expert_cache_slots_; }
    // Dónde se dejan esos expertos (host_ram.hpp). Con Reserva el cargador no los lee:
    // registra el tensor sin datos y la caché los trae del fichero a la VRAM y a la
    // reserva. Con Fichero se mapean; con Completa se anclan enteros.
    void set_expert_memory(ExpertMemory mode) { expert_memory_ = mode; }
    ExpertMemory expert_memory() const { return expert_memory_; }
    // ¿Calcula la CPU los que no están en VRAM? (solo con Mapeo)
    // Modo disco: la RAM que toca a los expertos de todas las capas, y cuántas capas son.
    void set_expert_ram(uint64_t bytes, uint32_t layers) { expert_ram_bytes_ = bytes; expert_layers_ = layers; }
    uint64_t expert_ram_bytes() const { return expert_ram_bytes_; }
    uint32_t expert_layers() const { return expert_layers_; }
    void set_expert_cpu(bool on) { expert_cpu_ = on; }
    bool expert_cpu() const { return expert_cpu_; }
    // HELIOS_EXPERTOS_CACHE fuerza los huecos (0 la prohíbe). Sin ella, -1: la colocación
    // usa la caché solo si el modelo no cabe entero, con los más huecos que entren.
    static int expert_cache_request() {
        const char* slots = getenv("HELIOS_EXPERTOS_CACHE");
        return slots && *slots ? std::max(0, std::atoi(slots)) : -1;
    }
    uint64_t file_size() const { return file_size_; }
    const std::string& file_path() const { return file_path_; }
    // Plantilla de chat guardada en el HNFv10, si la trae (bytes UTF-8 exactos).
    const std::string& chat_template() const { return chat_template_; }
    // LoRA de la cabeza guardada en el HNFv10 (head_lora.hpp); tamaño 0 si no trae.
    struct LoraResource { std::string name; uint64_t offset = 0, size = 0; };
    const LoraResource& lora() const { return lora_; }
    
    // Default config (text/primary model)
    const ModelConfig& config() const { return config_; }

    // Gemma 4 keeps authoritative per-layer geometry in the GM4X extension.
    bool has_gemma4_config() const { return has_gemma4_config_; }
    const Gemma4Config& gemma4_config() const { return gemma4_config_; }
    bool has_gemma4_vision_config() const { return has_gemma4_vision_config_; }
    const Gemma4VisionConfig& gemma4_vision_config() const {
        return gemma4_vision_config_;
    }
    const std::string& last_error() const { return last_error_; }
    
    // Config por bloque específico (para multimodal)
    const ModelConfig& config_for_block(BlockID block_id) const {
        auto it = block_configs_.find(block_id);
        if (it != block_configs_.end()) {
            return it->second;
        }
        return config_;  // Fallback to default
    }
    
    // Check if block has specific config
    bool has_config_for_block(BlockID block_id) const {
        return block_configs_.find(block_id) != block_configs_.end();
    }
    
    const std::vector<TensorEntry>& tensors() const { return tensors_; }
    
    // Block info from file
    const BlockEntry& block(uint32_t id) const { return blocks_[id]; }
    bool has_block(uint32_t id) const { return blocks_[id].size > 0; }
    
    // Block state (loaded/unloaded)
    const BlockState& block_state(BlockID id) const { return block_states_[id]; }
    
    // Get tensors for a specific block
    std::vector<const TensorEntry*> tensors_for_block(BlockID block_id) const;
    std::vector<const TensorEntry*> tensors_for_block(const std::string& block_name) const;

    // Read a tensor payload without loading it into VRAM. Validators use this
    // for scalar contracts such as Gemma 4's learned clipping bounds.
    bool read_tensor_data(const TensorEntry& entry, void* output, size_t bytes) const;
    
    // ========================================
    // TOKENIZER (multi-domain)
    // ========================================
    
    // Get tokenizer for specific domain (default: "text")
    // Loads lazily from cached HTF data
    const HTFTokenizer* tokenizer(const std::string& domain = "text") const;
    HTFTokenizer* tokenizer(const std::string& domain = "text");
    bool has_tokenizer(const std::string& domain = "text") const;
    
    // List available tokenizer domains
    std::vector<std::string> tokenizer_domains() const;
    
    // ========================================
    // DEBUG
    // ========================================
    
    void print_info() const;
    void print_tensors() const;
    void print_loaded_blocks() const;
    
private:
    friend class MappedWeightPipeline;

    // File handle (kept open for block loading)
    std::string file_path_;
    mutable std::ifstream file_;
    BulkReader bulk_;   // en Windows, los pesos; abierto solo durante load_block, con file_ cerrado
    
    // Metadata
    BlockEntry blocks_[HNF_BLOCK_COUNT];
    uint32_t format_major_ = 0;
    uint64_t block_vram_[HNF_BLOCK_COUNT] = {};
    uint64_t block_working_[HNF_BLOCK_COUNT] = {};
    uint64_t block_weight_[HNF_BLOCK_COUNT] = {};
    uint64_t file_size_ = 0;
    uint32_t expert_cache_slots_ = 0;
    ExpertMemory expert_memory_ = ExpertMemory::Completa;
    bool expert_cpu_ = false;
    uint64_t expert_ram_bytes_ = 0;
    uint32_t expert_layers_ = 0;
    std::string chat_template_;
    LoraResource lora_;
    ModelConfig config_;                                    // Default/text config
    std::unordered_map<BlockID, ModelConfig> block_configs_; // Per-block configs
    Gemma4Config gemma4_config_;
    bool has_gemma4_config_ = false;
    Gemma4VisionConfig gemma4_vision_config_;
    bool has_gemma4_vision_config_ = false;
    std::string last_error_;
    std::vector<TensorEntry> tensors_;
    
    // Tokenizer (multi-domain support)
    mutable std::unordered_map<std::string, HTFTokenizer> tokenizers_;
    std::vector<uint8_t> htf_data_;  // Cached HTF blob for lazy loading
    bool htf_loaded_ = false;
    std::function<bool(const TensorEntry&)> tensor_filter_;
    std::function<bool(const TensorEntry&)> host_ram_filter_;
    
    // Block loading state
    BlockState block_states_[HNF_BLOCK_COUNT];
    
    // Internal methods
    // HNFv10 (src/hnf/hnf10.hpp): rellena bloques, tensores y configuración desde sus componentes.
    bool open_hnf10(std::ifstream& f);
    bool read_execution_hints(std::ifstream& f);

    // Configuración binaria (TNIH, GM4X, GM4V)
    bool read_execution_hints_binary(std::ifstream& f);
    bool parse_execution_hints_binary(const uint8_t* data, size_t size);
    bool parse_gemma4_extension(const uint8_t* data, size_t size,
                                const ExecutionHintsBin& hints,
                                const TextModelConfigBin& text_config);
    bool parse_gemma4_vision_extension(const uint8_t* data, size_t size,
                                       const ExecutionHintsBin& hints,
                                       const VisionModelConfigBin& vision_config);
    // Single generic version — no duplicated apply per block
    void apply_text_config_bin(const TextModelConfigBin& cfg, ModelConfig& target);
    void apply_vision_config_bin(const VisionModelConfigBin& cfg);
    
    DTypeID dtype_from_string(const std::string& s) const;
    BlockID block_id_from_name(const std::string& name) const;
    
    // Un tramo del fichero a la RAM: directo si se puede y, si no, por `f`.
    bool read_bytes(std::ifstream& f, uint64_t offset, void* destination, size_t bytes);

    // Load tensors to GPU
    bool load_tensors(std::ifstream& f, Engine& engine);
    // Fusiones opcionales de q/k/v y gate/up. HELIOS_FUSE_QKV conserva la
    // compatibilidad historica; HELIOS_FUSE_GATE_UP permite separarlas.
    void fuse_qkv_weights(Engine& engine, BlockState& state);
    void fuse_gemma4_weights(Engine& engine, BlockState& state);
    bool concat_tensors(Engine& engine, BlockState& state,
                        const std::vector<std::string>& partes,
                        const std::string& destino);

    bool load_tensor(std::ifstream& f, const TensorEntry& entry, 
                     TensorRegistry& registry);

    // Single-window backend used by MappedWeightPipeline when double buffering
    // is disabled. It is generic over block and canonical tensor prefix.
    bool stage_mapped_prefix(BlockID block_id, Engine& engine,
                             const std::string& prefix,
                             cudaStream_t stream = nullptr);
    bool unstage_mapped_prefix(BlockID block_id, Engine& engine);
    bool release_mapped_staging(BlockID block_id, Engine& engine);
    
    // Load single block's tensors
    bool load_block_tensors(BlockID block_id, Engine& engine);
    // Torre visual de Gemma 4: mapeada del fichero o en un solo bloque de VRAM
    // (hnf_loader_vision.cpp).
    bool load_vision_mapped(BlockID block_id, Engine& engine);
    bool load_vision_contiguous(BlockID block_id, Engine& engine);
    
    // Load tokenizer from BLOCK_TOKENIZER
    void load_tokenizer();
};

// ============================================================================
// CONVENIENCE FUNCTION
// ============================================================================

// Load HNF file into engine
inline bool load_hnf(const std::string& path, Engine& engine) {
    HnfLoader loader;
    return loader.load(path, engine);
}

} // namespace helios
