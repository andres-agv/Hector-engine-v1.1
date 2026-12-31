// hnf_loader.cpp
// Apertura de un HNFv10, metadatos, tokenizer, consultas y volcados de depuración.
// El resto del cargador va por partes: hnf_loader_blocks.cpp (bloques),
// hnf_loader_placement.cpp (dónde va cada tensor), hnf_loader_vision.cpp (torre
// visual), hnf_loader_fuse.cpp (fusiones), hnf_loader_hints.cpp y
// hnf_loader_gemma4.cpp (configuración binaria).

#include "hnf_loader.hpp"
#include "gemma4_vision_validator.hpp"
#include "hnf10.hpp"
#include <iostream>
#include <iomanip>
#include <cstring>
#include <algorithm>
#include <map>
#include <set>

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
    lora_ = LoraResource{};
    const hnf10::Component* text = nullptr;
    std::map<uint32_t, std::string> block_of;   // id de componente -> nombre de bloque de sus tensores
    std::set<uint32_t> skipped;                 // componentes opcionales que el motor no carga
    std::map<uint32_t, BlockID> settings_of;    // id de componente -> bloque cuya configuración ajustan sus propiedades
    for (const auto& c : contents.components) {
        uint32_t block = HNF_BLOCK_COUNT;
        switch (c.kind) {
            case hnf10::TEXT: block = BLOCK_TEXT_MODEL; text = &c; block_of[c.id] = "text_model"; break;
            case hnf10::VISION: block = BLOCK_VISION; block_of[c.id] = "vision"; settings_of[c.id] = BLOCK_VISION; break;
            case hnf10::AUDIO: block = BLOCK_AUDIO; block_of[c.id] = "audio"; settings_of[c.id] = BLOCK_AUDIO; break;
            case hnf10::DIFFUSION: block = BLOCK_DIFFUSION; block_of[c.id] = "diffusion"; break;
            case hnf10::AUTOENCODER: block = BLOCK_AUTOENCODER; block_of[c.id] = "autoencoder"; break;
            case hnf10::DRAFT: block = BLOCK_DRAFT; block_of[c.id] = "draft"; break;   // sus propiedades, con las del texto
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
            case hnf10::LORA:
                if (lora_.size != 0) { last_error_ = "HNFv10: dos LoRA en el fichero: " + c.name; return false; }
                lora_ = LoraResource{c.name, c.offset, c.size};
                continue;
            default:
                if (c.required) { last_error_ = "HNFv10: el motor aún no carga componentes de tipo " + std::to_string(c.kind) + " (" + c.name + ")"; return false; }
                skipped.insert(c.id);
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
        if (skipped.count(t.component)) continue;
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
    // Propiedades: las de un componente de visión o audio ajustan la configuración de ese bloque;
    // las demás, la del texto. Solo campos que el binario no trae para ese bloque (una autoridad).
    for (const auto& p : contents.properties) {
        ConfigValue value;
        switch (p.type) {
            case 1: value = p.boolean; break;
            case 2: value = p.integer; break;
            case 3: value = p.real; break;
            case 4: value = p.text; break;
            default: continue;
        }
        const auto own = settings_of.find(p.component);
        if (own != settings_of.end()) {
            ModelConfig& target = block_configs_[own->second];
            if (target.has(p.key)) { last_error_ = "HNFv10: " + p.key + " está dos veces en la configuración de " + block_name(own->second); return false; }
            target.set(p.key, value);
            continue;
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
    if (name == "draft") return BLOCK_DRAFT;
    return BLOCK_RESERVED_1;
}

bool embeddings_in_ram_requested() {
    const char* value = std::getenv("HELIOS_EMBED_IN_RAM");
    return !value || value[0] != '0';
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
    if (s == "hq31_g16") return dtype::HQ31G16();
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
    if (s == "nvfp4") return dtype::NVFP4();
    if (s == "mxfp8") return dtype::MXFP8();
    if (s == "fq4_g256") return dtype::FQ4G256();
    if (s == "int8") return dtype::INT8();
    if (s == "int32") return dtype::INT32();
    return DTYPE_INVALID;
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
