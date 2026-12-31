// htf_tokenizer.cpp
// Carga de un HTF: cabecera, dominios, configuración (JSON de v1.2 o binaria de
// v1.3) y vocabulario. El resto va en htf_tokenizer_domains.cpp (dominios de texto
// y código), htf_tokenizer_bpe.cpp (fusiones BPE y nivel de byte),
// htf_tokenizer_encode.cpp (codificar y decodificar) y htf_pretokenizer.cpp.

#include "htf_tokenizer.hpp"
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <iostream>

namespace helios {

// ============================================================================
// SIMPLE JSON HELPERS (for config parsing)
// ============================================================================

namespace {

const char* skip_ws(const char* p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

std::string parse_string(const char*& p) {
    if (*p != '"') return "";
    p++;
    std::string result;
    while (*p && *p != '"') {
        if (*p == '\\' && *(p+1)) {
            p++;
            switch (*p) {
                case 'n': result += '\n'; break;
                case 't': result += '\t'; break;
                case 'r': result += '\r'; break;
                case '"': result += '"'; break;
                case '\\': result += '\\'; break;
                default: result += *p;
            }
        } else {
            result += *p;
        }
        p++;
    }
    if (*p == '"') p++;
    return result;
}

int64_t parse_int(const char*& p) {
    char* end;
    int64_t val = strtoll(p, &end, 10);
    p = end;
    return val;
}

bool parse_bool(const char*& p) {
    if (strncmp(p, "true", 4) == 0) { p += 4; return true; }
    if (strncmp(p, "false", 5) == 0) { p += 5; return false; }
    return false;
}

const char* find_key(const char* json, const std::string& key) {
    std::string search = "\"" + key + "\"";
    const char* p = strstr(json, search.c_str());
    if (!p) return nullptr;
    p += search.length();
    p = skip_ws(p);
    if (*p == ':') p++;
    return skip_ws(p);
}

std::string get_string(const char* json, const std::string& key, const std::string& def = "") {
    const char* p = find_key(json, key);
    if (!p || *p != '"') return def;
    return parse_string(p);
}

int64_t get_int(const char* json, const std::string& key, int64_t def = 0) {
    const char* p = find_key(json, key);
    if (!p) return def;
    return parse_int(p);
}

bool get_bool(const char* json, const std::string& key, bool def = false) {
    const char* p = find_key(json, key);
    if (!p) return def;
    return parse_bool(p);
}

} // anonymous namespace

// ============================================================================
// LOADING
// ============================================================================

bool HTFTokenizer::load(const uint8_t* data, size_t size,
                        const std::string& domain,
                        uint32_t target_vocab_size) {
    if (!data || size < HTF_HEADER_SIZE) {
        std::cerr << "HTFTokenizer: Data too small" << std::endl;
        return false;
    }
    
    requested_domain_ = domain;
    target_vocab_size_ = target_vocab_size;
    vocab_.clear();
    vocab_inv_.clear();
    merges_.clear();
    merge_priority_.clear();
    added_tokens_.clear();
    byte_level_ = false;
    byte_fallback_ = false;
    add_prefix_space_ = false;
    add_bos_token_ = false;
    pre_tokenizer_type_ = 0;
    decoder_type_ = 0;
    normalizer_type_ = 0;
    bos_id_.reset();
    eos_id_.reset();
    pad_id_.reset();
    unk_id_.reset();
    
    // Parse header
    if (!parse_header(data, size)) {
        return false;
    }
    
    // Parse domains
    if (!parse_domains(data, size)) {
        return false;
    }
    
    // Build byte encoder/decoder
    build_byte_encoder();
    build_byte_decoder();
    
    return true;
}

bool HTFTokenizer::load_file(const std::string& path,
                              const std::string& domain,
                              uint32_t target_vocab_size) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "HTFTokenizer: Cannot open file: " << path << std::endl;
        return false;
    }
    
    size_t size = f.tellg();
    f.seekg(0);
    
    std::vector<uint8_t> data(size);
    f.read(reinterpret_cast<char*>(data.data()), size);
    
    return load(data.data(), size, domain, target_vocab_size);
}

// ============================================================================
// HEADER PARSING
// ============================================================================

bool HTFTokenizer::parse_header(const uint8_t* data, size_t size) {
    const HTFHeader* header = reinterpret_cast<const HTFHeader*>(data);
    
    // Check for HTF v1.3 (binary config)
    if (header->magic == HTF_MAGIC_V13) {
        is_htf_v13_ = true;
//        std::cerr << "HTFTokenizer: Detected HTF v1.3 (binary config)" << std::endl;
        return true;
    }
    
    // Check for HTF v1.2 (JSON config)
    if (header->magic == HTF_MAGIC_V12) {
        is_htf_v13_ = false;
        return true;
    }
    
    std::cerr << "HTFTokenizer: Invalid magic: 0x" << std::hex << header->magic << std::endl;
    return false;
}

bool HTFTokenizer::parse_domains(const uint8_t* data, size_t size) {
    const HTFHeader* header = reinterpret_cast<const HTFHeader*>(data);
    uint8_t num_domains = header->num_domains;
    
    domains_.clear();
    
    size_t offset = HTF_HEADER_SIZE;
    for (int i = 0; i < num_domains; i++) {
        if (offset + HTF_DOMAIN_ENTRY_SIZE > size) break;
        
        const HTFDomainEntry* entry = reinterpret_cast<const HTFDomainEntry*>(data + offset);
        
        HTFDomain domain;
        domain.type = static_cast<HTFDomainType>(entry->domain_type);
        domain.flags = entry->flags;
        domain.vocab_size = entry->vocab_size;
        domain.data_offset = entry->data_offset;
        domain.data_size = entry->data_size;
        domain.index = i;
        
        domains_.push_back(domain);
        offset += HTF_DOMAIN_ENTRY_SIZE;
    }
    
    // Find requested domain
    HTFDomainType requested_type = HTFDomainType::TEXT;
    if (requested_domain_ == "text") requested_type = HTFDomainType::TEXT;
    else if (requested_domain_ == "code") requested_type = HTFDomainType::CODE;
    else if (requested_domain_ == "cortex") requested_type = HTFDomainType::CORTEX;
    else if (requested_domain_ == "vision") requested_type = HTFDomainType::VISION;
    else if (requested_domain_ == "audio") requested_type = HTFDomainType::AUDIO;
    
    // Find matching domains
    std::vector<HTFDomain*> matching;
    for (auto& d : domains_) {
        if (d.type == requested_type) {
            matching.push_back(&d);
        }
    }
    
    // Cortex fallback: if no CORTEX, use TEXT with largest vocab
    if (matching.empty() && requested_domain_ == "cortex") {
        for (auto& d : domains_) {
            if (d.type == HTFDomainType::TEXT) {
                matching.push_back(&d);
            }
        }
    }
    
    // Code fallback: if no CODE, use TEXT
    if (matching.empty() && requested_domain_ == "code") {
        for (auto& d : domains_) {
            if (d.type == HTFDomainType::TEXT) {
                matching.push_back(&d);
            }
        }
    }
    
    if (matching.empty()) {
        std::cerr << "HTFTokenizer: Domain '" << requested_domain_ << "' not found" << std::endl;
        return false;
    }
    
    // Select domain
    HTFDomain* target = matching[0];
    
    if (matching.size() > 1) {
        // Multiple domains - select by vocab size if specified
        if (target_vocab_size_ > 0) {
            for (auto* d : matching) {
                int diff = std::abs(static_cast<int>(d->vocab_size) - static_cast<int>(target_vocab_size_));
                if (diff < 1000) {
                    target = d;
                    break;
                }
            }
        }
        // For cortex, prefer largest vocab
        if (requested_domain_ == "cortex") {
            for (auto* d : matching) {
                if (d->vocab_size > target->vocab_size) {
                    target = d;
                }
            }
        }
    }
    
    vocab_size_ = target->vocab_size;
    
    // Parse the domain data based on type
    if (target->type == HTFDomainType::TEXT || target->type == HTFDomainType::CORTEX) {
        return parse_text_domain(data, *target);
    } else if (target->type == HTFDomainType::CODE) {
        // CODE domain has simpler layout (no added_tokens)
        return parse_code_domain(data, *target);
    }
    
    // Vision/Audio domains would be handled differently
    std::cerr << "HTFTokenizer: Domain type not yet supported" << std::endl;
    return false;
}

bool HTFTokenizer::parse_config_v13(const uint8_t* data, size_t offset) {
    const HTFTextConfigBin* cfg = reinterpret_cast<const HTFTextConfigBin*>(data + offset);
    
    // Special tokens (-1 means not defined)
    if (cfg->bos_token_id >= 0) bos_id_ = cfg->bos_token_id;
    if (cfg->eos_token_id >= 0) eos_id_ = cfg->eos_token_id;
    if (cfg->pad_token_id >= 0) pad_id_ = cfg->pad_token_id;
    if (cfg->unk_token_id >= 0) unk_id_ = cfg->unk_token_id;
    
    vocab_size_ = cfg->vocab_size;
    
    // Encoding type
    switch (cfg->encoding_type) {
        case 0: encoding_type_ = EncodingType::BPE; break;
        case 1: encoding_type_ = EncodingType::SENTENCEPIECE; break;
        case 2: encoding_type_ = EncodingType::WORDPIECE; break;
        case 3: encoding_type_ = EncodingType::UNIGRAM; break;
        default: encoding_type_ = EncodingType::BPE; break;
    }
    
    // Flags
    byte_level_ = (cfg->flags & 0x01) != 0;
    add_prefix_space_ = (cfg->flags & 0x02) != 0;
    pre_tokenizer_type_ = cfg->pre_tokenizer_type;
    decoder_type_ = cfg->decoder_type;
    add_bos_token_ = (cfg->behaviour_flags & 0x01) != 0;
    normalizer_type_ = cfg->normalizer_type;
    byte_fallback_ = (cfg->model_flags & 0x01) != 0;

    // Compatibility with Gemma 4 HNFs emitted before normalizer_type and
    // model_flags became explicit.  Their 24/25 signature is unambiguous and
    // also lets us neutralize the old vocab-based ByteLevel false positive.
    if (pre_tokenizer_type_ == 1 && decoder_type_ == 1) {
        byte_level_ = false;
        if (normalizer_type_ == 0) normalizer_type_ = 1;
        byte_fallback_ = true;
    }
    
//    std::cerr << "HTFTokenizer: v1.3 config loaded - vocab=" << vocab_size_ 
//              << ", bos=" << (bos_id_.has_value() ? std::to_string(*bos_id_) : "none")
//              << ", eos=" << (eos_id_.has_value() ? std::to_string(*eos_id_) : "none")
//              << std::endl;
    
    return true;
}

bool HTFTokenizer::parse_vocab(const uint8_t* data, size_t offset, uint32_t count) {
    vocab_.clear();
    vocab_inv_.clear();
    vocab_.reserve(count);
    vocab_inv_.reserve(count);
    unigram_scores_.clear();
    unigram_min_score_ = 0.0;
    unigram_max_bytes_ = 0;
    
    for (uint32_t i = 0; i < count; i++) {
        // Format: [id:u32][len:u16][flags:u8][score:u8][token_bytes][puntuación f64, si score = 1]
        uint32_t id = *reinterpret_cast<const uint32_t*>(data + offset);
        uint16_t len = *reinterpret_cast<const uint16_t*>(data + offset + 4);
        // uint8_t flags = *(data + offset + 6);
        const uint8_t score = *(data + offset + 7);
        
        std::string token(reinterpret_cast<const char*>(data + offset + 8), len);
        
        vocab_[token] = id;
        vocab_inv_[id] = token;
        
        offset += 8 + len;
        if (score == 1) {
            double value = 0.0;
            std::memcpy(&value, data + offset, sizeof(value));
            offset += sizeof(value);
            if (id >= unigram_scores_.size()) unigram_scores_.resize(size_t(id) + 1, 0.0);
            unigram_scores_[id] = value;
            unigram_min_score_ = std::min(unigram_min_score_, value);
            unigram_max_bytes_ = std::max(unigram_max_bytes_, size_t(len));
        }
        offset = (offset + 3) & ~3;  // Align to 4 bytes
    }
    
    return true;
}

bool HTFTokenizer::parse_config(const uint8_t* data, size_t offset, size_t size) {
    std::string json(reinterpret_cast<const char*>(data + offset), size);
    const char* j = json.c_str();
    
    // Encoding type
    std::string enc_type = get_string(j, "encoding_type", "bpe");
    if (enc_type == "bpe") encoding_type_ = EncodingType::BPE;
    else if (enc_type == "sentencepiece") encoding_type_ = EncodingType::SENTENCEPIECE;
    else if (enc_type == "wordpiece") encoding_type_ = EncodingType::WORDPIECE;
    else if (enc_type == "unigram") encoding_type_ = EncodingType::UNIGRAM;
    else encoding_type_ = EncodingType::UNKNOWN;
    
    // Byte-level
    byte_level_ = get_bool(j, "byte_level", false);
    add_prefix_space_ = get_bool(j, "add_prefix_space", false);
    byte_fallback_ = get_bool(j, "byte_fallback", false);
    add_bos_token_ = get_bool(j, "add_bos_token", false);
    
    // Special tokens
    int64_t bos = get_int(j, "bos_token_id", -1);
    int64_t eos = get_int(j, "eos_token_id", -1);
    int64_t pad = get_int(j, "pad_token_id", -1);
    int64_t unk = get_int(j, "unk_token_id", -1);
    
    if (bos >= 0) bos_id_ = static_cast<int32_t>(bos);
    if (eos >= 0) eos_id_ = static_cast<int32_t>(eos);
    if (pad >= 0) pad_id_ = static_cast<int32_t>(pad);
    if (unk >= 0) unk_id_ = static_cast<int32_t>(unk);
    
    return true;
}

} // namespace helios
