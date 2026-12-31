// htf_tokenizer_domains.cpp
// Lectura de los dominios de texto (HTF v1.2 y v1.3) y de código de un HTF.

#include "htf_tokenizer.hpp"
#include <iostream>
#include <string>
#include <vector>

namespace helios {

namespace {

// Lo que ocupa una entrada del vocabulario, con su puntuación (score = 1) y el relleno a 4 bytes.
size_t vocab_entry_bytes(const uint8_t* entry) {
    const size_t bytes = 8 + *reinterpret_cast<const uint16_t*>(entry + 4) + (entry[7] == 1 ? sizeof(double) : 0);
    return (bytes + 3) & ~size_t(3);
}

}  // namespace

// ============================================================================
// TEXT DOMAIN PARSING
// ============================================================================

bool HTFTokenizer::parse_text_domain(const uint8_t* data, const HTFDomain& domain) {
    // Dispatch based on version
    if (is_htf_v13_) {
        return parse_text_domain_v13(data, domain);
    }
    
    // HTF v1.2: JSON config
    // Text domain data structure:
    // [config_size:u32][config_json][vocab_count:u32][vocab...][merges_count:u32][merges...]
    
    size_t offset = domain.data_offset;
    size_t end = domain.data_offset + domain.data_size;
    
    // Read config size
    if (offset + 4 > end) return false;
    uint32_t config_size = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
    // Parse config JSON
    if (offset + config_size > end) return false;
    if (!parse_config(data, offset, config_size)) {
        std::cerr << "HTFTokenizer: Failed to parse config" << std::endl;
    }
    offset += config_size;
    
    // Align to 4 bytes
    offset = (offset + 3) & ~3;
    
    // Read vocab count
    if (offset + 4 > end) return false;
    uint32_t vocab_count = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
    // Parse vocab
    if (!parse_vocab(data, offset, vocab_count)) {
        std::cerr << "HTFTokenizer: Failed to parse vocab" << std::endl;
        return false;
    }
    
    // Skip to after vocab (need to calculate size)
    // Each vocab entry: [id:u32][len:u16][flags:u8][score:u8][token_bytes][padding]
    for (uint32_t i = 0; i < vocab_count && offset < end; i++) {
        if (offset + 8 > end) break;
        offset += vocab_entry_bytes(data + offset);
    }
    
    // Read merges count
    if (offset + 4 <= end) {
        uint32_t merges_count = *reinterpret_cast<const uint32_t*>(data + offset);
        offset += 4;
        
        if (merges_count > 0 && (domain.flags & HTF_FLAG_HAS_MERGES)) {
            parse_merges(data, offset, merges_count);
        }
    }
    
    return true;
}

// ============================================================================
// HTF v1.3 BINARY CONFIG PARSING
// ============================================================================

bool HTFTokenizer::parse_text_domain_v13(const uint8_t* data, const HTFDomain& domain) {
    // HTF v1.3 Text domain data structure:
    // [TextConfigBin:32][added_count:u32][added_tokens × added_count][vocab_count:u32][vocab...][merges_count:u32][merges...]
    
    size_t offset = domain.data_offset;
    size_t end = domain.data_offset + domain.data_size;
    
//    std::cerr << "HTFTokenizer: Parsing domain at offset=" << offset 
//              << ", size=" << domain.data_size << std::endl;
    
    // Parse binary config (32 bytes)
    if (offset + HTF_TEXT_CONFIG_SIZE > end) {
        std::cerr << "HTFTokenizer: Config exceeds domain bounds" << std::endl;
        return false;
    }
    if (!parse_config_v13(data, offset)) {
        std::cerr << "HTFTokenizer: Failed to parse v1.3 config" << std::endl;
        return false;
    }
    offset += HTF_TEXT_CONFIG_SIZE;
    
    // Read added_count from file (u32 after config)
    if (offset + 4 > end) {
        std::cerr << "HTFTokenizer: Added count exceeds bounds" << std::endl;
        return false;
    }
    uint32_t added_count = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
//    std::cerr << "HTFTokenizer: added_count=" << added_count << " (from file)" << std::endl;
    
    // Sanity check
    if (added_count > 10000) {
        std::cerr << "HTFTokenizer: Suspicious added_count=" << added_count << std::endl;
        return false;
    }
    
    // Parse added tokens — collect for later registration (after vocab parse)
    // AddedTokenEntry: [id:u32][content_len:u16][flags:u8][reserved:u8][content:var][padding to 4]
    std::vector<AddedToken> pending_added;
    for (uint32_t i = 0; i < added_count && offset < end; i++) {
        if (offset + 8 > end) {
            std::cerr << "HTFTokenizer: Added token " << i << " exceeds bounds at offset " << offset << std::endl;
            break;
        }
        uint32_t token_id = *reinterpret_cast<const uint32_t*>(data + offset);
        uint16_t content_len = *reinterpret_cast<const uint16_t*>(data + offset + 4);
        uint8_t token_flags = *(data + offset + 6);
        
        // Extract token content string
        std::string token_content;
        if (content_len > 0 && offset + 8 + content_len <= end) {
            token_content = std::string(reinterpret_cast<const char*>(data + offset + 8), content_len);
        }
        
        if (i < 3 || i == added_count - 1) {
//            std::cerr << "HTFTokenizer: Added[" << i << "] id=" << token_id 
//                      << " len=" << content_len << " at offset=" << offset << std::endl;
//        } else if (i == 3) {
//            std::cerr << "HTFTokenizer: ..." << std::endl;
        }
        
        // Collect for registration after vocab parse
        if (!token_content.empty()) {
            pending_added.push_back({token_content, static_cast<int32_t>(token_id), token_flags});
        }
        
        offset += 8 + content_len;
        offset = (offset + 3) & ~3;  // Align to 4
    }
    
//    std::cerr << "HTFTokenizer: After added tokens, offset=" << offset << std::endl;
    
    // Pad to 8 bytes before vocab (as per converter)
    offset = (offset + 7) & ~7;
//    std::cerr << "HTFTokenizer: After padding to 8, offset=" << offset << std::endl;
    
    // Read vocab count
    if (offset + 4 > end) {
        std::cerr << "HTFTokenizer: Vocab count exceeds bounds at offset " << offset << std::endl;
        return false;
    }
    uint32_t vocab_count = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
//    std::cerr << "HTFTokenizer: vocab_count=" << vocab_count << " at offset=" << (offset - 4) << std::endl;
    
    // Sanity check
    if (vocab_count > 1000000) {
        std::cerr << "HTFTokenizer: Suspicious vocab_count=" << vocab_count << ", likely corrupt" << std::endl;
        return false;
    }
    
    // Parse vocab (same format as v1.2)
    if (!parse_vocab(data, offset, vocab_count)) {
        std::cerr << "HTFTokenizer: Failed to parse vocab" << std::endl;
        return false;
    }
    
    // NOW register added tokens (after vocab parse, which calls vocab_.clear())
    added_tokens_ = std::move(pending_added);
    for (const auto& token : added_tokens_) {
        vocab_[token.content] = token.id;
        vocab_inv_[token.id] = token.content;
    }
    
    // Skip to after vocab
    for (uint32_t i = 0; i < vocab_count && offset < end; i++) {
        if (offset + 8 > end) break;
        offset += vocab_entry_bytes(data + offset);
    }
    
    // Read merges count
    if (offset + 4 <= end) {
        uint32_t merges_count = *reinterpret_cast<const uint32_t*>(data + offset);
        offset += 4;
        
//        std::cerr << "HTFTokenizer: merges_count=" << merges_count << std::endl;
        
        if (merges_count > 0 && merges_count < 1000000 && (domain.flags & HTF_FLAG_HAS_MERGES)) {
            parse_merges(data, offset, merges_count);
        }
    }
    
    // Build byte encoder if needed
    if (byte_level_) {
        build_byte_encoder();
    }
    
    return true;
}

// ============================================================================
// CODE DOMAIN PARSING (simpler layout - no added_tokens)
// ============================================================================

bool HTFTokenizer::parse_code_domain(const uint8_t* data, const HTFDomain& domain) {
    // CODE domain layout en HTF v1.3:
    // [TextDomainConfigBin:32][CodeDomainConfigBin:32][added_count:u32][added_tokens...][vocab_count:u32][vocab...]
    // 
    // Note: CODE tiene DOS configs! 64 bytes total antes de added_count
    
    size_t offset = domain.data_offset;
    size_t end = domain.data_offset + domain.data_size;
    
//    std::cerr << "HTFTokenizer: Parsing CODE domain at offset=" << offset 
//              << ", size=" << domain.data_size << std::endl;
//    
//    // Dump first 80 bytes for debug
//    std::cerr << "HTFTokenizer: CODE first 80 bytes:" << std::endl;
//    std::cerr << "  TextConfig  (0-31): ";
//    for (size_t i = 0; i < 32 && (offset + i) < end; i++) {
//        fprintf(stderr, "%02x ", data[offset + i]);
//    }
//    std::cerr << std::endl;
//    std::cerr << "  CodeConfig (32-63): ";
//    for (size_t i = 32; i < 64 && (offset + i) < end; i++) {
//        fprintf(stderr, "%02x ", data[offset + i]);
//    }
//    std::cerr << std::endl;
//    std::cerr << "  After      (64-79): ";
//    for (size_t i = 64; i < 80 && (offset + i) < end; i++) {
//        fprintf(stderr, "%02x ", data[offset + i]);
//    }
//    std::cerr << std::endl;
    
    // 1. Parse TextDomainConfigBin (32 bytes)
    if (offset + 32 > end) {
        std::cerr << "HTFTokenizer: TextConfig exceeds bounds" << std::endl;
        return false;
    }
    if (!parse_config_v13(data, offset)) {
        std::cerr << "HTFTokenizer: Failed to parse TextConfig" << std::endl;
        return false;
    }
    
    // Get num_added_tokens from TextConfig
    uint16_t num_added_tokens = *reinterpret_cast<const uint16_t*>(data + offset + 20);
    offset += 32;
    
    // 2. Skip CodeDomainConfigBin (32 bytes) - contains FIM tokens etc.
    if (offset + 32 > end) {
        std::cerr << "HTFTokenizer: CodeConfig exceeds bounds" << std::endl;
        return false;
    }
    // Could parse FIM tokens here if needed:
    // uint32_t fim_prefix = *reinterpret_cast<const uint32_t*>(data + offset + 4);
    offset += 32;
    
    // 3. Read added_count (u32)
    if (offset + 4 > end) {
        std::cerr << "HTFTokenizer: added_count exceeds bounds" << std::endl;
        return false;
    }
    uint32_t added_count = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
//    std::cerr << "HTFTokenizer: CODE num_added_tokens=" << num_added_tokens 
//              << " (from config), added_count=" << added_count << " (from file)" << std::endl;
    
    // Use the actual added_count from file (should match num_added_tokens)
    if (added_count > 10000) {
        std::cerr << "HTFTokenizer: Suspicious added_count=" << added_count << std::endl;
        return false;
    }
    
    // 4. Collect added tokens (register after parse_vocab which clears vocab_)
    std::vector<AddedToken> pending_added;
    for (uint32_t i = 0; i < added_count && offset < end; i++) {
        if (offset + 8 > end) break;
        uint32_t token_id = *reinterpret_cast<const uint32_t*>(data + offset);
        uint16_t content_len = *reinterpret_cast<const uint16_t*>(data + offset + 4);
        uint8_t token_flags = *(data + offset + 6);
        
        if (content_len > 0 && offset + 8 + content_len <= end) {
            std::string token_content(reinterpret_cast<const char*>(data + offset + 8), content_len);
            pending_added.push_back({token_content, static_cast<int32_t>(token_id), token_flags});
        }
        
        offset += 8 + content_len;
        offset = (offset + 3) & ~3;
    }
    
    // 5. Pad to 8 before vocab
    offset = (offset + 7) & ~7;
    
    // 6. Read vocab_count
    if (offset + 4 > end) {
        std::cerr << "HTFTokenizer: vocab_count exceeds bounds at offset " << offset << std::endl;
        return false;
    }
    uint32_t vocab_count = *reinterpret_cast<const uint32_t*>(data + offset);
    offset += 4;
    
//    std::cerr << "HTFTokenizer: CODE vocab_count=" << vocab_count << " at offset=" << (offset - 4) << std::endl;
    
    if (vocab_count == 0 || vocab_count > 500000) {
        std::cerr << "HTFTokenizer: Invalid vocab_count=" << vocab_count << std::endl;
        return false;
    }
    
    // 7. Parse vocab
    if (!parse_vocab(data, offset, vocab_count)) {
        std::cerr << "HTFTokenizer: Failed to parse vocab" << std::endl;
        return false;
    }
    
    // 7b. NOW register added tokens
    added_tokens_ = std::move(pending_added);
    for (const auto& token : added_tokens_) {
        vocab_[token.content] = token.id;
        vocab_inv_[token.id] = token.content;
    }
    
    // 8. Skip to merges
    for (uint32_t i = 0; i < vocab_count && offset < end; i++) {
        if (offset + 8 > end) break;
        offset += vocab_entry_bytes(data + offset);
    }
    
    // 9. Merges
    if (offset + 4 <= end) {
        uint32_t merges_count = *reinterpret_cast<const uint32_t*>(data + offset);
        offset += 4;
//        std::cerr << "HTFTokenizer: CODE merges_count=" << merges_count << std::endl;
        if (merges_count > 0 && merges_count < 500000 && (domain.flags & HTF_FLAG_HAS_MERGES)) {
            parse_merges(data, offset, merges_count);
        }
    }
    
    // Build byte encoder
    if (byte_level_) {
        build_byte_encoder();
    }
    
    return true;
}

} // namespace helios
