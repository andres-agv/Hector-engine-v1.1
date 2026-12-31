// htf_tokenizer_encode.cpp
// Codificar (reparto por tipo, SentencePiece, WordPiece), decodificar y consultas
// de vocabulario. El BPE está en htf_tokenizer_bpe.cpp.

#include "htf_tokenizer.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

// ============================================================================
// ENCODE
// ============================================================================

std::vector<int32_t> HTFTokenizer::encode(const std::string& text,
                                           bool add_bos,
                                           bool add_eos) const {
    std::vector<int32_t> ids;
    
    if (add_bos && bos_id_) {
        ids.push_back(*bos_id_);
    }
    
    std::vector<int32_t> text_ids;
    
    switch (encoding_type_) {
        case EncodingType::BPE:
            text_ids = encode_bpe(text);
            break;
        case EncodingType::SENTENCEPIECE:
            text_ids = encode_sentencepiece(text);
            break;
        case EncodingType::UNIGRAM:
            // Sin puntuaciones (un HTF anterior a ellas) no hay forma de elegir la partición.
            if (unigram_scores_.empty()) throw std::runtime_error("el tokenizer Unigram no trae puntuaciones: reconvierte el modelo");
            text_ids = encode_unigram(text);
            break;
        case EncodingType::WORDPIECE:
            text_ids = encode_wordpiece(text);
            break;
        default:
            text_ids = encode_bpe(text);
    }
    
    ids.insert(ids.end(), text_ids.begin(), text_ids.end());
    
    if (add_eos && eos_id_) {
        ids.push_back(*eos_id_);
    }
    
    return ids;
}

std::vector<int32_t> HTFTokenizer::encode_sentencepiece(const std::string& text) const {
    std::vector<int32_t> ids;
    
    // Greedy longest-match tokenization
    size_t i = 0;
    while (i < text.size()) {
        std::string best_match;
        size_t best_len = 0;
        
        // Try all lengths from current position
        for (size_t end = std::min(i + 50, text.size()); end > i; end--) {
            std::string substr = text.substr(i, end - i);
            
            // Handle SentencePiece space prefix
            if (i == 0 || (i > 0 && text[i-1] == ' ')) {
                std::string sp_substr = "\xE2\x96\x81" + substr;  // ▁ (U+2581)
                // Remove leading space if present
                if (!substr.empty() && substr[0] == ' ') {
                    sp_substr = "\xE2\x96\x81" + substr.substr(1);
                }
                if (vocab_.find(sp_substr) != vocab_.end()) {
                    best_match = sp_substr;
                    best_len = end - i;
                    break;
                }
            }
            
            if (vocab_.find(substr) != vocab_.end()) {
                best_match = substr;
                best_len = end - i;
                break;
            }
        }
        
        if (!best_match.empty()) {
            ids.push_back(vocab_.at(best_match));
            i += best_len;
        } else {
            // Single character or unknown
            std::string ch(1, text[i]);
            auto it = vocab_.find(ch);
            if (it != vocab_.end()) {
                ids.push_back(it->second);
            } else if (unk_id_) {
                ids.push_back(*unk_id_);
            }
            i++;
        }
    }
    
    return ids;
}

std::vector<int32_t> HTFTokenizer::encode_wordpiece(const std::string& text) const {
    std::vector<int32_t> ids;
    
    // Split by spaces
    std::vector<std::string> words;
    std::string current;
    for (char c : text) {
        if (c == ' ') {
            if (!current.empty()) {
                words.push_back(current);
                current.clear();
            }
        } else {
            current += c;
        }
    }
    if (!current.empty()) {
        words.push_back(current);
    }
    
    for (size_t w = 0; w < words.size(); w++) {
        const std::string& word = words[w];
        
        // Add space token between words
        if (w > 0) {
            auto it = vocab_.find(" ");
            if (it != vocab_.end()) {
                ids.push_back(it->second);
            }
        }
        
        // Check if whole word exists
        auto it = vocab_.find(word);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
            continue;
        }
        
        // WordPiece tokenization
        size_t i = 0;
        while (i < word.size()) {
            std::string best_match;
            size_t best_len = 0;
            
            for (size_t end = word.size(); end > i; end--) {
                std::string substr = word.substr(i, end - i);
                if (i > 0) {
                    substr = "##" + substr;  // Continuation prefix
                }
                
                if (vocab_.find(substr) != vocab_.end()) {
                    best_match = substr;
                    best_len = end - i;
                    break;
                }
            }
            
            if (!best_match.empty()) {
                ids.push_back(vocab_.at(best_match));
                i += best_len;
            } else {
                if (unk_id_) {
                    ids.push_back(*unk_id_);
                }
                i++;
            }
        }
    }
    
    return ids;
}

// ============================================================================
// DECODE
// ============================================================================

std::string HTFTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string text;
    
    for (int32_t id : ids) {
        auto it = vocab_inv_.find(id);
        if (it != vocab_inv_.end()) {
            const std::string& token = it->second;
            if (byte_fallback_ && token.size() == 6 &&
                token.compare(0, 3, "<0x") == 0 && token[5] == '>') {
                const auto hex_value = [](char c) -> int {
                    if (c >= '0' && c <= '9') return c - '0';
                    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                    return -1;
                };
                const int high = hex_value(token[3]);
                const int low = hex_value(token[4]);
                if (high >= 0 && low >= 0) {
                    text.push_back(static_cast<char>((high << 4) | low));
                    continue;
                }
            }
            text += token;
        }
    }
    
    // Byte-level decode (GPT-2 style: unicode codepoints → raw bytes)
    if (byte_level_) {
        text = unicode_to_bytes(text);
    }
    
    if (decoder_type_ == 1 || encoding_type_ == EncodingType::SENTENCEPIECE ||
        encoding_type_ == EncodingType::UNIGRAM) {
        size_t pos = 0;
        const std::string sp_space = "\xE2\x96\x81";  // ▁ (U+2581)
        while ((pos = text.find(sp_space, pos)) != std::string::npos) {
            text.replace(pos, 3, " ");
            pos++;
        }
    }
    
    return text;
}

// ============================================================================
// UTILITIES
// ============================================================================

std::string HTFTokenizer::id_to_token(int32_t id) const {
    auto it = vocab_inv_.find(id);
    if (it != vocab_inv_.end()) {
        return it->second;
    }
    return "";
}

std::optional<int32_t> HTFTokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);
    if (it != vocab_.end()) {
        return it->second;
    }
    return std::nullopt;
}

} // namespace helios
