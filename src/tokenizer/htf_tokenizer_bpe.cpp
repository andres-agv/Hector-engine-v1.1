// htf_tokenizer_bpe.cpp
// BPE: tabla de fusiones, correspondencia byte-Unicode de GPT-2 y codificación
// por trozos con los tokens añadidos aislados antes.

#include "htf_tokenizer.hpp"
#include "htf_pretokenizer.hpp"
#include <cstdio>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace helios {

namespace {

// Hash for pair<int32_t, int32_t>
inline uint64_t pair_hash(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
}

using htf_text::nfc;
using htf_text::pretokenize_byte_level;
using htf_text::pretokenize_o200k;
using htf_text::pretokenize_digits3;

} // namespace

bool HTFTokenizer::parse_merges(const uint8_t* data, size_t offset, uint32_t count) {
    merges_.clear();
    merges_.reserve(count);
    merge_priority_.clear();
    
    for (uint32_t i = 0; i < count; i++) {
        // Format: [id1:u32][id2:u32]
        int32_t id1 = *reinterpret_cast<const int32_t*>(data + offset);
        int32_t id2 = *reinterpret_cast<const int32_t*>(data + offset + 4);
        
        merges_.emplace_back(id1, id2);
        merge_priority_[pair_hash(id1, id2)] = i;
        
        offset += 8;
    }
    
    return true;
}

// ============================================================================
// BYTE-LEVEL ENCODING (GPT-2 style)
// ============================================================================

void HTFTokenizer::build_byte_encoder() {
    byte_to_unicode_.clear();
    unicode_to_byte_.clear();
    
    // GPT-2 byte-level BPE maps bytes to Unicode characters
    // Printable ASCII (33-126) and extended Latin (161-172, 174-255) map directly
    // Other bytes (0-32, 127-160, 173) map to Unicode 256+
    
    std::vector<bool> direct(256, false);
    for (int i = 33; i < 127; i++) direct[i] = true;     // '!' to '~'
    for (int i = 161; i < 173; i++) direct[i] = true;    // Extended Latin
    for (int i = 174; i < 256; i++) direct[i] = true;    // More extended
    
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (direct[b]) {
            // Direct mapping: byte -> same codepoint
            byte_to_unicode_[static_cast<uint8_t>(b)] = static_cast<uint32_t>(b);
        } else {
            // Map to Unicode 256+ (Ġ, Ċ, etc.)
            byte_to_unicode_[static_cast<uint8_t>(b)] = 256 + n;
            n++;
        }
    }
    
    // Build reverse mapping
    for (auto& [byte, code] : byte_to_unicode_) {
        unicode_to_byte_[code] = byte;
    }
}

void HTFTokenizer::build_byte_decoder() {
    // Already built in build_byte_encoder via unicode_to_byte_
}

std::string HTFTokenizer::bytes_to_unicode(const std::string& text) const {
    std::string result;
    for (unsigned char c : text) {
        auto it = byte_to_unicode_.find(c);
        if (it != byte_to_unicode_.end()) {
            uint32_t code = it->second;
            // Encode as UTF-8
            if (code < 0x80) {
                result += static_cast<char>(code);
            } else if (code < 0x800) {
                result += static_cast<char>(0xC0 | (code >> 6));
                result += static_cast<char>(0x80 | (code & 0x3F));
            } else if (code < 0x10000) {
                result += static_cast<char>(0xE0 | (code >> 12));
                result += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
                result += static_cast<char>(0x80 | (code & 0x3F));
            }
        } else {
            // Fallback: use byte directly
            result += static_cast<char>(c);
        }
    }
    return result;
}

std::string HTFTokenizer::unicode_to_bytes(const std::string& text) const {
    std::vector<uint8_t> bytes;
    
    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = text[i];
        uint32_t code;
        
        // Decode UTF-8 to codepoint
        if ((c & 0x80) == 0) {
            code = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0) {
            code = (c & 0x1F) << 6;
            if (i + 1 < text.size()) code |= (text[i+1] & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            code = (c & 0x0F) << 12;
            if (i + 1 < text.size()) code |= (text[i+1] & 0x3F) << 6;
            if (i + 2 < text.size()) code |= (text[i+2] & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0) {
            code = (c & 0x07) << 18;
            if (i + 1 < text.size()) code |= (text[i+1] & 0x3F) << 12;
            if (i + 2 < text.size()) code |= (text[i+2] & 0x3F) << 6;
            if (i + 3 < text.size()) code |= (text[i+3] & 0x3F);
            i += 4;
        } else {
            code = c;
            i += 1;
        }
        
        // Find in decoder map
        auto it = unicode_to_byte_.find(code);
        if (it != unicode_to_byte_.end()) {
            bytes.push_back(it->second);
        } else {
            // Direct byte (should not happen in well-formed input)
            bytes.push_back(static_cast<uint8_t>(code & 0xFF));
        }
    }
    
    return std::string(bytes.begin(), bytes.end());
}

std::vector<int32_t> HTFTokenizer::encode_bpe(const std::string& text) const {
    std::vector<int32_t> ids;

    // Added tokens are isolated before normalization/BPE.  This is essential
    // for Gemma 4 control markers such as <|turn> and <channel|>.
    // Each token's next occurrence is searched again only once pos passes it:
    // there is none in [old pos, found), so it is still the first from pos.
    std::vector<size_t> next_found(added_tokens_.size(), 0);
    std::vector<char> searched(added_tokens_.size(), 0);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_pos = std::string::npos;
        const AddedToken* next_token = nullptr;
        for (size_t t = 0; t < added_tokens_.size(); ++t) {
            const auto& token = added_tokens_[t];
            if (token.content.empty()) continue;
            if (!searched[t] || (next_found[t] != std::string::npos && next_found[t] < pos)) {
                next_found[t] = text.find(token.content, pos);
                searched[t] = 1;
            }
            const size_t found = next_found[t];
            if (found == std::string::npos) continue;
            if (next_token == nullptr || found < next_pos ||
                (found == next_pos && token.content.size() > next_token->content.size())) {
                next_pos = found;
                next_token = &token;
            }
        }

        if (next_token == nullptr) {
            auto tail = encode_bpe_segment(text.substr(pos));
            ids.insert(ids.end(), tail.begin(), tail.end());
            break;
        }
        if (next_pos > pos) {
            auto prefix = encode_bpe_segment(text.substr(pos, next_pos - pos));
            ids.insert(ids.end(), prefix.begin(), prefix.end());
        }
        ids.push_back(next_token->id);
        pos = next_pos + next_token->content.size();
    }

    return ids;
}

void HTFTokenizer::set_segment_cache(bool enabled) const {
    std::lock_guard<std::mutex> lock(segment_cache_.mutex);
    segment_cache_.enabled = enabled;
    segment_cache_.ids.clear();
    segment_cache_.bytes = 0;
}

size_t HTFTokenizer::segment_cache_hits() const {
    std::lock_guard<std::mutex> lock(segment_cache_.mutex);
    return segment_cache_.hits;
}

std::vector<int32_t> HTFTokenizer::encode_bpe_segment(const std::string& text) const {
    // Short pieces are cheap; long ones (whole messages) pay O(n * merges).
    constexpr size_t kMinBytes = 128;
    constexpr size_t kMaxBytes = size_t{64} << 20;
    if (text.size() < kMinBytes) return encode_bpe_segment_uncached(text);
    {
        std::lock_guard<std::mutex> lock(segment_cache_.mutex);
        if (segment_cache_.enabled) {
            auto it = segment_cache_.ids.find(text);
            if (it != segment_cache_.ids.end()) {
                ++segment_cache_.hits;
                return it->second;
            }
        }
    }
    auto ids = encode_bpe_segment_uncached(text);
    std::lock_guard<std::mutex> lock(segment_cache_.mutex);
    if (!segment_cache_.enabled) return ids;
    const size_t cost = text.size() + ids.size() * sizeof(int32_t);
    if (segment_cache_.bytes + cost > kMaxBytes) {
        segment_cache_.ids.clear();
        segment_cache_.bytes = 0;
    }
    if (segment_cache_.ids.emplace(text, ids).second) segment_cache_.bytes += cost;
    return ids;
}

std::vector<int32_t> HTFTokenizer::encode_bpe_segment_uncached(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;

    std::string processed = text;
    if (normalizer_type_ == 1) {
        const std::string metaspace = "\xE2\x96\x81";
        size_t pos = 0;
        while ((pos = processed.find(' ', pos)) != std::string::npos) {
            processed.replace(pos, 1, metaspace);
            pos += metaspace.size();
        }
    }
    if (add_prefix_space_ && !processed.empty() && processed.front() != ' ') {
        processed.insert(processed.begin(), ' ');
    }
    if (byte_level_) {
        // Byte-level BPE (Qwen2/Qwen3, GPT style) only merges inside the pieces
        // of its split regex, after NFC. Merging across pieces gave other ids.
        // pre_tokenizer_type 2: la regex de tipo o200k (Inkling 2); 3: los números de tres en tres y
        // luego la de Qwen (MiniCPM5). Esos dos no llevan normalizador: sin NFC.
        const bool own = pre_tokenizer_type_ == 2 || pre_tokenizer_type_ == 3;
        const std::string normalized = own ? processed : nfc(processed);
        const std::vector<std::string> pieces = pre_tokenizer_type_ == 2 ? pretokenize_o200k(normalized)
                                              : pre_tokenizer_type_ == 3 ? pretokenize_digits3(normalized)
                                                                         : pretokenize_byte_level(normalized);
        for (const std::string& piece : pieces) merge_piece(bytes_to_unicode(piece), ids);
        return ids;
    }
    merge_piece(processed, ids);
    return ids;
}

void HTFTokenizer::merge_piece(const std::string& processed, std::vector<int32_t>& out) const {
    std::vector<int32_t> ids;
    
    // Tokenize each character initially
    std::vector<std::string> tokens;
    for (size_t i = 0; i < processed.size(); ) {
        // Handle UTF-8
        unsigned char c = processed[i];
        size_t char_len = 1;
        if ((c & 0xE0) == 0xC0) char_len = 2;
        else if ((c & 0xF0) == 0xE0) char_len = 3;
        else if ((c & 0xF8) == 0xF0) char_len = 4;
        
        tokens.push_back(processed.substr(i, char_len));
        i += char_len;
    }
    
    // Convert initial symbols to IDs, using the model's <0xNN> vocabulary for
    // Unicode symbols absent from the direct vocabulary.
    for (const auto& t : tokens) {
        auto it = vocab_.find(t);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
        } else if (byte_fallback_) {
            for (unsigned char byte : t) {
                char fallback[7];
                std::snprintf(fallback, sizeof(fallback), "<0x%02X>", byte);
                auto byte_it = vocab_.find(fallback);
                ids.push_back(byte_it != vocab_.end()
                    ? byte_it->second
                    : unk_id_.value_or(0));
            }
        } else if (unk_id_) {
            ids.push_back(*unk_id_);
        }
    }
    
    if (merges_.empty()) {
        out.insert(out.end(), ids.begin(), ids.end());
        return;
    }
    
    // Apply BPE merges
    while (ids.size() > 1) {
        // Find best merge
        int32_t best_priority = static_cast<int32_t>(merges_.size());
        size_t best_idx = 0;
        bool found = false;
        
        for (size_t i = 0; i < ids.size() - 1; i++) {
            uint64_t h = pair_hash(ids[i], ids[i+1]);
            auto it = merge_priority_.find(h);
            if (it != merge_priority_.end() && it->second < best_priority) {
                best_priority = it->second;
                best_idx = i;
                found = true;
            }
        }
        
        if (!found) break;
        
        // Hugging Face BPE replaces every non-overlapping occurrence of the
        // selected pair before choosing the next-ranked pair.
        const int32_t left = ids[best_idx];
        const int32_t right = ids[best_idx + 1];
        std::string merged = vocab_inv_.at(left) + vocab_inv_.at(right);
        auto it = vocab_.find(merged);
        if (it != vocab_.end()) {
            std::vector<int32_t> next;
            next.reserve(ids.size());
            for (size_t i = 0; i < ids.size();) {
                if (i + 1 < ids.size() && ids[i] == left && ids[i + 1] == right) {
                    next.push_back(it->second);
                    i += 2;
                } else {
                    next.push_back(ids[i]);
                    ++i;
                }
            }
            ids = std::move(next);
        } else {
            break;
        }
    }
    
    out.insert(out.end(), ids.begin(), ids.end());
}

} // namespace helios
