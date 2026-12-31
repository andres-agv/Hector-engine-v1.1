// htf_tokenizer_unigram.cpp
// Unigram (el de SentencePiece que lleva UMT5): la partición de cada palabra con más puntuación.
//
// Como `tokenizers` con el tokenizer.json de UMT5: los espacios seguidos se juntan en uno, cada
// espacio pasa a ▁, se antepone uno si el texto no empieza por él y cada palabra (su ▁ y lo que
// sigue) se parte por separado. Los caracteres que no están en el vocabulario valen la puntuación
// mínima menos 10 y los seguidos dan un solo token desconocido. Las marcas especiales escritas en el
// texto (`</s>`, `<extra_id_0>`…) no se apartan antes de partir, como sí hace `tokenizers`.

#include "htf_tokenizer.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace helios {
namespace {

constexpr const char* kSpace = "\xE2\x96\x81";   // ▁
constexpr double kUnknownPenalty = 10.0;

size_t utf8_bytes(unsigned char lead) {
    return lead < 0x80 ? 1 : (lead >> 5) == 0x6 ? 2 : (lead >> 4) == 0xE ? 3 : (lead >> 3) == 0x1E ? 4 : 1;
}

}  // namespace

std::vector<int32_t> HTFTokenizer::encode_unigram(const std::string& text) const {
    std::vector<int32_t> ids;
    if (text.empty()) return ids;
    std::string mapped;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != ' ') mapped += text[i];
        else if (i == 0 || text[i - 1] != ' ') mapped += kSpace;
    }
    if (mapped.compare(0, 3, kSpace) != 0) mapped.insert(0, kSpace);
    for (size_t begin = 0; begin < mapped.size();) {
        size_t end = mapped.find(kSpace, begin + 3);
        if (end == std::string::npos) end = mapped.size();
        unigram_word(mapped.substr(begin, end - begin), ids);
        begin = end;
    }
    return ids;
}

void HTFTokenizer::unigram_word(const std::string& word, std::vector<int32_t>& out) const {
    struct Node { double score = 0.0; size_t from = std::string::npos; int32_t id = -1; };
    const int32_t unknown = unk_id_.value_or(0);
    const double unknown_score = unigram_min_score_ - kUnknownPenalty;
    std::vector<Node> best(word.size() + 1);
    best[0].from = 0;
    const auto offer = [&](size_t from, size_t to, double score, int32_t id) {
        // A igualdad se queda el primero, como `tokenizers`.
        if (best[to].from == std::string::npos || score > best[to].score) best[to] = Node{score, from, id};
    };
    for (size_t at = 0; at < word.size();) {
        const size_t step = std::min(utf8_bytes(static_cast<unsigned char>(word[at])), word.size() - at);
        bool single = false;
        for (size_t len = step; at + len <= word.size() && len <= unigram_max_bytes_;) {
            const auto it = vocab_.find(word.substr(at, len));
            if (it != vocab_.end()) {
                offer(at, at + len, best[at].score + unigram_scores_[size_t(it->second)], it->second);
                single = single || len == step;
            }
            if (at + len == word.size()) break;
            len += std::min(utf8_bytes(static_cast<unsigned char>(word[at + len])), word.size() - at - len);
        }
        if (!single) offer(at, at + step, best[at].score + unknown_score, unknown);
        at += step;
    }
    std::vector<int32_t> reversed;
    for (size_t at = word.size(); at > 0; at = best[at].from) {
        const int32_t id = best[at].id;
        if (id == unknown && !reversed.empty() && reversed.back() == unknown) continue;
        reversed.push_back(id);
    }
    out.insert(out.end(), reversed.rbegin(), reversed.rend());
}

}  // namespace helios
