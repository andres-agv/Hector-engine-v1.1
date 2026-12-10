// MiniCPM5TokenizerTest: el tokenizer de un HNF de MiniCPM5 (vale el sintético) da los ids de transformers.
//
// Su pretokenizador aparta los números en grupos de hasta tres cifras antes de la regex de tipo GPT
// (pre_tokenizer_type 3). Con el de Qwen los partía cifra a cifra: el texto decodificado salía igual,
// pero el modelo recibía los números como nunca los vio y fallaba en HumanEval por leer mal los ejemplos.
// Los ids de abajo son los de transformers con el tokenizer.json de openbmb/MiniCPM5-15B-A2.5B.
#include "hnf_loader.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "uso: test_minicpm5_tokenizer <minicpm5.hnf>\n"); return 2; }
    helios::HnfLoader loader;
    if (!loader.open(argv[1]) || !loader.tokenizer()) { std::fprintf(stderr, "FAIL: no abro %s\n", argv[1]); return 1; }
    const std::string text = "fib(10) 55 and 131, divisible by 11 or 13; year 2026, x=1234567.";
    const std::vector<int32_t> want{73786, 29, 557, 30, 242, 1507, 316, 242, 6509, 33, 40612, 471, 242, 682, 448,
                                    242, 732, 48, 1161, 242, 1734, 43, 33, 769, 50, 5645, 12740, 44, 35};
    const std::vector<int32_t> got = loader.tokenizer()->encode(text, false, false);
    if (got != want) {
        std::fprintf(stderr, "FAIL: %zu ids en vez de %zu:", got.size(), want.size());
        for (int32_t id : got) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
        return 1;
    }
    if (loader.tokenizer()->decode(got) != text) { std::fprintf(stderr, "FAIL: no vuelve al mismo texto\n"); return 1; }
    std::printf("MiniCPM5 tokenizer: %zu ids iguales a transformers\n", got.size());
    return 0;
}
