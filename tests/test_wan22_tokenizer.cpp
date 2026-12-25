// Wan22TokenizerTest: el tokenizer Unigram (UMT5) de un HNF de Wan 2.2 da los ids de `tokenizers`.
//
// Los ids de abajo son los del tokenizer.json de Wan-AI/Wan2.2-T2V-A14B-Diffusers. Con un segundo
// argumento, además, todos los de un fichero de líneas «ids separados por espacios<TAB>texto». El
// primero puede ser también el HTF suelto (.htf).
#include "hnf_loader.hpp"
#include "htf_tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "uso: test_wan22_tokenizer <wan22.hnf|umt5.htf> [ids.txt]\n"); return 2; }
    helios::HnfLoader loader;
    helios::HTFTokenizer loose;
    const std::string path = argv[1];
    const helios::HTFTokenizer* tokenizer = nullptr;
    if (path.size() > 4 && path.substr(path.size() - 4) == ".htf") {
        if (loose.load_file(path)) tokenizer = &loose;
    } else if (loader.open(path)) {
        tokenizer = loader.tokenizer();
    }
    if (!tokenizer) { std::fprintf(stderr, "FAIL: no abro el tokenizer de %s\n", argv[1]); return 1; }
    std::vector<std::pair<std::string, std::vector<int32_t>>> cases{
        {"A red fox walks through a snowy forest at sunrise, the camera follows it, photograph",
         {320, 4062, 273, 56209, 14869, 281, 3311, 289, 45540, 313, 58545, 367, 8239, 82848, 275, 312, 5823, 93851, 681, 275, 273, 152496, 1}},
        {"Primer plano: ¿qué hay en la caja? ¡Una niña ríe! 4K, 24 fps, f/1.8",
         {53826, 21155, 283, 2075, 16290, 1273, 299, 298, 40592, 318, 7289, 60434, 85214, 123541, 292, 332, 273, 285, 629, 275, 273, 278, 285,
          273, 54682, 275, 960, 295, 277, 274, 288, 1}},
        {"一只熊猫在竹林里吃竹子，电影感，浅景深。",
         {273, 858, 9457, 47720, 14985, 869, 22190, 5061, 3263, 23201, 22190, 1310, 356, 31111, 2006, 356, 30096, 6015, 4172, 310, 1}},
        // Los desconocidos seguidos dan un solo token.
        {"emoji 🦊🔥 y un símbolo raro ⸮ꙮ𐍈𐍈", {156081, 273, 249165, 67366, 345, 325, 117471, 94577, 273, 3, 1}},
        {"a  b   c", {289, 748, 618, 1}},
    };
    if (argc > 2) {
        std::ifstream in(argv[2]);
        for (std::string line; std::getline(in, line);) {
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::vector<int32_t> ids;
            std::istringstream numbers(line.substr(0, tab));
            for (int32_t id; numbers >> id;) ids.push_back(id);
            cases.emplace_back(line.substr(tab + 1), ids);
        }
    }
    int failed = 0;
    for (const auto& [text, want] : cases) {
        const std::vector<int32_t> got = tokenizer->encode(text, false, true);
        if (got == want) continue;
        if (++failed > 5) continue;
        std::fprintf(stderr, "FAIL: «%s»\n  da", text.c_str());
        for (int32_t id : got) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n  y es");
        for (int32_t id : want) std::fprintf(stderr, " %d", id);
        std::fprintf(stderr, "\n");
    }
    if (failed) { std::fprintf(stderr, "FAIL: %d de %zu textos\n", failed, cases.size()); return 1; }
    std::printf("tokenizer de Wan 2.2: %zu textos con los ids de referencia\n", cases.size());
    return 0;
}
