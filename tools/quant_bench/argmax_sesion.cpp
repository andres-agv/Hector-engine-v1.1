// argmax en cada posición por la sesión normal: la misma carga que helios_runtime
// (colocación, caché de expertos, tabla de n-gramas), así que vale para un MoE que no
// cabe en la gráfica. Lee ids separados por espacios o comas y escribe
// "posición<TAB>argmax" por línea; la predicción de i es el token i+1.
//
//     argmax_sesion <modelo.hnf> <ids> <salida.tsv> [<ids> <salida.tsv> ...]
#include "src/inference_session.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4 || argc % 2) {
        fprintf(stderr, "uso: argmax_sesion <modelo.hnf> <ids> <salida.tsv> [<ids> <salida.tsv> ...]\n");
        return 1;
    }
    helios::InferenceSession::Config cfg;
    cfg.hnf_path = argv[1];
    cfg.max_seq_len = 2048;
    cfg.temperature = 0.0f;
    helios::InferenceSession s;
    std::string error;
    if (!s.load(cfg, &error)) { fprintf(stderr, "no carga: %s\n", error.c_str()); return 1; }
    for (int a = 2; a < argc; a += 2) {
        std::ifstream in(argv[a]);
        std::vector<int32_t> ids;
        std::string tok;
        for (char c; in.get(c);) {
            if (c >= '0' && c <= '9') tok += c;
            else if (!tok.empty()) { ids.push_back(std::stoi(tok)); tok.clear(); }
        }
        if (!tok.empty()) ids.push_back(std::stoi(tok));
        const auto t0 = std::chrono::steady_clock::now();
        const auto am = s.argmax_each(ids);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        FILE* f = fopen(argv[a + 1], "wb");
        if (!f) { fprintf(stderr, "no se puede escribir %s\n", argv[a + 1]); return 1; }
        for (size_t i = 0; i < am.size(); ++i) fprintf(f, "%zu\t%d\n", i, am[i]);
        fclose(f);
        fprintf(stderr, "%s: %zu posiciones en %.1f s (%llu lecturas de expertos de la RAM)\n",
                argv[a], am.size(), secs, (unsigned long long)s.expert_ram_reads());
    }
    return 0;
}
