// argmax en cada posición por la sesión normal: la misma carga que helios_runtime
// (colocación, caché de expertos, tabla de n-gramas), así que vale para un MoE que no
// cabe en la gráfica. Lee ids separados por espacios o comas y escribe
// "posición<TAB>argmax" por línea; la predicción de i es el token i+1.
//
//     argmax_sesion <modelo.hnf> <ids> <salida.tsv> [<ids> <salida.tsv> ...]
//
// Con ARGMAX_LOGITS=<salida.npy> guarda además los logits (float32, [posiciones, vocabulario]) desde
// la posición ARGMAX_DESDE (0 por defecto), para compare_forced.py; solo con un fichero de ids. Así se
// mide la fidelidad de un MoE que no cabe en la gráfica (el Qwen4: tools/quant_bench/README.md).
// Con ARGMAX_MTP=<salida.tsv> y un Qwen4 con capa MTP, tras cada token un paso del MTP con el
// siguiente: «posición, el más probable del modelo y la propuesta del MTP» (los dos, del i+2).
#include "src/inference_session.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4 || argc % 2) {
        fprintf(stderr, "uso: argmax_sesion <modelo.hnf> <ids> <salida.tsv> [<ids> <salida.tsv> ...]\n");
        return 1;
    }
    const char* logits_path = getenv("ARGMAX_LOGITS");
    if (logits_path && argc != 4) {
        fprintf(stderr, "ARGMAX_LOGITS va con un solo fichero de ids\n");
        return 1;
    }
    const uint32_t from = getenv("ARGMAX_DESDE") ? uint32_t(atoi(getenv("ARGMAX_DESDE"))) : 0;
    helios::InferenceSession::Config cfg;
    cfg.hnf_path = argv[1];
    cfg.max_seq_len = getenv("ARGMAX_CTX") ? uint32_t(atoi(getenv("ARGMAX_CTX"))) : 2048;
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
        FILE* npy = nullptr;
        size_t rows = 0;
        const auto on_logits = [&](uint32_t, const std::vector<float>& row) {
            if (!npy) {
                // Cabecera de .npy v1.0, rellena hasta un múltiplo de 64 con el salto de línea al final.
                npy = fopen(logits_path, "wb");
                if (!npy) throw std::runtime_error(std::string("no se puede escribir ") + logits_path);
                std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                                     std::to_string(ids.size() - from) + ", " + std::to_string(row.size()) + "), }";
                while ((10 + header.size() + 1) % 64) header += ' ';
                header += '\n';
                const uint16_t len = uint16_t(header.size());
                fwrite("\x93NUMPY\x01\x00", 1, 8, npy);
                fwrite(&len, 2, 1, npy);
                fwrite(header.data(), 1, header.size(), npy);
            }
            fwrite(row.data(), sizeof(float), row.size(), npy);
            ++rows;
        };
        // ARGMAX_MTP=<salida.tsv>: con un Qwen4 con capa MTP, su propuesta tras cada token.
        const char* mtp_path = getenv("ARGMAX_MTP");
        std::vector<int32_t> mtp;
        std::function<void(uint32_t, const std::vector<float>&)> save;
        if (logits_path) save = on_logits;
        const auto am = s.argmax_each(ids, from, save, mtp_path ? &mtp : nullptr);
        if (npy) {
            fclose(npy);
            fprintf(stderr, "%s: logits de %zu posiciones en %s\n", argv[a], rows, logits_path);
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        FILE* f = fopen(argv[a + 1], "wb");
        if (!f) { fprintf(stderr, "no se puede escribir %s\n", argv[a + 1]); return 1; }
        for (size_t i = 0; i < am.size(); ++i) fprintf(f, "%zu\t%d\n", i, am[i]);
        fclose(f);
        if (mtp_path) {
            // posición, el más probable del modelo en i+1 y la propuesta del MTP (los dos predicen el i+2).
            FILE* g = fopen(mtp_path, "wb");
            if (!g) { fprintf(stderr, "no se puede escribir %s\n", mtp_path); return 1; }
            size_t hits = 0;
            for (size_t i = 0; i < mtp.size(); ++i) {
                fprintf(g, "%zu\t%d\t%d\n", i, am[i + 1], mtp[i]);
                hits += am[i + 1] == mtp[i];
            }
            fclose(g);
            fprintf(stderr, "%s: MTP %zu propuestas, %.1f %% igual que el modelo\n", argv[a], mtp.size(),
                    mtp.empty() ? 0.0 : 100.0 * hits / mtp.size());
        }
        fprintf(stderr, "%s: %zu posiciones en %.1f s (%llu lecturas de expertos de la RAM)\n",
                argv[a], am.size(), secs, (unsigned long long)s.expert_ram_reads());
    }
    return 0;
}
