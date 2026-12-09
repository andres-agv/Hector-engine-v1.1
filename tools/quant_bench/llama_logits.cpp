// Logits de llama.cpp en cada puesto de una secuencia de ids, para comparar un GGUF (por ejemplo, el
// Q4_K_M de Unsloth) con la misma referencia que el motor: mismos ids, el texto forzado y las mismas
// medidas (compare_forced.py).
//
//     llama_logits <modelo.gguf> <ids.txt> <salida.npy> [capas en la GPU]
//
// ids.txt son los ids separados por espacios (sin BOS: se pasan tal cual). La salida es un .npy en
// float32 de [puestos, vocabulario]. Los expertos de un MoE van en la CPU y lo demás en la GPU: la
// velocidad da igual, lo que cuenta es que el modelo quepa.
//
// No entra en el CMake del motor: se compila contra una copia de llama.cpp ya compilada.
//
//     LLAMA=~/Documentos/GitHub/llama.cpp
//     g++ -O2 -std=c++17 -Wno-deprecated-declarations tools/quant_bench/llama_logits.cpp \
//         -I$LLAMA/include -I$LLAMA/ggml/include \
//         -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin -o build/llama_logits
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void write_npy(const std::string& path, const std::vector<float>& values, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t length = uint16_t(header.size());
    f.write(reinterpret_cast<const char*>(&length), 2);
    f.write(header.data(), std::streamsize(header.size()));
    f.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(float)));
    if (!f) throw std::runtime_error("no pude escribir " + path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "uso: %s <modelo.gguf> <ids.txt> <salida.npy> [capas en la GPU]\n", argv[0]);
        return 2;
    }
    try {
        std::vector<llama_token> ids;
        {
            std::ifstream in(argv[2]);
            for (long id; in >> id;) ids.push_back(llama_token(id));
        }
        if (ids.empty()) throw std::runtime_error("no hay ids en " + std::string(argv[2]));
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = argc > 4 ? std::atoi(argv[4]) : 999;
        // Los expertos (tensores *_exps) en la RAM.
        static llama_model_tensor_buft_override overrides[] = {{"_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
        mp.tensor_buft_overrides = overrides;
        llama_model* model = llama_model_load_from_file(argv[1], mp);
        if (!model) throw std::runtime_error("no pude cargar " + std::string(argv[1]));
        const int n = int(ids.size());
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = uint32_t(n + 16);
        // Todo en una tanda, que llama.cpp parte en pasos de LLAMA_UBATCH (512 por defecto, como él): con
        // un paso de 604 tokens, mul_mat_q daba «invalid argument» con el Q4_K_M de Inkling 2.
        cp.n_batch = uint32_t(n);
        cp.n_ubatch = uint32_t(std::min(n, std::getenv("LLAMA_UBATCH") ? std::atoi(std::getenv("LLAMA_UBATCH")) : 512));
        // Los expertos se calculan en la CPU, donde están. Con tandas grandes llama.cpp los subiría a la GPU
        // (op offload), y ese camino da «invalid argument» en mul_mat_id con los expertos NVFP4 de Inkling 2
        // en una Ada (2026-12-09).
        cp.op_offload = false;
        llama_context* ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("no pude crear el contexto");
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            batch.token[i] = ids[size_t(i)];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n;
        if (llama_decode(ctx, batch) != 0) throw std::runtime_error("llama_decode falló");
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::vector<float> out(size_t(n) * size_t(vocab));
        for (int i = 0; i < n; ++i) std::memcpy(out.data() + size_t(i) * vocab, llama_get_logits_ith(ctx, i), size_t(vocab) * 4);
        write_npy(argv[3], out, size_t(n), size_t(vocab));
        std::printf("%d puestos, vocabulario de %d: %s\n", n, vocab, argv[3]);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llama_logits: %s\n", e.what());
        return 1;
    }
}
