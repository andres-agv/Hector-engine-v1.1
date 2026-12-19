// Los logits de todas las posiciones de unos textos con un HNF de la familia Qwen3.5 (o del Qwen4
// MoE), capa a capa como qwen35_refine: con una sola capa en la GPU 0 cada vez, así que sirve para
// modelos que no caben enteros. Es para medir la distancia entre dos versiones de un modelo (KL),
// no para generar.
//
// uso: qwen35_logits modelo.hnf textos/ salida/ [--doc 1024] [--decode 1]
//
// Cada capa pasa cada documento de golpe, como un prefill. Con --decode 1 lo pasa token a token
// con la caché, como al generar: da lo mismo (comprobado con el Qwen 3.5 9B, KL frente a
// transformers igual a la del motor entero token a token) y tarda unas 6 veces más.
//
// Cada .txt de textos/ es un documento: se tokeniza con el tokenizer del propio HNF y se toman sus
// primeros --doc tokens; si al lado hay un <nombre>.ids (tokens separados por comas), se usan esos
// tal cual, para comparar con logits sacados de otra parte con los mismos tokens. Por cada uno escribe salida/<nombre>.npy, los logits en FP16 con forma
// [tokens, vocabulario], y salida/<nombre>.ids, los tokens separados por comas.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen35_refine/capa.hpp"
#include "refine/comprobar.hpp"
#include "kernels.hpp"

using namespace helios;
using namespace helios::qwen35_refine;
using refine::check;

namespace {

constexpr uint32_t HEAD_ROWS = 64;     // filas de logits por tanda: [64, V] en FP16 son ~32 MB

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void write_npy_fp16(const fs::path& path, const std::vector<half>& data, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f2', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "), }";
    while ((10 + header.size() + 1) % 64) header += ' ';
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t length = uint16_t(header.size());
    out.write(reinterpret_cast<const char*>(&length), 2);
    out << header;
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(half)));
    if (!out) throw std::runtime_error("no pude escribir " + path.string());
}

// La norma final y la cabeza: los tensores que no son de ninguna capa.
struct HeadDevice {
    Engine engine;
    HnfLoader loader;
    GraphBuilder builder;

    ArchDescriptor arch;

    // probe_architecture no ve la cabeza (no la carga): aquí sí está, y sin ella se usaría el
    // embedding, que el cargador deja en la RAM.
    HeadDevice(const std::string& path, const ArchDescriptor& probed, uint32_t max_doc)
        : engine(engine_config()), arch(probed) {
        kernels::register_all_kernels(engine);
        if (!loader.open(path)) throw std::runtime_error(loader.last_error());
        loader.set_tensor_filter([](const TensorEntry& tensor) {
            return tensor.block == "text_model" && tensor.name.find(".layer") == std::string::npos;
        });
        if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error(loader.last_error());
        if (!engine.tensors().get(arch.prefix + ".lm_head.weight"))
            throw std::runtime_error("la cabeza va atada al embedding: esta herramienta no la sabe pasar");
        arch.lm_head_name = "lm_head.weight";
        builder.allocate_scratch(engine, loader.config(), arch, 1, max_doc);
    }
    void set_rows(uint32_t rows) {
        for (const std::string& name : engine.tensors().names()) {
            if (name.rfind("_s.", 0) != 0 || name == "_s.logits") continue;
            TensorInfo* t = engine.tensors().get(name);
            if (t && t->shape.size() == 3) t->shape[1] = rows;
        }
    }
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 4) {
        std::cerr << "uso: qwen35_logits modelo.hnf textos/ salida/ [--doc 1024]\n";
        return 2;
    }
    const fs::path model_path = argv[1], texts_dir = argv[2], out_dir = argv[3];
    uint32_t max_doc = 1024;
    bool decode = false;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "--doc") max_doc = uint32_t(std::atoi(argv[i + 1]));
        else if (flag == "--decode") decode = std::atoi(argv[i + 1]) != 0;
        else throw std::runtime_error("opción desconocida " + flag);
    }
    fs::create_directories(out_dir);
    const auto start = std::chrono::steady_clock::now();

    std::string layer_types;
    const ArchDescriptor arch = probe_architecture(model_path.string(), layer_types);
    HnfLoader meta;
    if (!meta.open(model_path.string())) throw std::runtime_error(meta.last_error());
    const ModelConfig config = meta.config();
    const HTFTokenizer* tokenizer = meta.tokenizer("text");
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(texts_dir))
        if (entry.path().extension() == ".txt") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    Calibration texts;
    for (const auto& file : files) {
        std::vector<int32_t> ids;
        fs::path given = file;
        given.replace_extension(".ids");
        if (fs::exists(given)) {
            std::ifstream in(given);
            std::string item;
            while (std::getline(in, item, ',')) ids.push_back(std::atoi(item.c_str()));
        } else {
            ids = tokenizer->encode(refine::read_text(file), false, false);
        }
        if (ids.size() > max_doc) ids.resize(max_doc);
        texts.names.push_back(file.stem().string());
        texts.tokens += ids.size();
        texts.ids.push_back(std::move(ids));
    }
    if (texts.ids.empty()) throw std::runtime_error("no hay .txt en " + texts_dir.string());
    const uint32_t layers = config.num_hidden_layers();
    std::cerr << texts.ids.size() << " textos, " << texts.tokens << " tokens; " << layers << " capas" << std::endl;

    std::vector<half> hidden = embed_calibration(model_path.string(), arch, texts);
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const auto layer_start = std::chrono::steady_clock::now();
        LayerDevice device(model_path.string(), layer, false, arch, max_doc);
        std::vector<half> next;
        if (decode) run_layer_stepwise(device, config, arch, layer, texts, hidden, next);
        else run_layer(device, config, arch, layer, texts, hidden, next, nullptr);
        hidden.swap(next);
        std::cerr << "capa " << layer << ": " << seconds_since(layer_start) << " s" << std::endl;
    }

    HeadDevice head(model_path.string(), arch, max_doc);
    Engine& engine = head.engine;
    const size_t H = config.hidden_size(), V = config.vocab_size();
    const size_t width = arch.has_hc() ? size_t(arch.hc_count) * H : H;
    const char* const in_name = arch.has_hc() ? "_s.hc" : "_s.hidden";
    engine.tensors().allocate_and_register("logits_rows", {1, HEAD_ROWS, uint32_t(V)}, dtype::FP16());
    size_t row = 0;
    for (size_t d = 0; d < texts.ids.size(); ++d) {
        const uint32_t n = uint32_t(texts.ids[d].size());
        head.set_rows(n);
        check(cudaMemcpy(engine.tensors().at(in_name).ptr, hidden.data() + row * width, size_t(n) * width * 2,
                         cudaMemcpyHostToDevice), "subir estados");
        engine.execute(head.builder.build_final_norm_only(config, head.arch, n));
        std::vector<half> logits(size_t(n) * V);
        for (uint32_t first = 0; first < n; first += HEAD_ROWS) {
            const uint32_t rows = std::min(HEAD_ROWS, n - first);
            engine.execute(head.builder.build_logits_rows(head.arch, first, rows, "logits_rows"));
            engine.sync();
            check(cudaMemcpy(logits.data() + size_t(first) * V, engine.tensors().at("logits_rows").ptr, size_t(rows) * V * 2,
                             cudaMemcpyDeviceToHost), "bajar logits");
        }
        write_npy_fp16(out_dir / (texts.names[d] + ".npy"), logits, n, V);
        std::ofstream ids(out_dir / (texts.names[d] + ".ids"));
        for (size_t i = 0; i < n; ++i) ids << (i ? "," : "") << texts.ids[d][i];
        row += n;
    }
    std::cerr << "logits de " << texts.ids.size() << " textos en " << out_dir.string() << ", " << seconds_since(start) << " s"
              << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "qwen35_logits: " << e.what() << std::endl;
    return 1;
}
