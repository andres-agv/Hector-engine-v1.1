// FLUX.2 [klein] en el motor frente a la referencia de tools/flux2/flux2_ref.py.
//
//     flux2_dump <modelo.hnf> <carpeta de la referencia>
//
// Toma los ids del prompt de la referencia (input_ids.npy con attention_mask.npy), los pasa por el
// codificador del motor y compara cada capa que se concatena (text_layerK.npy) y el resultado
// (prompt_embeds.npy): error relativo ‖motor − ref‖ / ‖ref‖ en los tokens reales y en los de
// relleno por separado, y el máximo absoluto. Deja lo del motor en <carpeta>/motor/.
#include "engine.hpp"
#include "flux2_text_encoder.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;
namespace fs = std::filesystem;

namespace {

// npy de numpy, little-endian, C-order: float32 o int64, de una o dos dimensiones.
struct Npy { std::vector<double> data; size_t rows = 0, cols = 1; };

Npy read_npy(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("no abro " + path.string());
    char magic[8];
    in.read(magic, 8);
    uint16_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 2);
    std::string header(header_len, ' ');
    in.read(header.data(), header_len);
    const bool f4 = header.find("'<f4'") != std::string::npos, i8 = header.find("'<i8'") != std::string::npos;
    if ((!f4 && !i8) || header.find("'fortran_order': False") == std::string::npos) throw std::runtime_error(path.string() + ": npy no admitido");
    const size_t open = header.find('(', header.find("shape")), close = header.find(')', open);
    std::vector<size_t> shape;
    std::string dims = header.substr(open + 1, close - open - 1);
    for (size_t at = 0; at < dims.size();) {
        const size_t comma = dims.find(',', at);
        const std::string item = dims.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (item.find_first_of("0123456789") != std::string::npos) shape.push_back(std::stoull(item));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    Npy out;
    out.rows = shape.empty() ? 1 : shape[0];
    for (size_t i = 1; i < shape.size(); ++i) out.cols *= shape[i];
    const size_t count = out.rows * out.cols;
    out.data.resize(count);
    if (f4) {
        std::vector<float> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 4);
        for (size_t i = 0; i < count; ++i) out.data[i] = raw[i];
    } else {
        std::vector<int64_t> raw(count);
        in.read(reinterpret_cast<char*>(raw.data()), count * 8);
        for (size_t i = 0; i < count; ++i) out.data[i] = double(raw[i]);
    }
    if (!in) throw std::runtime_error(path.string() + ": corto");
    return out;
}

void write_npy(const fs::path& path, const std::vector<float>& data, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t len = uint16_t(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out.write(header.data(), header.size());
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * 4);
}

// Error relativo y máximo absoluto de las filas [from, to) de las columnas [c0, c0 + width).
void compare(const char* what, const std::vector<float>& mine, size_t mine_cols, size_t c0, const Npy& ref, size_t real) {
    for (int part = 0; part < 2; ++part) {
        const size_t from = part == 0 ? 0 : real, to = part == 0 ? real : ref.rows;
        if (from == to) continue;
        double diff = 0, norm = 0, worst = 0;
        for (size_t r = from; r < to; ++r) {
            for (size_t c = 0; c < ref.cols; ++c) {
                const double a = mine[r * mine_cols + c0 + c], b = ref.data[r * ref.cols + c];
                diff += (a - b) * (a - b);
                norm += b * b;
                worst = std::max(worst, std::fabs(a - b));
            }
        }
        std::printf("  %-16s %-8s %4zu filas: error relativo %.5f, máximo absoluto %.4g\n", what, part == 0 ? "reales" : "relleno",
                    to - from, std::sqrt(diff / std::max(norm, 1e-30)), worst);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> <carpeta de flux2_ref.py>" << std::endl;
        return 1;
    }
    try {
        const fs::path ref = argv[2];
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no abro el HNF: " + loader.last_error());
        if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error("no cargo el codificador: " + loader.last_error());
        const ModelConfig config = loader.config();

        const Npy ids_npy = read_npy(ref / "input_ids.npy"), mask = read_npy(ref / "attention_mask.npy");
        size_t real = 0;
        for (double m : mask.data) real += m != 0;
        std::vector<int32_t> ids;
        for (size_t i = 0; i < real; ++i) ids.push_back(int32_t(ids_npy.data[i]));

        Flux2TextEncoder encoder;
        encoder.prepare(engine, config);
        if (ids_npy.rows != encoder.tokens()) throw std::runtime_error("la referencia no tiene text_max_tokens tokens");
        const uint32_t used = encoder.encode(engine, config, ids);
        // El relleno de la referencia tiene que ser el mismo que pone el motor.
        for (size_t i = real; i < ids_npy.rows; ++i) {
            if (int64_t(ids_npy.data[i]) != config.get<int64_t>("text_pad_token_id", -1)) throw std::runtime_error("la referencia rellena con otro token");
        }

        const size_t rows = encoder.tokens(), cols = encoder.width(), hidden = cols / encoder.layers().size();
        std::vector<half> raw(rows * cols);
        cudaMemcpy(raw.data(), engine.tensors().get(encoder.output())->ptr, raw.size() * sizeof(half), cudaMemcpyDeviceToHost);
        std::vector<float> mine(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) mine[i] = __half2float(raw[i]);
        std::printf("codificador: %u tokens reales de %zu, capas", used, rows);
        for (uint32_t l : encoder.layers()) std::printf(" %u", l);
        std::printf("\n");
        for (size_t k = 0; k < encoder.layers().size(); ++k) {
            const std::string name = "text_layer" + std::to_string(encoder.layers()[k]);
            compare(name.c_str(), mine, cols, k * hidden, read_npy(ref / (name + ".npy")), used);
        }
        compare("prompt_embeds", mine, cols, 0, read_npy(ref / "prompt_embeds.npy"), used);
        fs::create_directories(ref / "motor");
        write_npy(ref / "motor" / "prompt_embeds.npy", mine, rows, cols);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
