// tools/qwen35/qwen35_dump.cu
// ============================================================================
// Qwen3.5 capa a capa, token a token, volcando cada salida a .npy
// ============================================================================
//
// Ejecuta un HNF de la familia Qwen3.5 con el camino general del motor, pero capa por capa,
// y deja en disco lo mismo que tools/qwen35/qwen35_ref.py: el embedding, lo que aporta la
// atención de cada capa, la salida de cada capa, la norma final y los logits. Comparando los
// dos volcados se ve en qué capa empieza a apartarse el motor, si se aparta.
//
// Vale también para MiniCPM5 MoE (todas sus capas de atención), contra tools/minicpm5/minicpm5_ref.py.
//
// Vale también para el Qwen4 MoE, contra tools/qwen4/qwen4_ref.py: entonces la salida de cada
// capa son sus corrientes (hc_count × el ancho), «final» es el último mezclador y se vuelca
// además lo que la PLE suma en su capa («pleNN»).
//
//     qwen35_dump <modelo.hnf> <carpeta de salida> <id> [<id> ...]
//
// Con QWEN35_PREFILL=k pasa los k primeros ids de una vez, como el prefill de una sesión, y
// los demás de uno en uno, y solo vuelca los logits de cada paso a prefill_logits.npy (el
// primero es el del token k-1): se comparan con las filas k-1… de los logits de la referencia.
//
// Con QWEN35_FORZAR=<volcado de la referencia> cada capa recibe como entrada la salida de la
// anterior según la referencia (emb y capaNN), con su estado empezado de cero, y vuelca sus
// capaNN y attnNN. Comparado con la referencia da el error de cada capa por sí sola, sin el
// arrastrado de las anteriores: separa un fallo de una capa de un error que el modelo amplifica.
//
// No pasa por InferenceSession: reserva él mismo la caché de las capas de atención y el
// estado de las lineales.

#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"
#include "linear_state.hpp"
#include "qsa_state.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace helios;

namespace {

void need(cudaError_t error, const char* where) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(error));
}

// Un .npy de float32 con forma [filas, columnas].
void write_npy(const std::filesystem::path& path, const std::vector<float>& data, size_t rows, size_t cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "), }";
    while ((10 + header.size() + 1) % 64 != 0) header += ' ';
    header += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t length = static_cast<uint16_t>(header.size());
    f.write(reinterpret_cast<const char*>(&length), 2);
    f.write(header.data(), header.size());
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    if (!f) throw std::runtime_error("no pude escribir " + path.string());
}

// Un .npy de float32 en orden C con forma [filas, columnas], como los de las referencias.
std::vector<float> read_npy(const std::filesystem::path& path, size_t& rows, size_t& cols) {
    std::ifstream f(path, std::ios::binary);
    char magic[10];
    if (!f.read(magic, 10) || std::memcmp(magic, "\x93NUMPY", 6) != 0) throw std::runtime_error("no es un .npy: " + path.string());
    const size_t header_len = uint8_t(magic[8]) | (size_t(uint8_t(magic[9])) << 8);
    std::string header(header_len, ' ');
    f.read(header.data(), header_len);
    if (header.find("'<f4'") == std::string::npos || header.find("False") == std::string::npos) {
        throw std::runtime_error("se espera float32 en orden C: " + path.string());
    }
    const size_t open = header.find('(');
    rows = std::stoul(header.substr(open + 1));
    cols = std::stoul(header.substr(header.find(',', open) + 1));
    std::vector<float> data(rows * cols);
    if (!f.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float))) throw std::runtime_error("corto: " + path.string());
    return data;
}

// Las primeras `count` posiciones de un tensor FP16 del motor, como float.
void grab(Engine& engine, const std::string& name, size_t count, std::vector<float>& out) {
    TensorInfo* t = engine.tensors().get(name);
    if (!t) throw std::runtime_error("no existe el tensor " + name);
    std::vector<half> raw(count);
    need(cudaMemcpy(raw.data(), t->ptr, count * sizeof(half), cudaMemcpyDeviceToHost), "bajar tensor");
    for (half v : raw) out.push_back(__half2float(v));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "uso: " << argv[0] << " <modelo.hnf> <carpeta de salida> <id> [<id> ...]" << std::endl;
        return 1;
    }
    try {
        const std::filesystem::path out_dir = argv[2];
        std::vector<int32_t> ids;
        for (int i = 3; i < argc; ++i) ids.push_back(std::atoi(argv[i]));
        std::filesystem::create_directories(out_dir);

        cudaStream_t stream;
        need(cudaStreamCreate(&stream), "stream");
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        engine_config.stream = stream;
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no abro el HNF: " + loader.last_error());
        // El QSA del Qwen4 solo lo lee el flash decode (graph_blocks.cpp): con indexador, el decode va por él.
        if (loader.config().get<int64_t>("indexer_budget", 0) > 0) engine_config.use_flash_decode = true;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);

        if (!loader.load_block(BLOCK_TEXT_MODEL, engine)) throw std::runtime_error("no cargo el texto: " + loader.last_error());
        const ModelConfig config = loader.config();

        GraphBuilder gb;
        const ArchDescriptor arch = gb.detect_architecture(engine, "text", config);
        // La familia Qwen3.5 y los que van por su camino con MoE (MiniCPM5, todo atención).
        if (!arch.has_linear() && !arch.has_moe()) throw std::runtime_error("este HNF no es de la familia Qwen3.5 ni un MoE del camino general");
        const char* prefill_env = std::getenv("QWEN35_PREFILL");
        const uint32_t prefill = prefill_env ? static_cast<uint32_t>(std::atoi(prefill_env)) : 0;
        if (prefill && (prefill < 2 || prefill > ids.size())) throw std::runtime_error("QWEN35_PREFILL fuera de rango");
        gb.allocate_scratch(engine, config, arch, 1, std::max<uint32_t>(prefill, 1));

        // Caché solo para las capas de atención; estado para las lineales. Todo a cero.
        const std::string prefix = "_dump";
        // QWEN35_BENCH=N: en vez de volcar, N pasos de decode cronometrados (repite los ids).
        const char* bench_env = std::getenv("QWEN35_BENCH");
        const uint32_t bench = bench_env ? static_cast<uint32_t>(std::atoi(bench_env)) : 0;
        const uint32_t max_seq = (bench ? 2 * bench : static_cast<uint32_t>(ids.size())) + 8;
        const uint32_t KVH = config.num_key_value_heads(), HD = config.head_dim();
        const auto zeroed = [&](const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
            engine.tensors().allocate_and_register(name, shape, type);
            TensorInfo* t = engine.tensors().get(name);
            need(cudaMemset(t->ptr, 0, t->size_bytes), "poner a cero");
        };
        uint32_t attention_layers = 0;
        std::vector<std::string> caches;
        // El estado de las capas lineales (y el de la PLE, en el Qwen4), como en una sesión.
        LinearState linear;
        linear.allocate(engine, prefix, arch);
        // El indexador QSA del Qwen4, como en una sesión (qsa_state.hpp).
        QsaState qsa;
        qsa.allocate(engine, prefix, arch, max_seq, std::max<uint32_t>(prefill, 1));
        for (uint32_t l = 0; l < arch.num_layers; ++l) {
            if (arch.is_linear(l)) continue;
            const std::string base = prefix + ".layer" + std::to_string(l);
            zeroed(base + ".k", {1, max_seq, KVH, HD}, dtype::FP16());
            zeroed(base + ".v", {1, max_seq, KVH, HD}, dtype::FP16());
            caches.push_back(base + ".k");
            caches.push_back(base + ".v");
            ++attention_layers;
        }
        engine.tensors().allocate_and_register("input_tokens", {1, std::max<uint32_t>(prefill, 1)}, dtype::INT32());
        std::cerr << arch.num_layers << " capas (" << attention_layers << " de atención, "
                  << arch.num_layers - attention_layers << " lineales), tipos " << arch.layer_types << std::endl;

        // Con torre de visión, la posición de cada token va en tres ejes y la pone la sesión
        // en _s.rope3. Aquí no hay sesión: sin esto la atención giraría todo a la posición 0.
        const auto place = [&](uint32_t position) {
            if (!arch.rope_axes3) return;
            const int32_t row[3] = {int32_t(position), int32_t(position), int32_t(position)};
            need(cudaMemcpy(engine.tensors().get("_s.rope3")->ptr, row, sizeof(row), cudaMemcpyHostToDevice), "posición");
        };

        if (bench) {
            using clock = std::chrono::steady_clock;
            const auto ms = [](clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
            uint32_t position = 0;
            const auto feed = [&](uint32_t step) {
                need(cudaMemcpy(engine.tensors().get("input_tokens")->ptr, &ids[step % ids.size()], sizeof(int32_t),
                                cudaMemcpyHostToDevice), "token");
                engine.update_device_cache_pos(position, 1);
                place(position);
            };
            // Pasada 1: el token entero, una sola sincronización al final. Se separa lo que
            // cuesta montar los comandos de lo que cuesta ejecutarlos.
            double build_ms = 0.0, run_ms = 0.0;
            for (uint32_t step = 0; step < bench; ++step, ++position) {
                feed(step);
                const KVCacheParams cache{prefix, position, max_seq};
                const auto t0 = clock::now();
                std::vector<CommandBuffer> buffers;
                buffers.push_back(gb.build_embedding_only(arch, "input_tokens"));
                for (uint32_t l = 0; l < arch.num_layers; ++l) buffers.push_back(gb.build_layer_only(config, arch, l, 1, 1, cache));
                buffers.push_back(gb.build_head_only(config, arch, 1));
                const auto t1 = clock::now();
                for (CommandBuffer& buffer : buffers) engine.execute(buffer);
                engine.sync();
                const auto t2 = clock::now();
                if (step >= 8) { build_ms += ms(t1 - t0); run_ms += ms(t2 - t1); }   // 8 de calentamiento
            }
            const double counted = double(bench - 8);
            std::cout << "decode: " << run_ms / counted << " ms/token ejecutando (" << 1000.0 * counted / run_ms
                      << " tok/s), " << build_ms / counted << " ms/token montando comandos" << std::endl;
            // Pasada 2: sincronizando tras cada capa, para repartir el tiempo por tipo.
            double linear_ms = 0.0, attention_ms = 0.0, ends_ms = 0.0;
            for (uint32_t step = 0; step < bench; ++step, ++position) {
                feed(step);
                const KVCacheParams cache{prefix, position, max_seq};
                CommandBuffer embedding = gb.build_embedding_only(arch, "input_tokens");
                auto t0 = clock::now();
                engine.execute(embedding);
                engine.sync();
                ends_ms += ms(clock::now() - t0);
                for (uint32_t l = 0; l < arch.num_layers; ++l) {
                    CommandBuffer layer = gb.build_layer_only(config, arch, l, 1, 1, cache);
                    t0 = clock::now();
                    engine.execute(layer);
                    engine.sync();
                    (arch.is_linear(l) ? linear_ms : attention_ms) += ms(clock::now() - t0);
                }
                CommandBuffer head = gb.build_head_only(config, arch, 1);
                t0 = clock::now();
                engine.execute(head);
                engine.sync();
                ends_ms += ms(clock::now() - t0);
            }
            const uint32_t linear_layers = arch.num_layers - attention_layers;
            std::cout << "por capa, con sincronización: lineal " << linear_ms / bench / linear_layers
                      << " ms, atención " << attention_ms / bench / attention_layers
                      << " ms, embedding+cabeza " << ends_ms / bench << " ms" << std::endl;
            return 0;
        }

        const size_t D = config.hidden_size(), V = config.vocab_size();
        // Con hyper-connections la salida de una capa son las corrientes, no `hidden`.
        const std::string layer_out = arch.has_hc() ? "_s.hc" : "_s.hidden";
        const size_t layer_width = arch.has_hc() ? size_t(arch.hc_count) * D : D;
        if (const char* forced = std::getenv("QWEN35_FORZAR")) {
            std::map<std::string, std::vector<float>> out;
            char key[32];
            for (uint32_t l = 0; l < arch.num_layers; ++l) {
                // Cada capa empieza de cero: su estado y su caché solo ven las entradas forzadas.
                linear.reset();
                for (const std::string& name : caches) {
                    TensorInfo* t = engine.tensors().get(name);
                    need(cudaMemset(t->ptr, 0, t->size_bytes), "poner a cero");
                }
                std::snprintf(key, sizeof(key), "capa%02u", l - 1);
                size_t rows = 0, cols = 0;
                const std::vector<float> inputs = read_npy(std::filesystem::path(forced) / (l == 0 ? std::string("emb.npy")
                                                                                              : std::string(key) + ".npy"),
                                                           rows, cols);
                const std::string target = l == 0 ? "_s.hidden" : layer_out;
                if (rows != ids.size() || cols != (l == 0 ? D : layer_width)) throw std::runtime_error("el volcado forzado no cuadra");
                for (size_t t = 0; t < ids.size(); ++t) {
                    need(cudaMemcpy(engine.tensors().get("input_tokens")->ptr, &ids[t], sizeof(int32_t), cudaMemcpyHostToDevice), "token");
                    engine.update_device_cache_pos(uint32_t(t), 1);
                    place(uint32_t(t));
                    std::vector<half> row(cols);
                    for (size_t c = 0; c < cols; ++c) row[c] = __float2half(inputs[t * cols + c]);
                    need(cudaMemcpy(engine.tensors().get(target)->ptr, row.data(), cols * sizeof(half), cudaMemcpyHostToDevice), "entrada");
                    CommandBuffer layer = gb.build_layer_only(config, arch, l, 1, 1, KVCacheParams{prefix, uint32_t(t), max_seq});
                    engine.execute(layer);
                    engine.sync();
                    std::snprintf(key, sizeof(key), "attn%02u", l);
                    grab(engine, "_s.attn_proj", D, out[key]);
                    std::snprintf(key, sizeof(key), "capa%02u", l);
                    grab(engine, layer_out, layer_width, out[key]);
                }
            }
            for (const auto& [name, values] : out) write_npy(out_dir / (name + ".npy"), values, ids.size(), values.size() / ids.size());
            std::cerr << "capas forzadas con " << forced << " en " << out_dir << std::endl;
            return 0;
        }
        if (prefill) {
            std::vector<float> rows;
            TensorInfo* input = engine.tensors().get("input_tokens");
            for (uint32_t at = 0; at < ids.size();) {
                const uint32_t n = at == 0 ? prefill : 1;
                input->shape = {1, n};
                need(cudaMemcpy(input->ptr, ids.data() + at, n * sizeof(int32_t), cudaMemcpyHostToDevice), "tokens");
                engine.update_device_cache_pos(int32_t(at), int32_t(n));
                CommandBuffer cb = gb.build_forward_cached(engine, config, arch, "input_tokens", 1, n, prefix, at, max_seq);
                engine.execute(cb);
                engine.sync();
                grab(engine, "_s.logits", V, rows);
                at += n;
            }
            const size_t steps = rows.size() / V;
            write_npy(out_dir / "prefill_logits.npy", rows, steps, V);
            std::cerr << "prefill de " << prefill << " y " << steps - 1 << " pasos sueltos en " << out_dir << std::endl;
            return 0;
        }
        std::map<std::string, std::vector<float>> dumps;
        char name[32];
        for (size_t t = 0; t < ids.size(); ++t) {
            const uint32_t position = static_cast<uint32_t>(t);
            need(cudaMemcpy(engine.tensors().get("input_tokens")->ptr, &ids[t], sizeof(int32_t), cudaMemcpyHostToDevice), "token");
            engine.update_device_cache_pos(position, 1);
            place(position);
            const KVCacheParams cache{prefix, position, max_seq};

            CommandBuffer embedding = gb.build_embedding_only(arch, "input_tokens");
            engine.execute(embedding);
            engine.sync();
            grab(engine, "_s.hidden", D, dumps["emb"]);
            for (uint32_t l = 0; l < arch.num_layers; ++l) {
                CommandBuffer layer = gb.build_layer_only(config, arch, l, 1, 1, cache);
                engine.execute(layer);
                engine.sync();
                std::snprintf(name, sizeof(name), "attn%02u", l);
                grab(engine, "_s.attn_proj", D, dumps[name]);
                if (arch.layer_has_moe(l)) {
                    // Los expertos elegidos, ordenados por id: la referencia vuelca lo mismo.
                    std::vector<int32_t> chosen(arch.moe_top_k);
                    need(cudaMemcpy(chosen.data(), engine.tensors().get("_s.moe_indices")->ptr,
                                    chosen.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "bajar ruta");
                    std::sort(chosen.begin(), chosen.end());
                    std::snprintf(name, sizeof(name), "ruta%02u", l);
                    for (int32_t e : chosen) dumps[name].push_back(float(e));
                }
                if (int32_t(l) == arch.ple_layer) {
                    std::snprintf(name, sizeof(name), "ple%02u", l);
                    grab(engine, "_s.ple_out", layer_width, dumps[name]);
                }
                std::snprintf(name, sizeof(name), "capa%02u", l);
                grab(engine, layer_out, layer_width, dumps[name]);
            }
            CommandBuffer head = gb.build_head_only(config, arch, 1);
            engine.execute(head);
            engine.sync();
            grab(engine, "_s.normed", D, dumps["final"]);
            grab(engine, "_s.logits", V, dumps["logits"]);
        }
        for (const auto& [key, values] : dumps) {
            write_npy(out_dir / (key + ".npy"), values, ids.size(), values.size() / ids.size());
        }
        std::cerr << "volcado en " << out_dir << " (" << dumps.size() << " tensores, " << ids.size() << " tokens)" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
