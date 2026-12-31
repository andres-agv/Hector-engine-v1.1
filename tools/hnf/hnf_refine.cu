// Refina con GPTQ los expertos HQ44 de un HNF de Gemma 4 MoE ya formado por el conversor.
//
// uso: hnf_refine entrada.hnf salida.hnf --model checkpoint/ --calibration casos/
//                 [--damp 1] [--damp-expertos 0.5] [--actorder 1] [--work carpeta/] [--layers N]
//      hnf_refine entrada.hnf carpeta/ --importance --calibration casos/ [--layers N]
//
// --importance no refina: pasa la calibración por el HNF tal cual, que no se copia ni se
// modifica, y escribe en carpeta/ la importancia HQ44 de cada experto, la suma de x² por
// columna de la entrada de gate/up y de down, que lee `gemma4-moe-experimental
// --importance`. Los expertos con pocos tokens se mezclan con la media de su capa como
// si esta aportara 64 tokens, igual que la referencia de CPU (Hq44Importance).
//
// Capa a capa, en la GPU 0: carga solo esa capa, pasa por ella todos los tokens de
// calibración (los estados de entrada salen de la capa anterior ya refinada), toma la
// entrada de los expertos y su enrutado, y para cada experto aplica GPTQ (src/quant/gptq.hpp)
// dentro de la rejilla que ya trae el HNF: mismas escalas y mínimos, códigos nuevos.
// down usa las activaciones de su propio gate/up refinado. Después vuelve a pasar los
// tokens con los expertos nuevos para obtener la entrada de la capa siguiente.
//
// Solo cambian los bytes de los códigos de los expertos, en las mismas posiciones: el
// tamaño y el layout del HNF no cambian. Los metadatos no se tocan; los cierra `hnf10 seal`.
//
// La salida no se crea aquí: `hnf10 begin-edit --from entrada --to salida` la
// copia y la deja «en curso», las capas se cargan de la entrada (completa) y los códigos se
// escriben en la salida; al terminar, `hnf10 seal salida --record trabajo/record.json`.
// Reanudable: en --work quedan el estado tras cada capa terminada y un registro.
//
// Las fases están en tools/hnf/refine/: ficheros (HNF, checkpoint, calibración),
// capa (carga y pasada de la calibración), importancia y gptq_capa.
#include "gemma4_split.hpp"
#include "hnf10.hpp"
#include "hnf_loader.hpp"
#include "refine/capa.hpp"
#include "refine/capa_trabajo.hpp"
#include "refine/ficheros.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace helios;
using namespace helios::refine;

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::cerr << "uso: hnf_refine entrada.hnf salida.hnf --model checkpoint/ --calibration casos/ "
                     "[--damp 1] [--damp-expertos 0.5] [--actorder 1] [--work carpeta/] [--layers N]\n";
        return 2;
    }
    const fs::path input_path = argv[1], output_path = argv[2];
    fs::path model_dir, calibration_dir, work_dir;
    double damp = 1.0, expert_damp = 0.0;
    bool act_order = false;
    uint32_t layer_limit = 0;
    bool importance_only = false;
    for (int i = 3; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--importance") { importance_only = true; continue; }
        if (i + 1 >= argc) throw std::runtime_error("falta el valor de " + flag);
        ++i;
        if (flag == "--model") model_dir = argv[i];
        else if (flag == "--calibration") calibration_dir = argv[i];
        else if (flag == "--damp") damp = std::atof(argv[i]);
        else if (flag == "--damp-expertos") expert_damp = std::atof(argv[i]);
        else if (flag == "--actorder") act_order = std::atoi(argv[i]) != 0;
        else if (flag == "--work") work_dir = argv[i];
        else if (flag == "--layers") layer_limit = uint32_t(std::atoi(argv[i]));
        else throw std::runtime_error("opción desconocida " + flag);
    }
    if (calibration_dir.empty() || (!importance_only && model_dir.empty())) throw std::runtime_error("faltan --model o --calibration");
    if (work_dir.empty()) work_dir = importance_only ? output_path / "estado" : fs::path(output_path.string() + ".refine");
    fs::create_directories(work_dir);
    const auto start = std::chrono::steady_clock::now();
    // Las capas se cargan siempre de la entrada, completa; la salida, «en curso», no la acepta
    // el cargador, con razón.
    const fs::path model_path = input_path;
    hnf10::Contents index10;
    {
        std::ifstream in(input_path, std::ios::binary);
        std::string error;
        if (!hnf10::read(in, index10, error)) throw std::runtime_error(error);
        if (!importance_only) {
            if (!fs::exists(output_path)) throw std::runtime_error("crea antes la salida con: hnf10 begin-edit --from entrada --to salida");
            std::ifstream out(output_path, std::ios::binary);
            hnf10::Contents edited;
            if (!hnf10::is_hnf10(out) || !hnf10::read(out, edited, error, true)) throw std::runtime_error("salida: " + error);
            if (edited.state != 2) throw std::runtime_error("la salida no está en edición: crea una con hnf10 begin-edit");
            if (edited.tensors.size() != index10.tensors.size()) throw std::runtime_error("la salida no es una copia de la entrada");
            for (size_t i = 0; i < edited.tensors.size(); ++i)
                if (edited.tensors[i].name != index10.tensors[i].name || edited.tensors[i].offset != index10.tensors[i].offset ||
                    edited.tensors[i].size != index10.tensors[i].size)
                    throw std::runtime_error("la salida no tiene el índice de la entrada: " + edited.tensors[i].name);
        }
    }

    HnfLoader meta;
    if (!meta.open(model_path.string())) throw std::runtime_error(meta.last_error());
    const ModelConfig& config = meta.config();
    const Gemma4Config& gemma = meta.gemma4_config();
    const uint32_t layers = config.num_hidden_layers(), H = config.hidden_size();
    const uint32_t E = gemma.moe_experts, K = gemma.moe_top_k, I = gemma.moe_intermediate_size;
    const uint32_t end_layer = layer_limit ? std::min(layer_limit, layers) : layers;
    const ArchDescriptor arch = gemma4_split_arch(layers);

    std::unique_ptr<Checkpoint> checkpoint;
    if (!importance_only) checkpoint = std::make_unique<Checkpoint>(model_dir);
    auto expert_tensor = [&](uint32_t layer, const char* kind) {
        const std::string name = "text.layer" + std::to_string(layer) + ".moe.experts." + kind + ".weight";
        for (const auto& t : index10.tensors) {
            if (t.name != name) continue;
            const bool hq52 = t.dtype == "hq52" && std::string(kind) == "down";
            if ((t.dtype != "hq44" && !hq52) || t.shape.size() != 3 || t.experts != t.shape[0])
                throw std::runtime_error(name + " no es un HQ44 de expertos (ni un down en HQ52)");
            ExpertTensor out;
            if (hq52) { out.block_bytes = 184; out.frozen = true; }
            out.offset = t.offset;
            out.size = t.size;
            out.experts = t.shape[0];
            out.rows = t.shape[1];
            out.physical = t.shape[2];
            out.logical = uint32_t(t.logical_last);
            if (out.stride() * out.experts != out.size) throw std::runtime_error(name + ": tamaño inesperado");
            if (checkpoint) checkpoint->locate(t.source, out);
            return out;
        }
        throw std::runtime_error("HNFv10 sin " + name);
    };

    const Calibration calibration = read_calibration(calibration_dir);
    std::cerr << calibration.names.size() << " casos, " << calibration.tokens << " tokens de calibración" << std::endl;

    // Reanudar desde la última capa terminada.
    uint32_t first_layer = 0;
    std::vector<half> hidden;
    for (uint32_t l = end_layer; l-- > 0;) {
        if (fs::exists(work_dir / ("hidden-after-" + std::to_string(l) + ".f16"))) {
            first_layer = l + 1;
            hidden = read_file<half>(work_dir / ("hidden-after-" + std::to_string(l) + ".f16"));
            break;
        }
    }
    if (first_layer == 0) {
        hidden = embed_calibration(model_path.string(), arch, config, gemma, calibration, start);
    } else {
        std::cerr << "reanudo en la capa " << first_layer << std::endl;
    }
    if (hidden.size() != calibration.tokens * H) throw std::runtime_error("estado de calibración incompleto");

    // Los códigos se leen y escriben en la salida, la copia en edición; al medir importancia,
    // solo se lee la entrada.
    const fs::path written = importance_only ? input_path : output_path;
    const int fd = fd_open(written, !importance_only);
    if (fd < 0) throw std::runtime_error("no abro " + written.string());
    std::ofstream log(work_dir / (importance_only ? "importance.log" : "refine.log"), std::ios::app);
    log << "inicio capa " << first_layer << " damp " << damp << " damp-expertos " << expert_damp << " actorder " << act_order << " casos " << calibration.names.size()
        << " tokens " << calibration.tokens << '\n';
    const RefineRun run{E, K, H, I, output_path, work_dir, damp, expert_damp, act_order, fd, &log};

    for (uint32_t layer = first_layer; layer < end_layer; ++layer) {
        const auto layer_start = std::chrono::steady_clock::now();
        const ExpertTensor gate_up = expert_tensor(layer, "gate_up"), down = expert_tensor(layer, "down");
        if (gate_up.logical != H || gate_up.rows != 2 * I || down.rows != H || down.logical != I || gate_up.experts != E)
            throw std::runtime_error("geometría de expertos inesperada");

        LayerPass pass(model_path.string(), layer, arch, config, gemma, calibration, down.physical, importance_only);
        if (importance_only) importance_layer(pass, hidden, gate_up, down, layer, layer_start, run);
        else refine_layer(pass, hidden, gate_up, down, layer, layer_start, run);
    }
    fd_close(fd);
    // Registro para `hnf10 seal` (refinado) o para quien lea la importancia.
    {
        std::ostringstream record;
        record << "{\n \"tool\": \"hnf_refine\",\n \"mode\": \"" << (importance_only ? "importance" : "gptq") << "\",\n"
               << " \"input\": {\"path\": \"" << input_path.string() << "\", \"bytes\": " << fs::file_size(input_path) << "},\n"
               << " \"layers\": [0, " << end_layer << "],\n";
        if (importance_only) record << " \"smoothing_tokens\": 64,\n \"statistic\": \"sum x^2 per column of gate_up and down input, fp16 activations from the engine\",\n";
        else record << " \"damp\": " << damp << ",\n \"expert_damp\": " << expert_damp << ",\n \"act_order\": " << (act_order ? "true" : "false") << ",\n \"grid\": \"hnf_existing_headers\",\n \"arithmetic\": \"fp64 cuSOLVER/cuBLAS, block 128\",\n";
        record << " \"calibration\": {\"cases\": " << calibration.names.size() << ", \"tokens\": " << calibration.tokens
               << ", \"max_tokens_per_case\": " << MAX_FORCING << ", \"ids_fnv1a64\": \"" << hex64(fingerprint(calibration)) << "\"},\n"
               << " \"complete\": " << (end_layer == layers ? "true" : "false") << "\n}\n";
        const fs::path where = importance_only ? output_path / "record.json" : work_dir / "record.json";
        std::ofstream(where) << record.str();
    }
    log << "fin capa " << end_layer << " en " << seconds_since(start) << " s\n";
    std::cerr << "listo en " << seconds_since(start) << " s" << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
}
