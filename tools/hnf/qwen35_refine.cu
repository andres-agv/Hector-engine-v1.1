// Refina con GPTQ las matrices HQ44 y hq31_g16 de la MLP (y con --attn 1 de la atención) de un HNF de la familia Qwen3.5, o del Qwen4 MoE
// (hyper-connections y PLE: entre capas pasan las corrientes `hc` y la capa de la PLE recibe los
// ids del documento).
//
// uso: qwen35_refine entrada.hnf salida.hnf --model checkpoint/ --calibration textos/
//                    [--tokens 8192] [--damp 1] [--layers N] [--grid dinamica] [--actorder 1]
//                    [--attn 1] [--desde N]
//      qwen35_refine entrada.hnf --tokenize fichero.txt
//      qwen35_refine entrada.hnf --usage textos/ [--tokens 8192]
//
// --usage no refina ni escribe nada: pasa los textos y cuenta a qué expertos manda el
// enrutador cada token, capa a capa (qwen35_refine/uso.cpp).
//
// La cuantización del conversor redondea cada peso por su cuenta. GPTQ (src/quant/gptq.hpp) elige
// los códigos de una matriz entera mirando lo que de verdad le entra: dentro de la rejilla
// que ya trae el HNF (mismas escalas y mínimos), reparte el error de cada columna sobre las
// que faltan para que la salida de la matriz, y no cada peso, se parezca a la original.
//
// Capa a capa, en la GPU 0 y con una sola capa cargada cada vez: pasa por ella los textos
// de calibración (los estados de entrada salen de la capa anterior ya refinada), toma la
// entrada de la MLP y refina lo que esté en HQ44 o hq31_g16 (qwen35_refine/mlp.hpp dice con qué entra
// cada matriz). Lo que vaya en otro formato se deja como está. Con --attn 1 se refinan antes, con la
// misma pasada, las proyecciones de la atención y de la capa lineal (qwen35_refine/atencion.hpp), y la
// capa vuelve a pasar para que la MLP vea la atención ya refinada. Si
// el down de los expertos de una capa va en otro formato (HQ52), se refina solo su gate_up.
// Después vuelve a pasar los textos con los pesos nuevos para dar la entrada a la capa
// siguiente.
//
// Solo cambian los bytes de los códigos, en las mismas posiciones: el tamaño y el layout
// del HNF no cambian. La salida no se crea aquí: `hnf10 begin-edit --from entrada --to
// salida --touch .m` (con --attn 1, `--touch .m,.attn.,.lin.`) la copia y la deja «en curso»; antes de empezar se
// comprueba que declara todo lo que se va a refinar. Al terminar, `hnf10 seal salida
// --record salida.refine/record.json`. Las capas se cargan siempre de la entrada.
//
// La calibración son ficheros .txt, que se parten en documentos de MAX_DOC tokens con el
// tokenizer del propio HNF. Cada documento empieza con el estado de las capas lineales a
// cero. --tokenize escribe los ids de un texto, para preparar comparaciones.
//
// --desde N retoma un refinado que se cortó: la salida ya tiene refinadas las capas 0..N-1, que
// solo se pasan (con sus bytes nuevos, leídos de la salida) para dar la entrada de la capa N.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnf10.hpp"
#include "qwen35_refine/atencion.hpp"
#include "qwen35_refine/capa.hpp"
#include "qwen35_refine/mlp.hpp"
#include "qwen35_refine/uso.hpp"
#include "refine/comprobar.hpp"

using namespace helios;
using namespace helios::qwen35_refine;
using refine::seconds_since;

namespace {

// La salida tiene que ser una copia en edición de la entrada, con el mismo índice. Devuelve sus metadatos.
hnf10::Contents check_output(const fs::path& output_path, const hnf10::Contents& index) {
    std::string error;
    if (!fs::exists(output_path)) throw std::runtime_error("crea antes la salida con: hnf10 begin-edit --from entrada --to salida --touch .m (con --attn 1, --touch .m,.attn.,.lin.)");
    std::ifstream out(output_path, std::ios::binary);
    hnf10::Contents edited;
    if (!hnf10::is_hnf10(out) || !hnf10::read(out, edited, error, true)) throw std::runtime_error("salida: " + error);
    if (edited.state != 2) throw std::runtime_error("la salida no está en edición: crea una con hnf10 begin-edit");
    if (edited.tensors.size() != index.tensors.size()) throw std::runtime_error("la salida no es una copia de la entrada");
    for (size_t i = 0; i < edited.tensors.size(); ++i)
        if (edited.tensors[i].name != index.tensors[i].name || edited.tensors[i].offset != index.tensors[i].offset ||
            edited.tensors[i].size != index.tensors[i].size)
            throw std::runtime_error("la salida no tiene el índice de la entrada: " + edited.tensors[i].name);
    return edited;
}

// Pone en el motor los bytes que la salida ya tiene para las matrices refinables de la capa
// `layer` (las que se cargaron de la entrada). Devuelve cuántas.
uint32_t load_refined_layer(Engine& engine, const hnf10::Contents& index, int fd, uint32_t layer) {
    const std::string prefix = "text.layer" + std::to_string(layer) + ".";
    uint32_t count = 0;
    std::vector<uint8_t> bytes;
    for (const auto& t : index.tensors) {
        if (t.name.rfind(prefix, 0) != 0 || (t.dtype != "hq44" && t.dtype != "hq31_g16")) continue;
        TensorInfo* dst = engine.tensors().get(t.name);
        if (!dst) continue;
        if (dst->size_bytes != t.size) throw std::runtime_error(t.name + ": el motor no la guarda con el tamaño del fichero");
        bytes.resize(t.size);
        refine::pread_all(fd, bytes.data(), t.size, t.offset);
        refine::check(cudaMemcpy(dst->ptr, bytes.data(), t.size, cudaMemcpyHostToDevice), "pesos refinados al motor");
        ++count;
    }
    return count;
}

// La capa en la que se cortó puede haber quedado a medias en la salida: vuelve a los bytes de la
// entrada antes de refinarla otra vez.
void restore_layer(const fs::path& input_path, const hnf10::Contents& index, int fd, uint32_t layer) {
    const std::string prefix = "text.layer" + std::to_string(layer) + ".";
    const int in = refine::fd_open(input_path, false);
    if (in < 0) throw std::runtime_error("no abro " + input_path.string());
    std::vector<uint8_t> bytes;
    for (const auto& t : index.tensors) {
        if (t.name.rfind(prefix, 0) != 0 || (t.dtype != "hq44" && t.dtype != "hq31_g16")) continue;
        bytes.resize(t.size);
        refine::pread_all(in, bytes.data(), t.size, t.offset);
        refine::pwrite_all(fd, bytes.data(), t.size, t.offset);
    }
    refine::fd_close(in);
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) {
        std::cerr << "uso: qwen35_refine entrada.hnf salida.hnf --model checkpoint/ --calibration textos/ "
                     "[--tokens 8192] [--damp 1] [--damp-expertos k] [--layers N] [--grid dinamica] [--actorder 1] [--attn 1]\n"
                     "     qwen35_refine entrada.hnf --tokenize fichero.txt\n"
                     "     qwen35_refine entrada.hnf --usage textos/ [--tokens 8192]\n";
        return 2;
    }
    const fs::path input_path = argv[1];
    if (std::string(argv[2]) == "--tokenize") {
        if (argc != 4) throw std::runtime_error("--tokenize pide un fichero");
        HnfLoader loader;
        if (!loader.open(input_path.string())) throw std::runtime_error(loader.last_error());
        const HTFTokenizer* tokenizer = loader.tokenizer("text");
        if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
        for (int32_t id : tokenizer->encode(refine::read_text(argv[3]), false, false)) std::cout << id << ' ';
        std::cout << std::endl;
        return 0;
    }
    const bool usage_only = std::string(argv[2]) == "--usage";
    const fs::path output_path = usage_only ? fs::path() : fs::path(argv[2]);
    fs::path model_dir, calibration_dir;
    if (usage_only) { if (argc < 4) throw std::runtime_error("--usage pide la carpeta de textos"); calibration_dir = argv[3]; }
    double damp = 1.0;
    double expert_damp = 0.0;      // --damp-expertos k: damp por experto, k · columnas / tokens
    bool act_order = false;         // --actorder 1: columnas de mayor a menor diagonal de H
    bool dynamic_grid = false;      // --grid dinamica: hq31_g16 elige de nuevo los nibbles de cada grupo
    bool attention = false;         // --attn 1: también la atención y la capa lineal
    uint32_t resume_from = 0;       // --desde N: las capas 0..N-1 ya están refinadas en la salida
    uint32_t layer_limit = 0;
    size_t token_limit = 8192;
    for (int i = usage_only ? 4 : 3; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        if (flag == "--model") model_dir = argv[i + 1];
        else if (flag == "--calibration") calibration_dir = argv[i + 1];
        else if (flag == "--damp") damp = std::atof(argv[i + 1]);
        else if (flag == "--damp-expertos") expert_damp = std::atof(argv[i + 1]);
        else if (flag == "--grid") {
            if (std::string(argv[i + 1]) != "dinamica") throw std::runtime_error("--grid solo admite dinamica");
            dynamic_grid = true;
        }
        else if (flag == "--actorder") act_order = std::atoi(argv[i + 1]) != 0;
        else if (flag == "--attn") attention = std::atoi(argv[i + 1]) != 0;
        else if (flag == "--desde") resume_from = uint32_t(std::atoi(argv[i + 1]));
        else if (flag == "--layers") layer_limit = uint32_t(std::atoi(argv[i + 1]));
        else if (flag == "--tokens") token_limit = size_t(std::atoll(argv[i + 1]));
        else throw std::runtime_error("opción desconocida " + flag);
    }
    if (!usage_only && (model_dir.empty() || calibration_dir.empty())) throw std::runtime_error("faltan --model o --calibration");
    const fs::path work_dir = usage_only ? fs::path() : fs::path(output_path.string() + ".refine");
    const auto start = std::chrono::steady_clock::now();

    hnf10::Contents index;
    {
        std::ifstream in(input_path, std::ios::binary);
        std::string error;
        if (!hnf10::read(in, index, error)) throw std::runtime_error(error);
    }
    hnf10::Contents edited;
    if (!usage_only) edited = check_output(output_path, index);

    std::string layer_types;
    const ArchDescriptor arch = probe_architecture(input_path.string(), layer_types);
    HnfLoader meta;
    if (!meta.open(input_path.string())) throw std::runtime_error(meta.last_error());
    const ModelConfig config = meta.config();
    const uint32_t layers = config.num_hidden_layers(), H = config.hidden_size();
    const uint32_t end_layer = layer_limit ? std::min(layer_limit, layers) : layers;
    if (arch.activation != ActivationType::SILU) throw std::runtime_error("la MLP de esta familia es SiLU; el HNF dice otra cosa");
    if (usage_only && !arch.moe_experts) throw std::runtime_error("--usage es para un MoE");
    if (attention && arch.has_hc()) throw std::runtime_error("--attn no lleva hyper-connections (Qwen4)");
    if (!usage_only) {
        const Plan plan = plan_refine(index, end_layer, attention);
        check_plan(plan, edited, attention);
        std::cerr << plan.names.size() << " matrices por refinar";
        for (const auto& [dtype, count] : plan.skipped) std::cerr << "; " << count << " en " << dtype << " se quedan como están";
        std::cerr << std::endl;
        fs::create_directories(work_dir);
    }
    const std::unique_ptr<Checkpoint> checkpoint = usage_only ? nullptr : std::make_unique<Checkpoint>(model_dir);

    const HTFTokenizer* tokenizer = meta.tokenizer("text");
    if (!tokenizer) throw std::runtime_error("el HNF no trae tokenizer");
    const Calibration calibration = read_calibration(*tokenizer, calibration_dir, token_limit);
    const size_t T = calibration.tokens;
    std::cerr << calibration.ids.size() << " documentos, " << T << " tokens de calibración; " << layers
              << " capas (" << layer_types << ")" << std::endl;
    std::vector<half> hidden = embed_calibration(input_path.string(), arch, calibration);

    const int fd = usage_only ? -1 : refine::fd_open(output_path, true);
    if (!usage_only && fd < 0) throw std::runtime_error("no abro " + output_path.string());
    std::ofstream log;
    if (!usage_only) log.open(work_dir / "refine.log", std::ios::app);
    std::optional<ExpertUsage> usage;
    if (usage_only) { usage.emplace(arch.moe_experts); usage->print_header(); }
    log << "inicio damp " << damp << (expert_damp > 0 ? " expertos " + std::to_string(expert_damp) + "·cols/n" : std::string()) << (dynamic_grid ? " rejilla dinámica" : "") << (act_order ? " actorder" : "") << (attention ? " atención" : "") << (resume_from ? " desde la capa " + std::to_string(resume_from) : std::string()) << " documentos " << calibration.ids.size() << " tokens " << T << '\n';
    uint64_t refined_total = 0;

    for (uint32_t layer = 0; layer < end_layer; ++layer) {
        const auto layer_start = std::chrono::steady_clock::now();
        LayerDevice device(input_path.string(), layer, false, arch);
        if (layer < resume_from) {
            const uint32_t loaded = load_refined_layer(device.engine, index, fd, layer);
            std::vector<half> next;
            run_layer(device, config, arch, layer, calibration, hidden, next, nullptr);
            hidden.swap(next);
            refined_total += loaded;            // refinadas en la tirada que se cortó
            log << "capa " << layer << ": ya refinada, " << loaded << " matrices de la salida\n";
            std::cerr << "capa " << layer << ": ya refinada (" << loaded << " matrices de la salida), "
                      << seconds_since(layer_start) << " s" << std::endl;
            continue;
        }
        if (resume_from && layer == resume_from) restore_layer(input_path, index, fd, layer);
        Captured captured;
        captured.attention = attention;
        std::vector<half> next;
        run_layer(device, config, arch, layer, calibration, hidden, next, &captured);
        if (usage) {
            usage->add_layer(layer, captured.routes);
            hidden.swap(next);
            continue;
        }
        const RefineTarget target{index, *checkpoint, fd, damp, dynamic_grid, act_order, expert_damp};
        uint32_t attn_matrices = 0;
        if (attention) {
            attn_matrices = refine_attention(device.engine, target, arch, layer, H, captured);
            // La MLP tiene que ver la atención ya refinada.
            captured = Captured{};
            if (attn_matrices) run_layer(device, config, arch, layer, calibration, hidden, next, &captured);
        }
        const MlpRefined refined = refine_mlp(device.engine, target, arch, layer, H, captured);
        refined_total += refined.matrices + attn_matrices;
        // La capa vuelve a pasar con los pesos nuevos: es la entrada de la siguiente.
        if (refined.matrices || attn_matrices) run_layer(device, config, arch, layer, calibration, hidden, next, nullptr);
        hidden.swap(next);

        std::ostringstream line;
        line << "capa " << layer << " (" << (arch.is_linear(layer) ? "lineal" : "atención") << "): " << refined.matrices + attn_matrices
             << " matrices refinadas";
        if (attention) line << " (" << attn_matrices << " de atención)";
        if (arch.moe_experts) line << ", " << refined.idle_experts << " expertos sin tokens";
        line << ", " << seconds_since(layer_start) << " s";
        std::cerr << line.str() << std::endl;
        log << line.str() << '\n';
        log.flush();
    }
    if (usage) {
        usage->print_summary();
        return 0;
    }
    refine::fd_close(fd);
    std::ofstream(work_dir / "record.json")
        << "{\n \"tool\": \"qwen35_refine\",\n \"mode\": \"gptq\",\n"
        << " \"input\": {\"path\": \"" << input_path.string() << "\", \"bytes\": " << fs::file_size(input_path) << "},\n"
        << " \"layers\": [0, " << end_layer << "],\n \"matrices\": " << refined_total << ",\n"
        << " \"damp\": " << damp << ",\n \"expert_damp\": " << expert_damp << ",\n \"grid\": \"" << (dynamic_grid ? "hq31_g16_dynamic_nibbles" : "hnf_existing_headers") << "\",\n \"act_order\": " << (act_order ? "true" : "false") << ",\n \"attention\": " << (attention ? "true" : "false") << ",\n \"arithmetic\": \"fp64 cuSOLVER/cuBLAS, block 128\",\n"
        << " \"calibration\": {\"documents\": " << calibration.ids.size() << ", \"tokens\": " << T
        << ", \"max_tokens_per_document\": " << MAX_DOC << ", \"ids_fnv1a64\": \"" << refine::hex64(refine::fingerprint(calibration))
        << "\"},\n \"complete\": " << (end_layer == layers ? "true" : "false") << "\n}\n";
    std::cerr << refined_total << " matrices refinadas en " << seconds_since(start) << " s" << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
}
