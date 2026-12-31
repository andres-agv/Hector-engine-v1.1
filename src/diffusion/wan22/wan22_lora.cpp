#include "wan22_lora.hpp"

#include "wan22_dit.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

namespace helios {
namespace {

bool cut_front(std::string& s, const std::string& prefix) {
    if (s.compare(0, prefix.size(), prefix) != 0) return false;
    s.erase(0, prefix.size());
    return true;
}
bool cut_back(std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size() || s.compare(s.size() - suffix.size(), suffix.size(), suffix) != 0) return false;
    s.erase(s.size() - suffix.size());
    return true;
}

// Las matrices de un bloque, con los puntos hechos guiones bajos (kohya los escribe así).
const std::map<std::string, std::string>& targets() {
    static const std::map<std::string, std::string> table = [] {
        std::map<std::string, std::string> t = {{"ffn_0", "mlp_up"}, {"ffn_2", "mlp_down"}, {"ffn_net_0_proj", "mlp_up"}, {"ffn_net_2", "mlp_down"}};
        for (const std::string m : {"q", "k", "v", "o"}) {
            t["self_attn_" + m] = "self." + m;
            t["cross_attn_" + m] = "cross." + m;
            const std::string to = m == "o" ? "to_out_0" : "to_" + m;
            t["attn1_" + to] = "self." + m;
            t["attn2_" + to] = "cross." + m;
        }
        return t;
    }();
    return table;
}

struct Key { int model = -1; uint32_t block = 0; std::string target; char part = 0; };   // part: d, u, a

// false si no es una matriz que se sepa aplicar.
bool parse_key(std::string name, Key* out) {
    if (cut_back(name, ".alpha")) out->part = 'a';
    else {
        if (!cut_back(name, ".weight")) return false;
        cut_back(name, ".default");
        if (cut_back(name, ".lora_A") || cut_back(name, ".lora_down") || cut_back(name, ".lora.down")) out->part = 'd';
        else if (cut_back(name, ".lora_B") || cut_back(name, ".lora_up") || cut_back(name, ".lora.up")) out->part = 'u';
        else return false;
    }
    cut_front(name, "base_model.model.");
    if (cut_front(name, "transformer_2.")) out->model = 1;
    else if (cut_front(name, "transformer.")) out->model = 0;
    else if (!cut_front(name, "model.diffusion_model.") && !cut_front(name, "diffusion_model.")) cut_front(name, "lora_unet_");
    std::replace(name.begin(), name.end(), '.', '_');
    cut_front(name, "_");
    if (!cut_front(name, "blocks_")) return false;
    const size_t digits = name.find_first_not_of("0123456789");
    if (digits == 0 || digits == std::string::npos || digits > 4 || name[digits] != '_') return false;
    out->block = uint32_t(std::stoul(name.substr(0, digits)));
    const auto it = targets().find(name.substr(digits + 1));
    if (it == targets().end()) return false;
    out->target = it->second;
    return true;
}

float widen(const std::string& dtype, const void* data, uint64_t i) {
    if (dtype == "F32") { float v; std::memcpy(&v, static_cast<const char*>(data) + 4 * i, 4); return v; }
    uint16_t raw;
    std::memcpy(&raw, static_cast<const char*>(data) + 2 * i, 2);
    if (dtype == "BF16") { const uint32_t bits = uint32_t(raw) << 16; float v; std::memcpy(&v, &bits, 4); return v; }
    half h;
    std::memcpy(static_cast<void*>(&h), &raw, 2);
    return __half2float(h);
}

std::vector<char> read_tensor(std::ifstream& file, const std::string& path, const SafetensorsEntry& e) {
    std::vector<char> raw(size_t(e.size));
    file.clear();
    file.seekg(std::streamoff(e.offset));
    if (!file.read(raw.data(), std::streamsize(raw.size()))) throw std::runtime_error(path + ": no se puede leer " + e.name);
    return raw;
}

struct Pinned {   // hasta que el registro se hace cargo
    void* ptr = nullptr;
    explicit Pinned(size_t bytes) {
        if (cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped) != cudaSuccess) throw std::runtime_error("no hay RAM anclable para la LoRA");
    }
    ~Pinned() { if (ptr) cudaFreeHost(ptr); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};

}  // namespace

void Wan22LoraSet::read_file(const std::string& path, uint32_t lora, int role) {
    const auto bad = [&](const std::string& why) { return std::runtime_error("LoRA " + path + ": " + why); };
    const std::vector<SafetensorsEntry> entries = read_safetensors(path);
    std::set<int> named;
    std::string unknown;
    size_t unknowns = 0;
    std::vector<std::pair<Key, const SafetensorsEntry*>> keys;
    for (const SafetensorsEntry& e : entries) {
        Key key;
        if (!parse_key(e.name, &key)) {
            if (unknowns++ < 3) unknown += (unknown.empty() ? "" : ", ") + e.name;
            continue;
        }
        if (e.dtype != "F16" && e.dtype != "BF16" && e.dtype != "F32") throw bad(e.name + " va en " + e.dtype + ", y solo se leen F16, BF16 y F32");
        named.insert(key.model);
        keys.emplace_back(key, &e);
    }
    if (unknowns) throw bad("trae " + std::to_string(unknowns) + " tensores que no sé aplicar a Wan 2.2 A14B texto a vídeo (" + unknown + "); no se aplica a medias");
    if (keys.empty()) throw bad("no trae ninguna matriz");
    // `transformer.` a secas es también como diffusers guarda un modelo suelto: solo manda si están los dos.
    const bool both = named.count(1) && named.count(0);
    if (both && named.size() != 2) throw bad("mezcla nombres de los dos modelos con otros sin modelo");
    if (both && role != -1) throw bad("trae los dos modelos: va solo, sin otro fichero al lado");
    if (!both && role == -1)
        throw bad("es de un solo modelo, y Wan 2.2 usa dos (high y low): hacen falta los dos ficheros de la pareja, o decir en cuál no va");

    for (const auto& [key, entry] : keys) {
        if (key.block >= layers_) throw bad("toca el bloque " + std::to_string(key.block) + " y el modelo tiene " + std::to_string(layers_));
        Model& model = models_.at(size_t(both ? key.model : role));
        Pair& pair = model.pairs[model.prefix + "block" + std::to_string(key.block) + ".lora" + std::to_string(lora) + "." + key.target];
        pair.lora = lora;
        pair.block = key.block;
        pair.path = path;
        pair.target = key.target;
        SafetensorsEntry& slot = key.part == 'd' ? pair.down : key.part == 'u' ? pair.up : pair.alpha;
        if (!slot.name.empty()) throw bad("dos tensores para la misma matriz: " + slot.name + " y " + entry->name);
        slot = *entry;
        if (key.part == 'a') pair.has_alpha = true;
    }
    for (Model& model : models_)
        for (auto& [name, pair] : model.pairs) {
            if (pair.lora != lora) continue;
            if (pair.down.name.empty() || pair.up.name.empty()) throw bad("a " + name + " le falta la mitad (down o up)");
            const uint64_t in = pair.target == "mlp_down" ? mlp_ : width_, out = pair.target == "mlp_up" ? mlp_ : width_;
            const auto &d = pair.down.shape, &u = pair.up.shape;
            if (d.size() != 2 || u.size() != 2 || !d[0] || d[0] != u[1]) throw bad("la forma de " + pair.down.name + " y " + pair.up.name + " no es la de una LoRA");
            if (d[1] != in || u[0] != out)
                throw bad("es de otro modelo: " + pair.target + " espera " + std::to_string(in) + " → " + std::to_string(out) + " y trae " +
                          std::to_string(d[1]) + " → " + std::to_string(u[0]));
            if (d[0] > 1024) throw bad("rango " + std::to_string(d[0]) + ", demasiado para una LoRA");
            if (pair.has_alpha && pair.alpha.numel() != 1) throw bad(pair.alpha.name + " no es un número");
            max_rank_ = std::max(max_rank_, uint32_t(d[0]));
            ++pairs_;
        }
}

void Wan22LoraSet::open(Engine& engine, const ModelConfig& config, const std::vector<Wan22LoraSpec>& specs) {
    std::string signature;
    strengths_.clear();
    for (const Wan22LoraSpec& s : specs) {
        if (s.high.empty() && s.low.empty()) throw std::runtime_error("una LoRA sin fichero");
        if (!std::isfinite(s.strength) || std::fabs(s.strength) > 10.0f) throw std::runtime_error("fuerza de LoRA no válida: entre -10 y 10");
        for (const std::string& path : {s.high, s.low}) {
            std::error_code ignored;
            const auto file = std::filesystem::u8path(path);
            signature += path + "|" + (path.empty() ? "" : std::to_string(std::filesystem::file_size(file, ignored)) + "|" +
                         std::to_string(std::filesystem::last_write_time(file, ignored).time_since_epoch().count())) + "\n";
        }
        strengths_.push_back(s.strength);
    }
    if (!models_.empty() && signature == signature_) return;
    unload(engine);
    models_.clear();
    signature_.clear();
    pairs_ = max_rank_ = 0;
    layers_ = uint32_t(config.get<int64_t>("dit_layers", 0));
    width_ = uint32_t(config.get<int64_t>("dit_heads", 0) * config.get<int64_t>("dit_head_dim", 0));
    mlp_ = uint32_t(config.get<int64_t>("dit_mlp_hidden", 0));
    for (const std::string& prefix : Wan22Dit::expert_prefixes(config)) { models_.emplace_back(); models_.back().prefix = prefix; }
    try {
        for (uint32_t i = 0; i < specs.size(); ++i) {
            const Wan22LoraSpec& s = specs[i];
            // Solo `high`: vale si trae los dos modelos. "-" en uno: a propósito, sin ese modelo.
            const bool lone = !s.high.empty() && s.low.empty();
            if (!s.high.empty() && s.high != "-") read_file(s.high, i, lone ? -1 : 0);
            if (!s.low.empty() && s.low != "-") read_file(s.low, i, 1);
            if ((s.high.empty() || s.high == "-") && (s.low.empty() || s.low == "-")) throw std::runtime_error("una LoRA sin fichero");
        }
    } catch (...) {
        models_.clear();
        pairs_ = 0;
        throw;
    }
    signature_ = signature;
}

void Wan22LoraSet::load(Engine& engine, uint32_t expert) {
    if (loaded(expert) || models_.empty()) return;
    Model& model = models_.at(expert);
    std::vector<std::pair<const std::string*, Pair*>> work;
    for (auto& [name, pair] : model.pairs) work.emplace_back(&name, &pair);
    model.loaded = true;   // si algo falla a medias, unload() lo quita
    std::atomic<size_t> next{0};
    std::mutex lock;
    std::string error;
    const auto worker = [&] {
        try {
            std::ifstream file;
            std::string open;
            for (size_t i; (i = next++) < work.size();) {
                const std::string& name = *work[i].first;
                Pair& pair = *work[i].second;
                if (open != pair.path) {
                    file.close();
                    file.clear();
                    file.open(std::filesystem::u8path(pair.path), std::ios::binary);
                    open = pair.path;
                }
                const auto factor = [&](const SafetensorsEntry& e, bool normalize, float* scale) {
                    const std::vector<char> raw = read_tensor(file, pair.path, e);
                    const uint64_t n = e.numel();
                    float top = 0;
                    bool finite = true;
                    for (uint64_t j = 0; j < n; ++j) {
                        const float v = widen(e.dtype, raw.data(), j);
                        finite &= std::isfinite(v);
                        top = std::max(top, std::fabs(v));
                    }
                    if (!finite || top > 65504.0f) throw std::runtime_error("LoRA " + pair.path + ": " + e.name + " trae valores no válidos");
                    // `up` suele ser diminuto (sale de cero al entrenar): se guarda por una potencia
                    // de 2 para no perder cifras en FP16, y el producto la devuelve.
                    *scale = normalize && top > 0 ? std::exp2(std::ceil(std::log2(top))) : 1.0f;
                    auto out = std::make_unique<Pinned>(size_t(n) * 2);
                    half* h = static_cast<half*>(out->ptr);
                    for (uint64_t j = 0; j < n; ++j) h[j] = __float2half(widen(e.dtype, raw.data(), j) / *scale);
                    return std::make_pair(std::move(out), top);
                };
                float down_scale = 1, up_scale = 1, alpha = float(pair.down.shape[0]);
                if (pair.has_alpha) alpha = widen(pair.alpha.dtype, read_tensor(file, pair.path, pair.alpha).data(), 0);
                if (!std::isfinite(alpha)) throw std::runtime_error("LoRA " + pair.path + ": " + pair.alpha.name + " no es un número");
                auto down = factor(pair.down, false, &down_scale);
                auto up = factor(pair.up, true, &up_scale);
                pair.scale = alpha / float(pair.down.shape[0]) * up_scale;
                pair.zero = up.second == 0 || down.second == 0;
                const std::lock_guard<std::mutex> hold(lock);
                for (auto* side : {&down, &up}) {
                    const SafetensorsEntry& e = side == &down ? pair.down : pair.up;
                    TensorInfo info;
                    info.ptr = info.allocation_ptr = side->first->ptr;
                    info.shape = {uint32_t(e.shape[0]), uint32_t(e.shape[1])};
                    info.dtype = dtype::FP16();
                    info.size_bytes = info.allocation_size = size_t(e.numel()) * 2;
                    info.owns_memory = info.host_mapped = true;
                    engine.tensors().register_tensor(name + (side == &down ? ".down" : ".up"), info);
                    side->first->ptr = nullptr;
                }
            }
        } catch (const std::exception& e) {
            const std::lock_guard<std::mutex> hold(lock);
            if (error.empty()) error = e.what();
            next = work.size();
        }
    };
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < std::clamp(std::thread::hardware_concurrency(), 1u, 8u); ++t) threads.emplace_back(worker);
    for (std::thread& t : threads) t.join();
    if (!error.empty()) {
        unload(engine);
        throw std::runtime_error(error);
    }
}

void Wan22LoraSet::unload(Engine& engine) {
    for (Model& model : models_) {
        if (!model.loaded) continue;
        for (const auto& [name, pair] : model.pairs)
            for (const char* side : {".down", ".up"})
                if (engine.tensors().exists(name + side)) engine.tensors().remove(name + side);
        model.loaded = false;
    }
}

uint64_t Wan22LoraSet::bytes(uint32_t expert) const {
    uint64_t total = 0;
    if (expert < models_.size()) for (const auto& [name, pair] : models_[expert].pairs) total += pair.bytes();
    return total;
}

uint64_t Wan22LoraSet::largest_block_bytes() const {
    uint64_t most = 0;
    for (const Model& model : models_) {
        std::map<uint32_t, uint64_t> blocks;
        for (const auto& [name, pair] : model.pairs) most = std::max(most, blocks[pair.block] += pair.bytes() + 512);   // con su alineación
    }
    return most;
}

std::vector<Wan22LoraSet::Use> Wan22LoraSet::uses(uint32_t expert, uint32_t block, const std::string& target) const {
    std::vector<Use> out;
    if (!loaded(expert)) return out;
    const Model& model = models_[expert];
    for (uint32_t i = 0; i < strengths_.size(); ++i) {
        const auto it = model.pairs.find(model.prefix + "block" + std::to_string(block) + ".lora" + std::to_string(i) + "." + target);
        if (it == model.pairs.end() || it->second.zero || strengths_[i] == 0.0f) continue;
        out.push_back({it->first + ".down", it->first + ".up", strengths_[i] * it->second.scale});
    }
    return out;
}

}  // namespace helios
