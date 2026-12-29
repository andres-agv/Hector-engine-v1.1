// Las LoRA sueltas de la cabeza (head_lora.hpp): una carpeta de adaptador PEFT, como se baja de internet.
// Las mismas reglas que `hnf10 add-lora` del conversor (src/lora.rs).
#include "head_lora.hpp"

#include "hnf_loader.hpp"
#include "mini_json.hpp"
#include "safetensors.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace helios {
namespace {

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// Puesta de verdad: ni ausente, ni null, ni false, ni vacía.
bool set(const mini_json::Value* v) {
    using Type = mini_json::Value::Type;
    if (!v || v->type == Type::Null || (v->type == Type::Bool && !v->boolean)) return false;
    if (v->is_array()) return !v->array->empty();
    if (v->is_object()) return !v->object->empty();
    return true;
}

std::vector<float> read_floats(std::ifstream& file, const SafetensorsEntry& e) {
    std::vector<char> raw(size_t(e.size));
    file.clear();
    file.seekg(std::streamoff(e.offset));
    if (!file.read(raw.data(), std::streamsize(raw.size()))) throw std::runtime_error("no se puede leer " + e.name);
    std::vector<float> out(size_t(e.numel()));
    if (e.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        uint16_t bits;
        std::memcpy(&bits, raw.data() + 2 * i, 2);
        if (e.dtype == "BF16") {
            const uint32_t wide = uint32_t(bits) << 16;
            std::memcpy(&out[i], &wide, 4);
        } else {
            half h;
            std::memcpy(static_cast<void*>(&h), &bits, 2);
            out[i] = __half2float(h);
        }
    }
    return out;
}

uint16_t to_fp16(double value) {
    const half h = __float2half(float(value));
    if (!std::isfinite(__half2float(h))) throw std::runtime_error("un valor no cabe en FP16");
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

HeadLora read_one(const std::filesystem::path& folder) {
    if (!std::filesystem::is_directory(folder)) throw std::runtime_error("no es una carpeta de adaptador PEFT");
    std::ifstream config(folder / "adapter_config.json", std::ios::binary);
    if (!config) throw std::runtime_error("falta adapter_config.json");
    const std::string text((std::istreambuf_iterator<char>(config)), std::istreambuf_iterator<char>());
    mini_json::Value c;
    std::string error;
    if (!mini_json::Parser::parse(text, &c, &error) || !c.is_object()) throw std::runtime_error("adapter_config.json mal formado: " + error);
    for (const char* key : {"use_dora", "modules_to_save", "rank_pattern", "alpha_pattern", "lora_bias", "trainable_token_indices"})
        if (set(c.get(key))) throw std::runtime_error(std::string("usa ") + key + ", que no se sabe aplicar");
    if (const mini_json::Value* bias = c.get("bias"); set(bias) && bias->str() != "none") throw std::runtime_error("trae sesgos, que no se saben aplicar");

    const std::string path = (folder / "adapter_model.safetensors").u8string();
    SafetensorsEntry down, up;
    size_t others = 0;
    std::string other;
    for (const SafetensorsEntry& e : read_safetensors(path)) {
        const std::string outer = "base_model.model.";
        const std::string name = e.name.rfind(outer, 0) == 0 ? e.name.substr(outer.size()) : e.name;
        if (name == "lm_head.lora_A.weight") down = e;
        else if (name == "lm_head.lora_B.weight") up = e;
        else if (!others++) other = e.name;
    }
    if (others)
        throw std::runtime_error("solo se admiten LoRA de la cabeza (lm_head); esta toca también " + std::to_string(others) + " matrices, como " + other);
    for (const SafetensorsEntry* e : {&down, &up}) {
        if (e->shape.size() != 2 || e->numel() == 0) throw std::runtime_error("no trae las dos matrices de lm_head");
        if (e->dtype != "F16" && e->dtype != "BF16" && e->dtype != "F32") throw std::runtime_error(e->name + " va en " + e->dtype + ", y solo se leen F16, BF16 y F32");
        if (e->shape[0] > UINT32_MAX || e->shape[1] > UINT32_MAX) throw std::runtime_error(e->name + ": forma no válida");
    }
    const uint64_t rank = down.shape[0];
    const mini_json::Value *r = c.get("r"), *alpha = c.get("lora_alpha"), *root = c.get("use_rslora");
    if (up.shape[1] != rank || !r || r->num(0) != double(rank)) throw std::runtime_error("el rango no cuadra entre la configuración y las matrices");
    if (!alpha || alpha->type != mini_json::Value::Type::Number) throw std::runtime_error("falta lora_alpha");
    const double scale = alpha->num(0) / (root && root->boo(false) ? std::sqrt(double(rank)) : double(rank));

    HeadLora out;
    const std::filesystem::path clean = std::filesystem::absolute(folder).lexically_normal();
    out.name = (clean.has_filename() ? clean : clean.parent_path()).filename().u8string();
    out.rank = uint32_t(rank);
    out.width = uint32_t(down.shape[1]);
    out.vocab = uint32_t(up.shape[0]);
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    for (const float v : read_floats(file, down)) out.down.push_back(to_fp16(v));
    const std::vector<float> b = read_floats(file, up);
    out.up.resize(b.size());
    for (size_t n = 0; n < out.vocab; ++n)
        for (size_t k = 0; k < out.rank; ++k) out.up[k * out.vocab + n] = to_fp16(b[n * out.rank + k] * scale);
    return out;
}

}  // namespace

std::vector<HeadLora> read_peft_loras(const std::vector<std::string>& folders, const HnfLoader& loader) {
    std::vector<HeadLora> out;
    for (const std::string& folder : folders) {
        const auto bad = [&](const std::string& why) { return std::runtime_error("LoRA " + folder + ": " + why); };
        try {
            out.push_back(read_one(std::filesystem::u8path(folder)));
        } catch (const std::exception& e) {
            throw bad(e.what());
        }
        const HeadLora& lora = out.back();
        for (const TensorEntry& t : loader.tensors())
            if (ends_with(t.name, "lm_head.weight") && t.shape.size() == 2 && (t.shape[0] != lora.vocab || t.shape[1] != lora.width))
                throw bad("no es de este modelo: es para una cabeza de " + std::to_string(lora.vocab) + "x" + std::to_string(lora.width) +
                          " y la suya es de " + std::to_string(t.shape[0]) + "x" + std::to_string(t.shape[1]));
    }
    return out;
}

}  // namespace helios
