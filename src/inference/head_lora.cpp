#include "head_lora.hpp"

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "safetensors.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace helios {
namespace {

constexpr uint32_t kRows = 64;   // el prefill y el decode piden una fila; las herramientas de medida, tandas

std::runtime_error bad(const std::string& name, const std::string& why) { return std::runtime_error("LoRA «" + name + "»: " + why); }

// La que viaja en el HNF: ya en FP16 y con la escala puesta.
HeadLora read_from_hnf(const HnfLoader& loader) {
    const HnfLoader::LoraResource& lora = loader.lora();
    SafetensorsEntry down, up;
    for (const SafetensorsEntry& e : read_safetensors(loader.file_path(), lora.offset, lora.size)) {
        if (e.name == "lm_head.lora_down") down = e;
        else if (e.name == "lm_head.lora_up") up = e;
        else throw bad(lora.name, "trae algo que este motor no sabe aplicar: " + e.name);
    }
    if (down.dtype != "F16" || up.dtype != "F16" || down.shape.size() != 2 || up.shape.size() != 2 || down.numel() == 0 ||
        up.numel() == 0 || down.shape[0] != up.shape[1])
        throw bad(lora.name, "sus matrices no cuadran");
    HeadLora out;
    out.name = lora.name;
    out.from_hnf = true;
    out.rank = uint32_t(down.shape[0]);
    out.width = uint32_t(down.shape[1]);
    out.vocab = uint32_t(up.shape[0]);
    std::ifstream file(std::filesystem::u8path(loader.file_path()), std::ios::binary);
    const auto read = [&](const SafetensorsEntry& e) {
        std::vector<uint16_t> values(size_t(e.numel()));
        file.seekg(std::streamoff(e.offset));
        if (!file.read(reinterpret_cast<char*>(values.data()), std::streamsize(e.size))) throw bad(lora.name, "no se puede leer del HNF");
        return values;
    };
    out.down = read(down);
    const std::vector<uint16_t> b = read(up);
    out.up.resize(b.size());
    for (size_t n = 0; n < out.vocab; ++n)
        for (size_t r = 0; r < out.rank; ++r) out.up[r * out.vocab + n] = b[n * out.rank + r];
    return out;
}

}  // namespace

std::string head_lora_down(const std::string& prefix) { return prefix + ".lm_head.lora_down"; }
std::string head_lora_up(const std::string& prefix) { return prefix + ".lm_head.lora_up"; }
std::string head_lora_mid(const std::string& prefix) { return prefix + ".lm_head.lora_mid"; }

std::vector<LoraInfo> load_head_loras(const HnfLoader& loader, std::vector<HeadLora> loose, Engine& engine, const std::string& prefix) {
    std::vector<HeadLora> all;
    if (loader.lora().size) {
        const char* wanted = std::getenv("HELIOS_LORA");
        if (wanted && std::string(wanted) == "no")
            std::cerr << "[modelo] LoRA «" << loader.lora().name << "» del HNF, apagada (HELIOS_LORA=no)" << std::endl;
        else all.push_back(read_from_hnf(loader));
    }
    for (HeadLora& l : loose) all.push_back(std::move(l));
    if (all.empty()) return {};

    const TensorInfo* head = engine.tensors().get(prefix + ".lm_head.weight");
    uint32_t rank = 0;
    for (const HeadLora& l : all) {
        if (!head || head->shape.size() != 2) throw bad(l.name, "el modelo no trae una cabeza propia a la que aplicarla");
        if (l.vocab != head->shape[0] || l.width != head->shape[1]) throw bad(l.name, "sus matrices no cuadran con la cabeza del modelo");
        rank += l.rank;
    }
    // Una detrás de otra: la suma de varias LoRA es una sola con todos sus rangos.
    const auto put = [&](const std::string& name, uint32_t columns, std::vector<uint16_t> HeadLora::*values) {
        char* p = static_cast<char*>(engine.tensors().allocate_and_register(name, {rank, columns}, dtype::FP16()));
        if (!p) throw bad(all.back().name, "no cabe en la VRAM");
        for (const HeadLora& l : all) {
            const std::vector<uint16_t>& v = l.*values;
            if (cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) throw bad(l.name, "no se pudo subir a la VRAM");
            p += v.size() * 2;
        }
    };
    put(head_lora_down(prefix), all[0].width, &HeadLora::down);
    put(head_lora_up(prefix), all[0].vocab, &HeadLora::up);
    if (!engine.tensors().allocate_and_register(head_lora_mid(prefix), {kRows, rank}, dtype::FP32())) throw bad(all.back().name, "no cabe en la VRAM");

    std::vector<LoraInfo> out;
    for (const HeadLora& l : all) {
        std::cerr << "[modelo] LoRA de la cabeza «" << l.name << "», rango " << l.rank
                  << (l.from_hnf ? ", del HNF (HELIOS_LORA=no la apaga)" : ", suelta") << std::endl;
        out.push_back({l.name, l.from_hnf, l.rank});
    }
    return out;
}

}  // namespace helios
