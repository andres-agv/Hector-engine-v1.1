// HNFv10: lector del contenedor (Hector-convert-v10/docs/HNFV10.md).
//
// Comprueba siempre lo barato: CRC de las dos cabeceras, xxh3-128 de los metadatos, estado
// «en curso», estructura (payloads y tensores dentro de su sitio, sin solapes) y el hash
// compuesto de cada componente. No lee pesos: su hash por tensor lo comprueba
// `hnf10 verify` del conversor.
#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace helios { namespace hnf10 {

constexpr char MAGIC[8] = {'H', 'N', 'F', 'v', '1', '0', '\0', '\0'};

// DIFFUSION: transformer de difusión que genera imagen (FLUX.2, `dit.*`); AUTOENCODER: el VAE
// que pasa de latentes a píxeles y al revés (`vae.*`). LORA: la de la cabeza, un safetensors (head_lora.hpp).
// DRAFT: el borrador especulativo que acompaña a un modelo de texto (Muse Glimmer 1.5); aún no se carga.
enum Kind : uint32_t { TEXT = 1, VISION = 2, AUDIO = 3, VIDEO = 4, DIFFUSION = 5, AUTOENCODER = 6, DRAFT = 7,
                       TOKENIZER = 16, CONFIG = 17, TEMPLATE = 18, LORA = 19 };

struct Component {
    uint32_t id = 0, kind = 0;
    bool required = false;
    std::string name;
    uint64_t offset = 0, size = 0;
    uint32_t first_tensor = 0, tensor_count = 0;
    uint64_t weight_bytes = 0;     // pesos que ocupa en la GPU
    uint64_t working_bytes = 0;    // su fórmula de memoria evaluada en los máximos declarados
};

struct Tensor {
    std::string name, dtype;
    uint32_t component = 0;
    int32_t layer = -1;
    std::vector<uint32_t> shape;
    uint64_t offset = 0, size = 0;
    uint32_t experts = 0;
    uint64_t logical_last = 0;     // columnas lógicas de la última dimensión (relleno GM4X)
    std::string source;            // nombre en el checkpoint
};

struct Property {
    uint32_t component = 0;
    std::string key;
    uint8_t type = 0;   // 1 bool, 2 entero, 3 real, 4 cadena, 5 bytes
    bool boolean = false;
    int64_t integer = 0;
    double real = 0.0;
    std::string text;
};

struct Contents {
    uint64_t sequence = 0, file_size = 0;
    uint32_t state = 0;            // 1 completo, 2 en curso (solo con allow_in_progress)
    // En curso: los tensores que declaró `hnf10 begin-edit`. Al sellar, si cambió otro, el fichero no se admite.
    std::vector<std::string> touched;
    std::vector<Component> components;
    std::vector<Tensor> tensors;
    std::vector<Property> properties;
    const Component* find(uint32_t kind) const {
        for (const auto& c : components) if (c.kind == kind) return &c;
        return nullptr;
    }
};

// ¿Empieza el fichero por el magic de HNFv10?
bool is_hnf10(std::ifstream& file);

// Lee y valida. Devuelve false con el motivo en `error`. Con `allow_in_progress`, acepta que la
// cabecera vigente diga «en curso»: solo para la herramienta que está modificando los pesos.
bool read(std::ifstream& file, Contents& out, std::string& error, bool allow_in_progress = false);

} } // helios::hnf10
