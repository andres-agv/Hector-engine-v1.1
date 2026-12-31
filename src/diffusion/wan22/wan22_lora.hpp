// LoRA de estilo, movimiento o personaje para Wan 2.2 A14B, puestas al generar: el HNF no cambia.
//
// Cada matriz W de un bloque que la LoRA toca pasa a hacer W·x + fuerza·(alpha/rango)·up·(down·x). Los
// dos factores van sin cuantizar (FP16) en RAM anclada, con el prefijo de su bloque
// (`dit_high.block3.lora0.self.q.down`), así que HostWeightStreamer los sube a la VRAM con él.
//
// Wan 2.2 son dos modelos, y sus LoRA vienen por parejas: una para `dit_high` y otra para `dit_low`,
// en dos ficheros o en uno (diffusers: `transformer.` y `transformer_2.`). Nombres admitidos: los
// originales, los de diffusers y los de kohya, con lora_A/lora_B o lora_down/lora_up. Si el fichero
// trae algo que aquí no se sabe aplicar, se rechaza entero: aplicarlo a medias daría otro resultado.
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

struct Wan22LoraSpec {
    std::string high, low;    // vacío: ese modelo va sin ella. Un fichero con los dos, en `high`
    float strength = 1.0f;
};

// El fichero no está, no es de este modelo o trae algo que no se sabe aplicar.
struct Wan22LoraError : std::runtime_error { using std::runtime_error::runtime_error; };

class Wan22LoraSet {
public:
    // Los factores de una matriz, por su nombre en el registro, y lo que multiplica al producto.
    struct Use { std::string down, up; float factor = 1.0f; };

    // Lee las cabeceras y comprueba que son de este modelo; lanza con el motivo si no. Los pesos ya
    // cargados se conservan si los ficheros son los mismos (la fuerza puede cambiar).
    void open(Engine& engine, const ModelConfig& config, const std::vector<Wan22LoraSpec>& specs);
    // Lleva a la RAM anclada los factores del modelo `expert`.
    void load(Engine& engine, uint32_t expert);
    bool loaded(uint32_t expert) const { return expert < models_.size() && models_[expert].loaded; }
    void unload(Engine& engine);

    bool empty() const { return pairs_ == 0; }
    uint64_t bytes(uint32_t expert) const;        // RAM de un modelo
    uint64_t largest_block_bytes() const;         // lo que se suma a una ranura del transportador
    uint32_t max_rank() const { return max_rank_; }
    // Las LoRA que tocan la matriz `target` ("self.q", "mlp_up"…) del bloque; vacío si ninguna.
    std::vector<Use> uses(uint32_t expert, uint32_t block, const std::string& target) const;

private:
    struct Pair {
        uint32_t lora = 0, block = 0;
        std::string path, target;
        SafetensorsEntry down, up, alpha;
        bool has_alpha = false;
        float scale = 1.0f;       // alpha/rango · lo que se sacó de `up` al cargarlo
        bool zero = false;        // `up` entero a cero: no hace nada
        uint64_t bytes() const { return 2 * (down.numel() + up.numel()); }
    };
    struct Model {
        std::string prefix;
        std::map<std::string, Pair> pairs;   // por su nombre en el registro, sin .down/.up
        bool loaded = false;
    };
    void read_file(const std::string& path, uint32_t lora, int role);

    std::vector<Model> models_;
    std::vector<float> strengths_;
    std::string signature_;
    uint32_t layers_ = 0, width_ = 0, mlp_ = 0, max_rank_ = 0;
    size_t pairs_ = 0;
};

}  // namespace helios
