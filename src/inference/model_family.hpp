#pragma once

// Lo que la carga de un modelo (Model::load) necesita saber de su familia: cómo se reparte la
// memoria, qué se monta tras cargar los pesos, su visión y el estado de sus sesiones. Es a la
// carga lo que SessionState (session_state.hpp) es al turno.
//
//   inference_model_graph.cpp     los que van por el GraphBuilder: Gemma 4 y los demás
//   inference_model_inkling2.cpp  Inkling 2, con su propio paso
//   inference_model_glimmer.cpp   Muse Glimmer, con su propio paso
//
// Un modelo con otra forma de cargarse añade su ModelFamily y su línea en make_model_family; no
// ramas en Model::load.

#include "inference_session_internal.hpp"
#include "model_capabilities.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace helios {

// La ventana con la que se carga. `automatic`: se elige con los pesos ya puestos y la VRAM libre
// medida (choose_window_from_free_vram); si no, `tokens` es la definitiva.
struct LoadWindow {
    uint32_t tokens = 0;
    bool automatic = false;
};

// Los expertos de cada capa y cuántos elige cada token; ceros si el modelo no lleva.
struct MoeCounts {
    uint32_t experts = 0, top_k = 0;
};

class ModelFamily {
public:
    virtual ~ModelFamily() = default;

    // Con el fichero abierto y sin cargar nada: deja en `s.placement` dónde va cada cosa, y en
    // `window` la ventana si ya se puede decidir.
    virtual bool plan(ModelState& s, const Model::Config& config, LoadWindow& window, std::string* error) const = 0;
    virtual MoeCounts moe_counts(const HnfLoader& loader) const {
        return {uint32_t(loader.config().get<int64_t>("moe_experts", 0)),
                uint32_t(loader.config().get<int64_t>("moe_top_k", 0))};
    }

    // Si aplica las LoRA de la cabeza (head_lora.hpp); las sube su `finish`.
    virtual bool accepts_head_lora() const { return false; }

    // Con los pesos del texto y el tokenizer cargados: marcas del chat, caché de expertos y
    // memoria de trabajo del paso.
    virtual bool finish(ModelState& s, std::string* error) const = 0;
    // El muestreo del motor para lo que el HNF no diga.
    virtual SamplingValues engine_sampling() const { return {}; }
    // La visión que trae el propio HNF, si `finish` no la ha montado ya.
    virtual bool load_vision(ModelState&, const ModelCapabilities&, std::string*) const { return true; }

    // Lo que ocupa en VRAM el estado de una sesión con una ventana de `tokens`.
    virtual uint64_t session_bytes(const ModelState& s, uint32_t tokens) const = 0;
    virtual std::unique_ptr<SessionState> make_session_state(const SessionModel& model) const = 0;
    // El nombre de la arquitectura que se anuncia.
    virtual std::string architecture(const ModelCapabilities& caps) const { return caps.text_architecture; }
};

// La familia del HNF abierto en `loader`.
std::unique_ptr<ModelFamily> make_model_family(const HnfLoader& loader);
std::unique_ptr<ModelFamily> make_plain_family();
std::unique_ptr<ModelFamily> make_gemma4_family();
std::unique_ptr<ModelFamily> make_inkling2_family();
std::unique_ptr<ModelFamily> make_glimmer_family();

// Pasos de Model::load que valen para todas (inference_model_memory.cpp, inference_model_info.cpp).
constexpr uint32_t kVentanaMinima = 4096;
// Si lo que va a RAM cabe en ella, y dónde viven los expertos que no están en VRAM.
bool choose_host_memory(ModelState& s, std::string* error);
// La ventana mayor que cabe en la VRAM que queda con todo cargado.
bool choose_window_from_free_vram(ModelState& s, const Model::Config& config, std::string* error);
// El muestreo del modelo y del motor.
void choose_sampling(ModelState& s, const Model::Config& config);
// Lo que el modelo anuncia a quien lo usa (Model::Info) y los tokens que no puede escribir.
void publish_info(ModelState& s, const ModelCapabilities& caps);

}  // namespace helios
