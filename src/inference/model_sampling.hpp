#pragma once
// El muestreo por defecto de un modelo: el que su fabricante publica, que viaja en el HNF
// (propiedades `sampling_*`, docs/HNFV10.md §26 del conversor), completado con el del motor.
//
// De más a menos manda: lo que pide el turno, lo fijado al arrancar (`--temp`, HELIOS_TOPK,
// HELIOS_TOPP, HELIOS_REP), el HNF y, si no lo dice nadie, el motor.
#include "hnf_model_config.hpp"

#include <initializer_list>
#include <string>

namespace helios {

struct SamplingValues {
    float temperature = 0.7f;
    int top_k = 50;
    float top_p = 0.9f;
    float repetition_penalty = 1.0f;
};

struct ModelSampling {
    SamplingValues thinking;      // turnos con razonamiento
    SamplingValues no_thinking;   // sin él: lo mismo salvo que el HNF diga otra cosa
    bool from_model = false;      // el HNF trae algo de esto

    const SamplingValues& of(bool thinks) const { return thinks ? thinking : no_thinking; }
};

// Lo fijado al arrancar. Temperatura negativa, o 0 en los demás: no se ha fijado.
struct FixedSampling {
    float temperature = -1.0f;
    int top_k = 0;
    float top_p = 0.0f;
    float repetition_penalty = 0.0f;
};

inline ModelSampling model_sampling(const ModelConfig& config, const SamplingValues& engine,
                                    const FixedSampling& fixed) {
    ModelSampling out;
    const auto read = [&](const std::string& prefix, SamplingValues v) {
        for (const char* name : {"temperature", "top_k", "top_p", "repetition_penalty"})
            out.from_model = out.from_model || config.has(prefix + name);
        v.temperature = config.get<float>(prefix + "temperature", v.temperature);
        v.top_k = config.get<int>(prefix + "top_k", v.top_k);
        v.top_p = config.get<float>(prefix + "top_p", v.top_p);
        v.repetition_penalty = config.get<float>(prefix + "repetition_penalty", v.repetition_penalty);
        return v;
    };
    out.thinking = read("sampling_", engine);
    out.no_thinking = read("sampling_no_thinking_", out.thinking);
    for (SamplingValues* v : {&out.thinking, &out.no_thinking}) {
        if (fixed.temperature >= 0.0f) v->temperature = fixed.temperature;
        if (fixed.top_k > 0) v->top_k = fixed.top_k;
        if (fixed.top_p > 0.0f) v->top_p = fixed.top_p;
        if (fixed.repetition_penalty > 0.0f) v->repetition_penalty = fixed.repetition_penalty;
    }
    return out;
}

// Lo que el HNF pide y el motor no sabe hacer, para decirlo al cargar.
inline std::string unsupported_sampling(const ModelConfig& config) {
    std::string out;
    for (const char* prefix : {"sampling_", "sampling_no_thinking_"})
        for (const char* name : {"min_p", "presence_penalty"}) {
            const std::string key = std::string(prefix) + name;
            if (config.get<float>(key, 0.0f) != 0.0f) out += (out.empty() ? "" : ", ") + key;
        }
    return out;
}

}  // namespace helios
