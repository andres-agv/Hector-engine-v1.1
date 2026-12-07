// Un `turn` de helios_runtime: mensajes, adjuntos y generación, con sus eventos.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include "cola.hpp"
#include "inference_session.hpp"
#include "sesiones.hpp"

namespace helios::runtime {

// Atiende la petición `turn` `p` sobre `session` (la sesión `sid`). `antes` es la
// posición del KV al sacarla de la cola y `sacada`, cuándo se sacó.
void atender_turno(const Peticion& p, const std::string& sid, InferenceSession& session,
                   Sesiones& sesiones, float temp, uint32_t antes,
                   std::chrono::steady_clock::time_point sacada);

}  // namespace helios::runtime
