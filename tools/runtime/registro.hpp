// Registro de helios_runtime: una línea por turno en stderr (ver registro.cpp).
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

#include "inference_session.hpp"

namespace helios::runtime {

double ms_desde(std::chrono::steady_clock::time_point t);

void apuntar_peticion(const std::string& sesion, const std::string& id, const char* fin,
                      double espera_ms, double anillos_ms, double total_ms,
                      const InferenceSession::TurnStats& st, uint64_t expertos_de_ram);

}  // namespace helios::runtime
