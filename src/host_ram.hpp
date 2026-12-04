// src/host_ram.hpp
// ============================================================================
// RAM DEL ANFITRIÓN — mirar antes de anclar
// ============================================================================
//
// La RAM anclada (cudaHostAlloc) no se puede paginar. Pedir más de la que hay no
// devuelve un error limpio: en Linux el sistema se queda sin memoria y cae entero
// (pasó dos veces el 2026-12-04 con el Qwen 3.6 35B forzado a 64 huecos en un
// equipo de 30 GB). Por eso quien va a anclar mucho pregunta aquí primero.

#pragma once

#include "platform.hpp"

#include <cstdint>
#include <cstdlib>

namespace helios {

// Lo que se deja siempre libre para el sistema y el escritorio.
// HELIOS_RAM_RESERVA_MB lo cambia.
inline uint64_t host_ram_margin() {
    const char* custom = std::getenv("HELIOS_RAM_RESERVA_MB");
    return custom && *custom ? uint64_t(std::strtoull(custom, nullptr, 10)) << 20 : 2048ull << 20;
}

// RAM disponible ahora. HELIOS_RAM_DISPONIBLE_MB la sustituye (para las pruebas:
// simular un equipo con poca RAM sin tener que llenarla). `known` queda en false
// si el sistema no lo dice.
inline uint64_t host_ram_available(bool* known = nullptr) {
    const char* fake = std::getenv("HELIOS_RAM_DISPONIBLE_MB");
    if (fake && *fake) {
        if (known) *known = true;
        return uint64_t(std::strtoull(fake, nullptr, 10)) << 20;
    }
    const uint64_t bytes = platform::available_ram_bytes();
    if (known) *known = bytes != 0;
    return bytes;
}

// ¿Se pueden anclar `bytes` dejando el margen libre? Si el sistema no dice
// cuánta RAM hay, se deja pasar: es lo que se hacía antes.
inline bool host_ram_fits(uint64_t bytes) {
    bool known = false;
    const uint64_t available = host_ram_available(&known);
    if (!known) return true;
    const uint64_t margin = host_ram_margin();
    return available > margin && bytes <= available - margin;
}

}  // namespace helios
