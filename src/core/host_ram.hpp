// src/core/host_ram.hpp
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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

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

// Lo que se puede anclar como mucho aunque haya RAM: en Windows, la memoria compartida
// que el sistema deja ver a la tarjeta (platform::gpu_shared_budget_bytes), menos un
// margen para lo que anclan después el contexto de CUDA, cuBLAS y los búferes de paso.
// 0 es sin límite. HELIOS_ANCLABLE_MB lo sustituye (para las pruebas, también en Linux).
constexpr uint64_t kPinBudgetMargin = 256ull << 20;

inline uint64_t host_pin_limit(uint64_t shared_budget) {
    const char* fake = std::getenv("HELIOS_ANCLABLE_MB");
    if (fake && *fake) return uint64_t(std::strtoull(fake, nullptr, 10)) << 20;
    if (shared_budget == 0) return 0;
    return shared_budget > kPinBudgetMargin ? shared_budget - kPinBudgetMargin : 1;
}

inline uint64_t host_ram_total() {
    const char* fake = std::getenv("HELIOS_RAM_TOTAL_MB");
    if (fake && *fake) return uint64_t(std::strtoull(fake, nullptr, 10)) << 20;
    return platform::total_ram_bytes();
}

// ============================================================================
// DÓNDE VIVEN LOS EXPERTOS QUE NO CABEN EN VRAM
// ============================================================================
//
// Un MoE con caché de expertos (expert_cache.hpp) lee de RAM los que no están en VRAM.
// Esos pueden estar en cinco sitios, y cada uno gasta una RAM distinta:
//
//   Completa  La copia entera de los expertos, anclada. Cada fallo de caché es una sola
//             copia por PCIe: la más rápida (medido en Linux, 4070 Ti: el 26B a 55-69
//             tok/s contra 44-58 con reserva, y el Qwen 3.6 35B con 104 huecos a 56-68
//             contra 44-56). Es la que más RAM ancla.
//   Reserva   Solo los que no están en VRAM, anclados y leídos directamente del fichero:
//             la copia entera no llega a existir. Cada fallo sube uno y baja otro.
//   Disco     La reserva cuando no cabe entera: la RAM que haya, anclada, es una segunda caché común
//             a las capas con expertos del mismo tamaño; el que falta se lee del fichero en el sitio del que lleva más
//             tiempo sin usarse. Lo que elige qué se queda en RAM es el motor y no el sistema.
//   Mapeo     Los expertos se quedan en el fichero mapeado, que es caché de disco y se
//             suelta si hace falta. En cada capa, antes de calcular los expertos, la CPU
//             copia los que faltan a un anillo anclado del tamaño de una capa, y la tarjeta
//             los lee de ahí. Solo ancla el anillo (unos 375 MiB en el Qwen 3.6 35B con 8
//             GB de VRAM), pero cada capa espera a la CPU y el decode va sin CUDA Graph.
//   Fichero   Solo Linux: los expertos se quedan en el fichero mapeado y la tarjeta los
//             lee por páginas. No ancla nada (la caché de disco se puede soltar), pero es
//             la más lenta.
//
// La completa solo se elige con holgura: lo que deja libre tiene que cubrir el margen y
// además una quinta parte de la RAM del equipo (al menos 4 GiB), porque esa RAM ya no
// vuelve mientras el modelo esté cargado y el resto del sistema sigue necesitando la suya.
// Esa holgura no pasa de la mitad de lo que ancla la copia: a un modelo pequeño no se le
// pide la de uno de 20 GB (el MiniCPM5 ancla 6,5 GB y exigía 15 libres en un equipo de 32).
// Si no, la reserva; si tampoco cabe, el disco (en Windows, solo si los que no están en VRAM no
// entran en la caché de disco, donde el mapeo va bien, o si falta menos de una décima parte de la reserva:
// Qwen4 hq3-hq8 con 40k en una RTX 5070 Laptop, 2026-12-31, a 104 MiB de lo que Windows deja anclar, lee a 735
// tok/s contra 420 del mapeo y escribe a 37 contra 32; con el 80 % escriben igual); luego el fichero (Linux); luego el mapeo; si nada cabe,
// no se carga. El fichero va antes que el mapeo porque es lo que se ha medido en Linux;
// en Windows no existe, así que allí el mapeo es lo que queda cuando la reserva no entra.
//
// En Windows hay además un tope para lo anclado que no depende de la RAM libre (ver
// host_pin_limit): el 2026-12-05 el Qwen 3.6 35B en una RTX 5070 Laptop de 8 GB con
// 31,6 GiB pasaba la cuenta de RAM y luego cudaHostAlloc fallaba a los 14.394 MiB de
// reserva, con 15.414 de presupuesto. Lo que no entra en ese tope no se elige.

// Expertos en la CPU (expert_cache_cpu.cpp): con el mapeo, los que no están en VRAM los calcula la
// CPU en decode. En una RTX 5070 Laptop dobla la velocidad del Gemma 26B, el Qwen4 35B y el Inkling
// si los que no están en VRAM caben en la RAM disponible; si no, la CPU espera al disco y puede ir peor
// que sin ella. Qwen4 35B (2026-12-17), media de ocho preguntas: 17 tok/s con 16 GB disponibles, 21-30
// con 18 y 31-34 con 20, contra unos 21 sin la CPU; necesita 18,4 entre el anillo y los expertos. La regla
// (HELIOS_EXPERTOS_CPU=auto) la usa cuando caben, salvo que la copia completa entre y
// al menos la mitad de los expertos esté en VRAM: ahí los fallos son pocos, y la completa lee antes
// el prompt.
// Además tiene que compensar: subir los que faltan ha de costar más que calcularlos, con el enlace y la
// CPU medidos al cargar (expert_cpu_rule.hpp). Con pocos fallos o el enlace rápido la CPU pierde.

enum class ExpertMemory { Completa, Reserva, Fichero, Mapeo, Disco };
enum class ExpertCpuRequest { No, SiFalta, Auto, Siempre };

// HELIOS_EXPERTOS_CPU: auto sigue la regla, 1 la pone siempre que se pueda y 0 no la usa. Sin nada, solo
// si los expertos acaban en el mapeo, el modo lento, y la cuenta dice que compensa. Con la ventana de 32k
// le pasa al Qwen4 hq3-hq8 en una RTX 5070 Laptop con 32 GB (2026-12-29): la reserva supera lo que Windows
// deja anclar, y va a 24 tok/s sin la CPU y a 37 con ella. La calidad es la misma (KL medida el 2026-12-20).
inline ExpertCpuRequest expert_cpu_request() {
    const char* value = std::getenv("HELIOS_EXPERTOS_CPU");
    if (!value || !*value) return ExpertCpuRequest::SiFalta;
    const std::string text(value);
    return text == "auto" ? ExpertCpuRequest::Auto : text == "1" ? ExpertCpuRequest::Siempre : ExpertCpuRequest::No;
}

inline const char* expert_memory_name(ExpertMemory mode) {
    switch (mode) {
        case ExpertMemory::Completa: return "copia completa anclada";
        case ExpertMemory::Reserva: return "reserva anclada leída del fichero";
        case ExpertMemory::Fichero: return "fichero mapeado";
        case ExpertMemory::Disco: return "RAM anclada como caché y el resto en el disco";
        case ExpertMemory::Mapeo: return "fichero mapeado con anillo anclado";
    }
    return "?";
}

struct ExpertMemoryNeeds {
    uint64_t base = 0;      // lo que se ancla en cualquier caso (tablas de embeddings...)
    uint64_t full = 0;      // la copia completa de los expertos, más su búfer de paso
    uint64_t reserve = 0;   // la reserva con los huecos elegidos, más su búfer de paso
    uint64_t ring = 0;      // el anillo de una capa (los que no están en VRAM), más su búfer de paso
    bool can_reserve = true;  // hay más huecos que top-k: la reserva necesita uno libre
    bool can_map = false;     // la tarjeta lee memoria paginable (Linux con HMM)
    uint64_t disk_min = 0;  // modo disco: lo mínimo para que quepan los de una capa de cada tamaño; 0 si no se puede
    bool can_ring = false;    // hay fichero del que leer y menos huecos que expertos
    bool can_cpu = false;     // la CPU sabe calcularlos: formato, AVX2 y una sola tarjeta
    bool mostly_cached = false;  // al menos la mitad de los expertos va en VRAM
    bool cpu_pays = true;     // la cuenta de expert_cpu_rule.hpp dice que la CPU compensa (solo con auto)
    uint64_t expert_bytes = 0;   // todos los expertos, sin búfer de paso
    uint32_t expert_layers = 0;  // capas con expertos
};

struct ExpertMemoryChoice {
    bool ok = false;
    ExpertMemory mode = ExpertMemory::Completa;
    bool cpu = false;       // los que no están en VRAM, en la CPU (solo con Mapeo)
    uint64_t pinned = 0;    // lo que va a quedar anclado
    std::string error;      // si !ok, por qué
};

// HELIOS_EXPERTOS_RAM=completa|reserva|disco|fichero|mapeo fuerza el modo (si cabe).
// HELIOS_EXPERTOS_RESERVA=0, de antes, equivale a pedir la completa.
inline int expert_memory_request() {
    const char* forced = std::getenv("HELIOS_EXPERTOS_RAM");
    if (forced && *forced) {
        const std::string value(forced);
        if (value == "completa") return int(ExpertMemory::Completa);
        if (value == "reserva") return int(ExpertMemory::Reserva);
        if (value == "fichero") return int(ExpertMemory::Fichero);
        if (value == "mapeo") return int(ExpertMemory::Mapeo);
        if (value == "disco") return int(ExpertMemory::Disco);
        return -2;  // valor desconocido: se dice al cargar
    }
    const char* off = std::getenv("HELIOS_EXPERTOS_RESERVA");
    if (off && *off == '0') return int(ExpertMemory::Completa);
    return -1;
}

// La regla, sin tocar el sistema: `available`, `total` y `margin` en bytes; `total` 0 si
// no se sabe (entonces la holgura es solo el mínimo de 4 GiB). `forced` como lo devuelve
// expert_memory_request().
// `pin_limit` es lo que el sistema deja anclar como mucho (host_pin_limit); 0 sin límite.
inline ExpertMemoryChoice choose_expert_memory(const ExpertMemoryNeeds& needs, uint64_t available,
                                               uint64_t total, uint64_t margin, int forced,
                                               uint64_t pin_limit = 0,
                                               ExpertCpuRequest cpu = ExpertCpuRequest::No) {
    ExpertMemoryChoice out;
    const uint64_t usable = available > margin ? available - margin : 0;
    const auto pinnable = [&](uint64_t bytes) { return pin_limit == 0 || bytes <= pin_limit; };
    const auto fits = [&](uint64_t bytes) { return bytes <= usable && pinnable(bytes); };
    const uint64_t complete = needs.base + needs.full;
    const uint64_t comfort = std::min(std::max<uint64_t>(4ull << 30, total / 5), complete / 2);
    const uint64_t reserve = needs.base + needs.reserve;
    const uint64_t ring = needs.base + needs.ring;
    const auto mib = [](uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; };
    const auto take = [&](ExpertMemory mode, uint64_t pinned) {
        out.ok = true;
        out.mode = mode;
        out.pinned = pinned;
        return out;
    };
    // Para la CPU, además del anillo tienen que entrar en la caché de disco los que no están en VRAM,
    // que son los de la reserva. Sin margen: esa caché no se ancla y el sistema la recupera.
    const bool cpu_fits = ring + needs.reserve <= available;
    // Modo disco: toda la RAM que se pueda anclar, sin pasar de la reserva.
    const uint64_t disk_min = needs.base + needs.disk_min;
    const uint64_t disk = std::max(disk_min, std::min(reserve, pin_limit ? std::min(usable, pin_limit) : usable));
    if (forced == -2) {
        out.error = "HELIOS_EXPERTOS_RAM solo admite completa, reserva, disco, fichero o mapeo";
        return out;
    }
    if (forced >= 0) {
        const ExpertMemory mode = ExpertMemory(forced);
        if (mode == ExpertMemory::Reserva && !needs.can_reserve) {
            out.error = "HELIOS_EXPERTOS_RAM=reserva necesita más huecos de caché que expertos por token";
            return out;
        }
        if (mode == ExpertMemory::Fichero && !needs.can_map) {
            out.error = "HELIOS_EXPERTOS_RAM=fichero necesita que la tarjeta lea memoria paginable "
                        "(solo el driver de Linux lo ofrece)";
            return out;
        }
        if (mode == ExpertMemory::Mapeo && !needs.can_ring) {
            out.error = "HELIOS_EXPERTOS_RAM=mapeo necesita el fichero del modelo y menos huecos de caché que expertos";
            return out;
        }
        if (mode == ExpertMemory::Disco && !needs.disk_min) {
            out.error = "HELIOS_EXPERTOS_RAM=disco necesita el fichero del modelo y al menos dos huecos de caché más "
                        "que expertos por token";
            return out;
        }
        const uint64_t pinned = mode == ExpertMemory::Completa ? complete
                              : mode == ExpertMemory::Disco ? disk
                              : mode == ExpertMemory::Reserva ? reserve
                              : mode == ExpertMemory::Mapeo ? ring : needs.base;
        if (fits(pinned)) {
            out.cpu = mode == ExpertMemory::Mapeo && needs.can_cpu &&
                      (cpu == ExpertCpuRequest::Siempre ||
                       (cpu == ExpertCpuRequest::Auto && cpu_fits && needs.cpu_pays));
            return take(mode, pinned);
        }
        if (pinned <= usable && !pinnable(pinned)) {
            out.error = std::string("el sistema no deja anclar los expertos en ") + expert_memory_name(mode) +
                        ": hacen falta " + mib(pinned) + " y la tarjeta solo puede ver " + mib(pin_limit) +
                        " de memoria compartida (en Windows, como mucho la mitad de la RAM)";
            return out;
        }
        out.error = std::string("no hay RAM suficiente para los expertos en ") + expert_memory_name(mode) +
                    ": hacen falta " + mib(pinned) + " anclados y hay " + mib(available) +
                    " disponibles (se dejan " + mib(margin) + " para el sistema)";
        return out;
    }
    const bool comfortable = complete <= usable && usable - complete >= comfort && pinnable(complete);
    if (needs.can_cpu && needs.can_ring && fits(ring) &&
        (cpu == ExpertCpuRequest::Siempre ||
         (cpu == ExpertCpuRequest::Auto && cpu_fits && needs.cpu_pays &&
          !(comfortable && needs.mostly_cached)))) {
        out.cpu = true;
        return take(ExpertMemory::Mapeo, ring);
    }
    if (comfortable) {
        return take(ExpertMemory::Completa, complete);
    }
    if (needs.can_reserve && fits(reserve)) return take(ExpertMemory::Reserva, reserve);
    // Con casi todos en la RAM anclada, el disco gana al mapeo aunque el fichero quepa en la caché del sistema.
    const bool disk_nearly_reserve = disk >= needs.base + needs.reserve / 10 * 9;
    if (needs.disk_min && fits(disk) && (needs.can_map || !cpu_fits || disk_nearly_reserve)) return take(ExpertMemory::Disco, disk);
    if (needs.can_map && fits(needs.base)) return take(ExpertMemory::Fichero, needs.base);
    if (needs.can_ring && fits(ring)) {
        out.cpu = cpu == ExpertCpuRequest::SiFalta && needs.can_cpu && cpu_fits && needs.cpu_pays;
        return take(ExpertMemory::Mapeo, ring);
    }
    const uint64_t smallest = needs.can_ring ? ring : needs.can_reserve ? reserve : complete;
    if (smallest <= usable && !pinnable(smallest)) {
        out.error = "el sistema no deja anclar tanto: los expertos que no caben en VRAM necesitan " +
                    mib(smallest) + " anclados y la tarjeta solo puede ver " + mib(pin_limit) +
                    " de memoria compartida (en Windows, como mucho la mitad de la RAM, aunque haya " +
                    mib(available) + " libres); con más VRAM libre irían menos expertos a RAM";
        return out;
    }
    out.error = "no hay RAM suficiente: los expertos que no caben en VRAM necesitan " +
                mib(smallest) + " anclados";
    if (!needs.can_map && !needs.can_ring) out.error += " (en este sistema no se pueden leer del fichero mapeado)";
    out.error += " y hay " + mib(available) + " disponibles (se dejan " + mib(margin) +
                 " para el sistema); con más VRAM libre irían menos expertos a RAM";
    return out;
}

}  // namespace helios
