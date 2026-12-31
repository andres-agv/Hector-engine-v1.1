// Dos pasos de Model::load (model_family.hpp): dónde viven los expertos que no caben en la VRAM,
// según la RAM que hay, y la ventana automática con la VRAM que queda tras cargar.

#include "model_family.hpp"
#include "vram_budget.hpp"
#include "expert_memory.hpp"
#include "expert_cpu_rule.hpp"
#include "host_ram.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace helios {
namespace {

// Ventana automática (Model::Config::auto_max_seq_len): lo que se deja fuera
// del KV al elegirla. Medido en el E4B el 29/10/2026, RTX 5070 Laptop:
// el primer prefill deja ~350 MiB reservados (cuBLAS y descompresión) que no
// dependen de la ventana, igual con 11k que con 126k tokens; la torre visual
// mapeada tiene un pico de 336 MiB. Margen para lo que ocupen otros procesos
// (en el sobremesa la misma GPU mueve los monitores). HELIOS_VRAM_RESERVA_MB
// sustituye la suma entera.
constexpr uint64_t kMiB = 1024ull * 1024;
constexpr uint64_t kReservaPrefill = 512 * kMiB;
constexpr uint64_t kReservaVision = 384 * kMiB;
constexpr uint64_t kMargenMinimo = 256 * kMiB;
constexpr uint32_t kVentanaAuxiliar = 4096;   // HexOS abre la auxiliar con 3072
constexpr uint32_t kPasoVentana = 1024;
// Si ni la mínima cabe con la reserva entera: ventana corta y margen recortado.
// Las reservas de prefill y visión ya llevan ~200 MiB de holgura sobre lo medido.
// Medido el 06/12/2026: 9B con un juego abierto, 1356 MiB libres, --ctx 4000 iba bien.
constexpr uint32_t kVentanaApurada = 2048;
constexpr uint64_t kMargenApurado = 64 * kMiB;
constexpr uint32_t kVentanaSinLimite = 32768; // si el HNF no declara su máximo

}  // namespace

// Lo que va a RAM se ancla, y anclar más de lo que hay no da un error: deja el
// sistema sin memoria. Se mira antes de cargar nada y, con caché de expertos, se
// elige dónde viven los que no están en VRAM según la RAM que hay (host_ram.hpp).
bool choose_host_memory(ModelState& s, std::string* error) {
    const auto [experts, top_k] = s.family->moe_counts(s.loader);
    const uint32_t slots = s.placement.expert_cache_slots;
    ExpertMemoryNeeds needs = expert_memory_needs(s.loader, slots, experts, top_k, s.split_active());
    const uint64_t available = host_ram_available();
    const uint64_t margin = host_ram_margin();
    // En Windows, además, lo anclado no puede pasar de la memoria compartida que el
    // sistema deja ver a la tarjeta. Con varias, la más pequeña.
    uint64_t shared_budget = 0;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) == cudaSuccess) {
        for (int d = 0; d < devices; ++d) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
            const uint64_t b = platform::gpu_shared_budget_bytes(
                reinterpret_cast<const unsigned char*>(prop.luid));
            if (b && (!shared_budget || b < shared_budget)) shared_budget = b;
        }
    }
    (void)cudaGetLastError();
    const uint64_t pin_limit = host_pin_limit(shared_budget);
    if (slots && needs.full) {
        // Sin pedirla, la CPU solo entra si se iba a acabar en el mapeo: si no, no hay nada que medir.
        const ExpertCpuRequest cpu_request = expert_cpu_request();
        const bool may_use_cpu = cpu_request == ExpertCpuRequest::Auto ||
            (cpu_request == ExpertCpuRequest::SiFalta &&
             choose_expert_memory(needs, available, host_ram_total(), margin, expert_memory_request(),
                                  pin_limit, cpu_request).cpu);
        if (may_use_cpu && needs.can_cpu && needs.can_ring) {
            ExpertCpuCase c;
            c.expert_bytes = needs.expert_bytes, c.layers = needs.expert_layers;
            c.experts = experts, c.slots = slots, c.top_k = top_k;
            const char* hilos = getenv("HELIOS_EXPERTOS_CPU_HILOS");
            c.link_gib_s = measure_link_gib_s();
            c.cpu_gib_s = measure_expert_cpu_gib_s(hilos ? atoi(hilos) : 0);
            const ExpertCpuEstimate e = estimate_expert_cpu(c);
            needs.cpu_pays = e.pays;
            std::cerr << "[modelo] expertos en la CPU: " << describe(c, e)
                      << (e.pays ? ": se usa la CPU si caben en la RAM" : ": no compensa") << std::endl;
        }
        const ExpertMemoryChoice choice = choose_expert_memory(
            needs, available, host_ram_total(), margin, expert_memory_request(), pin_limit, cpu_request);
        if (!choice.ok) {
            *error = choice.error;
            return false;
        }
        s.loader.set_expert_memory(choice.mode);
        s.secondary_loader.set_expert_memory(choice.mode);
        s.loader.set_expert_cpu(choice.cpu);
        s.loader.set_expert_ram(choice.pinned - needs.base, needs.expert_layers);
        s.secondary_loader.set_expert_ram(choice.pinned - needs.base, needs.expert_layers);
        std::cerr << "[modelo] expertos fuera de VRAM: " << expert_memory_name(choice.mode)
                  << (choice.cpu ? " y calculados en la CPU, " : ", ")
                  << (choice.pinned >> 20) << " MiB anclados (copia completa " << (needs.full >> 20)
                  << ", reserva " << (needs.reserve >> 20) << "; disponibles " << (available >> 20)
                  << ", margen " << (margin >> 20);
        if (pin_limit) std::cerr << ", anclable " << (pin_limit >> 20);
        std::cerr << ")" << std::endl;
    } else if (pin_limit && needs.base > pin_limit) {
        *error = "el sistema no deja anclar tanto: este modelo deja " + std::to_string(needs.base >> 20) +
                 " MiB en RAM anclada y la tarjeta solo puede ver " + std::to_string(pin_limit >> 20) +
                 " MiB de memoria compartida";
        return false;
    } else if (!host_ram_fits(needs.base)) {
        *error = "no hay RAM suficiente: este modelo deja " + std::to_string(needs.base >> 20) +
                 " MiB en RAM anclada y hay " + std::to_string(available >> 20) +
                 " MiB disponibles (se dejan " + std::to_string(margin >> 20) +
                 " MiB para el sistema)";
        return false;
    }
    return true;
}

bool choose_window_from_free_vram(ModelState& s, const Model::Config& config, std::string* error) {
    // Pesos, buffers y adaptadores ya están en VRAM: lo que queda libre
    // es lo que hay de verdad para el KV, monitores y otros procesos incluidos.
    const auto kv_bytes = [&](uint32_t n) { return s.family->session_bytes(s, n); };
    size_t libre = 0, total = 0;
    if (cudaMemGetInfo(&libre, &total) != cudaSuccess) {
        *error = "no pude medir la VRAM libre para elegir la ventana";
        return false;
    }
    // En Windows cudaMemGetInfo no siempre ve a los demás procesos (el escritorio, el
    // navegador, un juego): la ventana salía de más, la tarjeta se llenaba y WDDM pasaba a
    // la RAM lo que no cabía, sin error y mucho más lento (9B en una 2060 SUPER de 8 GB con
    // 28k, 2026-12-09). free_vram_bytes() se queda con lo menor de CUDA y de lo que WDDM
    // dice que no usa nadie; en Linux es lo mismo que cudaMemGetInfo.
    const size_t libre_cuda = libre;
    libre = std::min<size_t>(libre, free_vram_bytes());
    uint64_t reserva = kReservaPrefill + (s.multimodal ? kReservaVision : 0) +
                       kv_bytes(kVentanaAuxiliar) +
                       std::max<uint64_t>(kMargenMinimo, (uint64_t)total * 3 / 100);
    const char* reserva_env = getenv("HELIOS_VRAM_RESERVA_MB");
    const bool reserva_fija = reserva_env && *reserva_env;
    if (reserva_fija) reserva = strtoull(reserva_env, nullptr, 10) * kMiB;
    const uint32_t limite = s.model_config.get<uint32_t>("max_position_embeddings", 0);
    uint32_t techo = limite ? limite : kVentanaSinLimite;
    if (config.auto_max_seq_cap) techo = std::min(techo, config.auto_max_seq_cap);
    techo -= techo % kPasoVentana;
    uint32_t elegida = 0;
    for (uint32_t n = techo; n >= kVentanaMinima; n -= kPasoVentana) {
        if (kv_bytes(n) + reserva <= libre) {
            elegida = n;
            break;
        }
    }
    // Con la tarjeta apurada (un juego abierto) es mejor una ventana corta que no
    // cargar: se quita la reserva de la ventana auxiliar y se recorta el margen, y
    // se prueba de kVentanaMinima hacia abajo. Lo que necesita el prefill (y la
    // visión) se respeta siempre. Con HELIOS_VRAM_RESERVA_MB manda esa reserva.
    const uint64_t apurada = kReservaPrefill + (s.multimodal ? kReservaVision : 0) + kMargenApurado;
    if (!elegida && !reserva_fija) {
        for (uint32_t n = std::min(techo, kVentanaMinima); n >= kVentanaApurada; n -= kPasoVentana) {
            if (kv_bytes(n) + apurada <= libre) {
                elegida = n;
                reserva = apurada;
                std::cerr << "[modelo] AVISO: la VRAM va justa; ventana reducida a " << n
                          << " tokens sin reserva para la ventana auxiliar" << std::endl;
                break;
            }
        }
    }
    if (!elegida) {
        *error = "no cabe una ventana de " + std::to_string(reserva_fija ? kVentanaMinima : kVentanaApurada) +
                 " tokens: quedan " + std::to_string(libre / kMiB) +
                 " MiB libres con el modelo cargado y la reserva es de " +
                 std::to_string((reserva_fija ? reserva : apurada) / kMiB) + " MiB";
        return false;
    }
    s.max_seq_len = elegida;
    s.info.memory = Model::MemoryPlan{true, total, libre, reserva, kv_bytes(elegida),
                                      limite, config.auto_max_seq_cap};
    std::cerr << "[modelo] ventana automática: " << elegida << " tokens (libres "
              << libre / kMiB << " MiB";
    if (libre != libre_cuda) std::cerr << " de " << libre_cuda / kMiB << " que ve CUDA";
    std::cerr << ", reserva " << reserva / kMiB << " MiB, KV "
              << kv_bytes(elegida) / kMiB << " MiB)" << std::endl;
    return true;
}

}  // namespace helios
