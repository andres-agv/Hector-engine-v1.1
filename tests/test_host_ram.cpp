// La comprobación de RAM antes de anclar (src/core/host_ram.hpp).
//
// Sin argumentos: la consulta al sistema y la regla de "cabe o no cabe".
// Con un HNF: el modelo se niega a cargar, con un mensaje claro y sin tocar la
// GPU, cuando la RAM disponible (simulada con HELIOS_RAM_DISPONIBLE_MB) no da
// para lo que tendría que anclar.
//
// uso: test_host_ram [modelo.hnf]

#include "expert_cpu_rule.hpp"
#include "host_ram.hpp"
#include "inference_session.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace helios;

static void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char** argv) {
    try {
        const uint64_t real = platform::available_ram_bytes();
        std::cout << "RAM disponible: " << (real >> 20) << " MiB" << std::endl;
        require(real > (64ull << 20), "el sistema no dice cuánta RAM hay disponible");
        require(real < (1ull << 50), "RAM disponible absurda");

        // Con 10 GiB disponibles y 2 de margen caben 8 GiB justos, no más.
        platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "10240");
        platform::set_env("HELIOS_RAM_RESERVA_MB", "2048");
        require(host_ram_available() == (10240ull << 20), "no se respeta HELIOS_RAM_DISPONIBLE_MB");
        require(host_ram_fits(0), "cero bytes no caben");
        require(host_ram_fits(8192ull << 20), "8 GiB deberían caber en 10 con 2 de margen");
        require(!host_ram_fits((8192ull << 20) + 1), "cabe más de lo disponible menos el margen");
        // Con menos RAM que margen no cabe nada, y la resta no da la vuelta.
        platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "1024");
        require(!host_ram_fits(1), "cabe algo con menos RAM que margen");
        platform::set_env("HELIOS_RAM_RESERVA_MB", "0");
        require(host_ram_fits(1024ull << 20) && !host_ram_fits((1024ull << 20) + 1), "margen 0 mal aplicado");
        require(platform::total_ram_bytes() >= real, "la RAM total es menor que la disponible");

        // Dónde dejar los expertos que no caben en VRAM. Números de un equipo de 30 GiB con
        // 26 disponibles y 2 de margen (el de las caídas del 2026-12-04).
        const uint64_t GiB = 1ull << 30;
        const auto choose = [&](const ExpertMemoryNeeds& n, uint64_t available, int forced = -1) {
            return choose_expert_memory(n, available, 30 * GiB, 2 * GiB, forced);
        };
        ExpertMemoryNeeds qwen35b;   // Qwen 3.6 35B, 104 de 256 huecos en una 4070 Ti
        qwen35b.base = GiB;
        qwen35b.full = 20 * GiB;
        qwen35b.reserve = 14 * GiB;
        qwen35b.can_map = true;
        ExpertMemoryNeeds gemma26b;  // Gemma 4 26B, 61 de 128 huecos
        gemma26b.base = GiB / 2;
        gemma26b.full = 13 * GiB;
        gemma26b.reserve = 7 * GiB;
        // La completa del 35B cabría, pero dejaría 3 GiB: sin holgura, va a la reserva.
        auto c = choose(qwen35b, 26 * GiB);
        require(c.ok && c.mode == ExpertMemory::Reserva && c.pinned == 15 * GiB, "35B en 30 GiB: debía ir a la reserva");
        // El 26B deja de sobra: copia completa, la rápida.
        c = choose(gemma26b, 26 * GiB);
        require(c.ok && c.mode == ExpertMemory::Completa && c.pinned == 13 * GiB + GiB / 2, "26B en 30 GiB: debía ir completo");
        // A un modelo pequeño no se le pide la holgura de uno grande. MiniCPM5 hq31e en un
        // equipo de 32 GB con 12.650 MiB disponibles (2026-12-15): ancla 6.527, quedan libres
        // 4.075 además del margen, y va completo. Con 11 GiB ya no llega y va a la reserva.
        ExpertMemoryNeeds minicpm;
        minicpm.base = 302ull << 20;
        minicpm.full = 6225ull << 20;
        minicpm.reserve = 2721ull << 20;
        c = choose_expert_memory(minicpm, 12650ull << 20, 32366ull << 20, 2 * GiB, -1);
        require(c.ok && c.mode == ExpertMemory::Completa, "MiniCPM5 con 12,6 GB libres: debía ir completo");
        c = choose_expert_memory(minicpm, 11 * GiB, 32366ull << 20, 2 * GiB, -1);
        require(c.ok && c.mode == ExpertMemory::Reserva, "MiniCPM5 con 11 GiB libres: debía ir a la reserva");
        // Expertos en la CPU, con los números de una RTX 5070 Laptop y 32 GB (2026-12-17).
        {
            const uint64_t MB = 1ull << 20, total = 32366 * MB, limit = 15084 * MB;
            const auto cpu = [&](const ExpertMemoryNeeds& n, uint64_t mib, ExpertCpuRequest r, int forced = -1) {
                return choose_expert_memory(n, mib * MB, total, 2 * GiB, forced, limit, r);
            };
            ExpertMemoryNeeds qwen4;   // 33 de 256 huecos; la reserva no se puede anclar en Windows
            qwen4.base = 1000 * MB;
            qwen4.full = 19824 * MB;
            qwen4.reserve = 17144 * MB;
            qwen4.ring = 519 * MB;
            qwen4.can_ring = qwen4.can_cpu = true;
            c = cpu(qwen4, 21900, ExpertCpuRequest::Auto);
            require(c.ok && c.cpu && c.mode == ExpertMemory::Mapeo && c.pinned == 1519 * MB, "Qwen4 con 21,9 GB: debía ir a la CPU");
            require(cpu(qwen4, 18663, ExpertCpuRequest::Auto).cpu, "Qwen4 con lo justo: debía ir a la CPU");
            require(!cpu(qwen4, 18662, ExpertCpuRequest::Auto).cpu, "Qwen4 con 1 MB de menos: no debía ir a la CPU");
            c = cpu(qwen4, 16600, ExpertCpuRequest::Auto);
            require(c.ok && !c.cpu && c.mode == ExpertMemory::Mapeo, "Qwen4 con 16,6 GB: no debía ir a la CPU");
            require(cpu(qwen4, 16600, ExpertCpuRequest::Siempre).cpu, "Qwen4: con 1 debía ir a la CPU aunque no quepa");
            require(!cpu(qwen4, 21900, ExpertCpuRequest::No).cpu, "sin pedirla no debía ir a la CPU");
            require(!cpu(qwen4, 16600, ExpertCpuRequest::Auto, int(ExpertMemory::Mapeo)).cpu, "mapeo forzado sin RAM: sin CPU");
            // Sin pedirla: solo cuando se iba a acabar en el mapeo.
            const auto unasked = [&](const ExpertMemoryNeeds& n, uint64_t mib, uint64_t pin) {
                return choose_expert_memory(n, mib * MB, 32366 * MB, 2048 * MB, -1, pin * MB, ExpertCpuRequest::SiFalta);
            };
            c = unasked(qwen4, 24000, 15084);
            require(c.ok && c.mode == ExpertMemory::Mapeo && c.cpu, "sin pedirla y sin sitio para la reserva: CPU");
            c = unasked(qwen4, 24000, 0);
            require(c.ok && c.mode != ExpertMemory::Mapeo && !c.cpu, "sin pedirla y con sitio para la reserva: sin CPU");
            require(!unasked(qwen4, 16600, 15084).cpu, "sin pedirla y sin RAM para leerlos: sin CPU");
            c = cpu(qwen4, 21900, ExpertCpuRequest::Siempre, int(ExpertMemory::Completa));
            require(!c.cpu, "con otro modo forzado no hay CPU");
            qwen4.can_cpu = false;
            require(!cpu(qwen4, 21900, ExpertCpuRequest::Siempre).cpu, "sin AVX2 o con otro formato no hay CPU");
            // El MiniCPM5 hq4 (98 de 160) entra completo y falla poco: se queda como estaba.
            ExpertMemoryNeeds small = minicpm;
            small.full = 7885 * MB;
            small.reserve = 3093 * MB;
            small.ring = 175 * MB;
            small.can_ring = small.can_cpu = small.mostly_cached = true;
            c = cpu(small, 25057, ExpertCpuRequest::Auto);
            require(c.mode == ExpertMemory::Completa && !c.cpu, "MiniCPM5 con RAM de sobra: debía ir completo");
            c = cpu(small, 9000, ExpertCpuRequest::Auto);
            require(c.mode == ExpertMemory::Mapeo && c.cpu, "MiniCPM5 sin RAM para la completa: debía ir a la CPU");
            // Si la cuenta dice que no compensa, auto no la usa; con 1, sí.
            qwen4.can_cpu = true;
            qwen4.cpu_pays = false;
            require(!cpu(qwen4, 21900, ExpertCpuRequest::Auto).cpu, "Qwen4: si no compensa, auto no usa la CPU");
            require(cpu(qwen4, 21900, ExpertCpuRequest::Siempre).cpu, "Qwen4: con 1 va a la CPU aunque no compense");
        }
        // La cuenta de si la CPU compensa, con los cuatro casos medidos en una RTX 4070 Ti (PCIe 3.0,
        // 12,2 GiB/s) con un Ryzen 7 5700X (36 GiB/s), el 2026-12-20.
        {
            const uint64_t MB = 1ull << 20;
            const auto pays = [&](uint64_t mib, uint32_t layers, uint32_t experts, uint32_t slots, double link,
                                  double cpu_rate) {
                ExpertCpuCase k;
                k.expert_bytes = mib * MB, k.layers = layers, k.experts = experts, k.slots = slots, k.top_k = 8;
                k.link_gib_s = link, k.cpu_gib_s = cpu_rate;
                return estimate_expert_cpu(k);
            };
            const ExpertCpuEstimate gemma8 = pays(13974, 30, 128, 25, 12.2, 36.0);
            require(gemma8.pays && gemma8.mib_per_token > 140 && gemma8.mib_per_token < 200,
                    "Gemma 26B con 25 de 128 huecos: la CPU compensa (medido, +37 %)");
            require(pays(17008, 40, 256, 49, 12.2, 36.0).pays, "Qwen4 hq3 con 49 de 256: compensa (medido, +27 %)");
            require(!pays(19824, 40, 256, 89, 12.2, 36.0).pays, "Qwen4 con 89 de 256: empate, no se cambia");
            require(!pays(17008, 40, 256, 104, 12.2, 36.0).pays, "Qwen4 hq3 con 104 de 256: no compensa (medido, -5 %)");
            require(!pays(13974, 30, 128, 58, 12.2, 36.0).pays, "Gemma 26B con 58 de 128: pocos fallos, no compensa");
            // No vale cualquier equipo: con una CPU lenta no, y con el enlace estrecho antes.
            require(!pays(13974, 30, 128, 25, 12.2, 6.0).pays, "con una CPU cuatro veces más lenta no compensa");
            require(pays(19824, 40, 256, 89, 5.0, 36.0).pays, "con el enlace a 5 GiB/s el Qwen4 con 89 huecos sí");
            require(!pays(13974, 30, 128, 25, 0.0, 36.0).pays && !pays(13974, 30, 128, 25, 12.2, 0.0).pays,
                    "sin medida del enlace o de la CPU no se da por buena");
            require(!pays(13974, 30, 128, 128, 12.2, 36.0).pays, "con todos en VRAM no hay nada que calcular");
        }
        // Con 12 GiB disponibles el 35B no cabe ni con reserva: en Linux, al fichero; donde
        // no se puede mapear, no carga, y lo dice.
        c = choose(qwen35b, 12 * GiB);
        require(c.ok && c.mode == ExpertMemory::Fichero && c.pinned == GiB, "35B en 12 GiB: debía ir al fichero");
        qwen35b.can_map = false;
        c = choose(qwen35b, 12 * GiB);
        require(!c.ok && c.error.find("no hay RAM suficiente") != std::string::npos, "35B sin mapa: debía negarse");
        qwen35b.can_map = true;
        // Sin hueco libre para intercambiar no hay reserva posible.
        qwen35b.can_reserve = false;
        c = choose(qwen35b, 26 * GiB);
        require(c.ok && c.mode == ExpertMemory::Fichero, "sin reserva posible debía ir al fichero");
        qwen35b.can_reserve = true;
        // Con menos RAM que margen no cabe nada, ni las tablas.
        c = choose(qwen35b, GiB);
        require(!c.ok, "cargó con menos RAM que margen");
        // Forzado: se respeta si cabe, aunque no haya holgura; si no cabe, error claro.
        c = choose(qwen35b, 26 * GiB, int(ExpertMemory::Completa));
        require(c.ok && c.mode == ExpertMemory::Completa, "no se respetó la completa forzada");
        c = choose(qwen35b, 12 * GiB, int(ExpertMemory::Completa));
        require(!c.ok && c.error.find("copia completa") != std::string::npos, "completa forzada sin RAM: debía negarse");
        qwen35b.can_map = false;
        c = choose(qwen35b, 26 * GiB, int(ExpertMemory::Fichero));
        require(!c.ok && c.error.find("paginable") != std::string::npos, "fichero forzado sin mapa: debía negarse");
        c = choose(qwen35b, 26 * GiB, -2);
        require(!c.ok && c.error.find("HELIOS_EXPERTOS_RAM") != std::string::npos, "valor desconocido sin error");
        // El tope de Windows para lo anclado (memoria compartida de la GPU). Números del
        // Qwen 3.6 35B en la RTX 5070 Laptop de 8 GB y 31,6 GiB (2026-12-05): la RAM daba
        // para la reserva, pero cudaHostAlloc falló a los 14.394 MiB con 15.414 de
        // presupuesto.
        {
            const uint64_t MiB = 1ull << 20;
            ExpertMemoryNeeds laptop;
            laptop.base = 1030 * MiB;
            laptop.full = 18544 * MiB;
            laptop.reserve = 14955 * MiB;
            const uint64_t avail = 19007 * MiB, total = 32358 * MiB, margin = 2048 * MiB;
            const uint64_t limit = host_pin_limit(15414 * MiB);
            require(limit == (15414 - 256) * MiB, "el tope anclable no descuenta el margen");
            c = choose_expert_memory(laptop, avail, total, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Reserva, "sin tope, la reserva cabía en la RAM");
            c = choose_expert_memory(laptop, avail, total, margin, -1, limit);
            require(!c.ok && c.error.find("memoria compartida") != std::string::npos,
                    "con el tope de Windows debía negarse hablando de él: " + c.error);
            c = choose_expert_memory(laptop, avail, total, margin, int(ExpertMemory::Reserva), limit);
            require(!c.ok && c.error.find("memoria compartida") != std::string::npos,
                    "reserva forzada por encima del tope: debía negarse hablando de él");
            // Por debajo del tope no cambia nada, y la completa no se elige si no entra en él
            // aunque la RAM sobre.
            c = choose_expert_memory(laptop, 64000 * MiB, 64000 * MiB, margin, -1, 16000 * MiB);
            require(c.ok && c.mode == ExpertMemory::Reserva, "la completa no entraba en el tope: tocaba la reserva");
            c = choose_expert_memory(laptop, 64000 * MiB, 64000 * MiB, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Completa, "sin tope y con RAM de sobra, la completa");
            // Con el mapeo, en el mismo caso solo se ancla el anillo de una capa: entra.
            ExpertMemoryNeeds mapped = laptop;
            mapped.can_ring = true;
            mapped.ring = (375 + 64) * MiB;
            c = choose_expert_memory(mapped, avail, total, margin, -1, limit);
            require(c.ok && c.mode == ExpertMemory::Mapeo && c.pinned == (1030 + 375 + 64) * MiB,
                    "con el tope de Windows y anillo, tocaba el mapeo: " + c.error);
            c = choose_expert_memory(mapped, avail, total, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Reserva, "si la reserva entra, va antes que el mapeo");
            c = choose_expert_memory(mapped, 1200 * MiB + margin, total, margin, -1, limit);
            require(!c.ok && c.error.find("1469 MiB") != std::string::npos && c.error.find("no se pueden leer") == std::string::npos,
                    "sin RAM ni para el anillo, el error da lo que pide el anillo: " + c.error);
            c = choose_expert_memory(mapped, avail, total, margin, int(ExpertMemory::Mapeo));
            require(c.ok && c.mode == ExpertMemory::Mapeo, "mapeo forzado");
            c = choose_expert_memory(laptop, avail, total, margin, int(ExpertMemory::Mapeo));
            require(!c.ok && c.error.find("mapeo") != std::string::npos, "mapeo forzado sin anillo posible: debía negarse");
            // En Linux con HMM el fichero sigue yendo antes que el mapeo.
            mapped.can_map = true;
            c = choose_expert_memory(mapped, avail, total, margin, -1, limit);
            require(c.ok && c.mode == ExpertMemory::Fichero, "con HMM, el fichero antes que el mapeo");
            // Modo disco: con HMM va antes que el fichero, con toda la RAM que se pueda anclar.
            mapped.disk_min = 700 * MiB;
            c = choose_expert_memory(mapped, 10240 * MiB, total, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Disco && c.pinned == 8192 * MiB, "sin sitio para la reserva, tocaba el disco");
            c = choose_expert_memory(mapped, avail, total, margin, -1, limit);
            require(c.ok && c.mode == ExpertMemory::Disco && c.pinned == limit, "el disco no pasa del tope anclable");
            c = choose_expert_memory(mapped, avail, total, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Reserva, "si la reserva entra, va antes que el disco");
            c = choose_expert_memory(mapped, avail, total, margin, int(ExpertMemory::Disco));
            require(c.ok && c.mode == ExpertMemory::Disco && c.pinned == 15985 * MiB, "el disco no pasa de la reserva");
            c = choose_expert_memory(mapped, 1700 * MiB + margin, total, margin, -1);
            require(c.ok && c.mode == ExpertMemory::Fichero, "sin RAM ni para una capa, el fichero");
            // Sin HMM (Windows): el mapeo mientras la caché de disco dé para los que no están en VRAM.
            mapped.can_map = false;
            c = choose_expert_memory(mapped, avail, total, margin, -1, 12000 * MiB);
            require(c.ok && c.mode == ExpertMemory::Mapeo, "con sitio en la caché de disco, el mapeo");
            // Si la reserva se queda fuera por poco, lo que quepa anclado y el resto del fichero.
            c = choose_expert_memory(mapped, avail, total, margin, -1, limit);
            require(c.ok && c.mode == ExpertMemory::Disco && c.pinned == limit, "con casi toda la reserva, el modo disco");
            c = choose_expert_memory(mapped, 10240 * MiB, total, margin, -1, limit);
            require(c.ok && c.mode == ExpertMemory::Disco, "sin sitio en la caché de disco, el modo disco");
            c = choose_expert_memory(mapped, 10240 * MiB, total, margin, int(ExpertMemory::Mapeo), limit);
            require(c.ok && c.mode == ExpertMemory::Mapeo, "forzado, el mapeo vale igual");
            require(host_pin_limit(0) == 0, "sin presupuesto conocido no hay tope");
            platform::set_env("HELIOS_ANCLABLE_MB", "4096");
            require(host_pin_limit(0) == 4096 * MiB, "no se respeta HELIOS_ANCLABLE_MB");
            platform::unset_env("HELIOS_ANCLABLE_MB");
        }
        // Las variables de entorno.
        platform::set_env("HELIOS_EXPERTOS_RAM", "reserva");
        require(expert_memory_request() == int(ExpertMemory::Reserva), "HELIOS_EXPERTOS_RAM=reserva no se lee");
        platform::set_env("HELIOS_EXPERTOS_RAM", "mapeo");
        require(expert_memory_request() == int(ExpertMemory::Mapeo), "HELIOS_EXPERTOS_RAM=mapeo no se lee");
        platform::set_env("HELIOS_EXPERTOS_RAM", "disco");
        require(expert_memory_request() == int(ExpertMemory::Disco), "HELIOS_EXPERTOS_RAM=disco no se lee");
        platform::set_env("HELIOS_EXPERTOS_RAM", "cualquiera");
        require(expert_memory_request() == -2, "HELIOS_EXPERTOS_RAM desconocido no se señala");
        platform::unset_env("HELIOS_EXPERTOS_RAM");
        platform::set_env("HELIOS_EXPERTOS_RESERVA", "0");
        require(expert_memory_request() == int(ExpertMemory::Completa), "HELIOS_EXPERTOS_RESERVA=0 ya no pide la completa");
        platform::unset_env("HELIOS_EXPERTOS_RESERVA");
        require(expert_memory_request() == -1, "sin variables debía decidir la carga");

        if (argc >= 2) {
            // Un equipo con 64 MiB libres: las tablas de embeddings del modelo no caben.
            platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "64");
            Model::Config config;
            config.hnf_path = argv[1];
            config.max_seq_len = 4096;
            std::string error;
            const auto model = Model::load(config, &error);
            std::cout << "carga sin RAM: " << (model ? "cargó" : error) << std::endl;
            require(!model, "el modelo cargó sin RAM para lo que ancla");
            require(error.find("no hay RAM suficiente") != std::string::npos, "el error no habla de la RAM: " + error);
        }
        std::cout << "host_ram: OK" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FALLO: " << e.what() << std::endl;
        return 1;
    }
}
