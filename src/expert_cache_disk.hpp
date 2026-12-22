// src/expert_cache_disk.hpp
// La RAM de la caché de expertos en modo disco (ExpertMemory::Disco).
//
// Con reserva, cada experto que no está en VRAM tiene su sitio en RAM. Aquí hay menos sitios que
// expertos: la RAM es una segunda caché, común a todas las capas cuyos expertos ocupan lo mismo (un
// modelo puede llevar unas en 3 bits y otras en 4), y lo que no entra se queda en el fichero. Cada experto está en un solo nivel:
//
//   VRAM   los huecos de cada capa; sale el que lleva más tiempo sin usarse (como con reserva);
//   RAM    los sitios de aquí; al que sube a la VRAM lo sustituye en su sitio el que baja, y si
//          hay que traer uno del disco sale de la RAM el que lleva más tiempo sin usarse de todas
//          esas capas. No se escribe en ninguna parte: el fichero ya lo tiene;
//   disco  los demás. `slot_of` vale kOnDisk; fetch_disk los trae a la RAM antes de calcular.
//
// El intercambio entre VRAM y RAM es el de la reserva (fetch_reserve), con los sitios comunes.
#pragma once

#include "cpu_pool.hpp"
#include "direct_file.hpp"

#include <climits>
#include <cstdint>
#include <vector>

namespace helios {

struct ExpertDisk {
    static constexpr int32_t kOnDisk = INT32_MIN;
    struct Frame {
        int32_t layer = -1, expert = -1;   // -1: libre
        uint64_t last_used = 0;
        bool moving = false;               // en un intercambio con la VRAM que aún no ha acabado
    };
    // La RAM de las capas de un tamaño.
    struct Pool {
        std::vector<Frame> frames;
        uint8_t* gate_up = nullptr;        // [sitios] anclados y seguidos, uno por experto
        uint8_t* down = nullptr;
        void* gate_up_device = nullptr;
        void* down_device = nullptr;
        size_t gate_up_stride = 0, down_stride = 0;
        size_t layers = 0;
        size_t expert_bytes() const { return gate_up_stride + down_stride; }
    };
    struct Source { size_t pool = 0; uint64_t gate_up = 0, down = 0; };   // de una capa: su RAM y dónde empieza en el fichero
    std::vector<Pool> pools;
    std::vector<Source> sources;
    Pool& pool_of(size_t layer) { return pools[sources[layer].pool]; }
    DirectFile file;
    CpuPool readers{8};                    // un NVMe da el doble con ocho lecturas a la vez que con una
    uint64_t reads = 0, decode_reads = 0, read_bytes = 0;
    double seconds = 0.0;
};

}  // namespace helios
