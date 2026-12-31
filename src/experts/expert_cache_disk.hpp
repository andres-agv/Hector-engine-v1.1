// src/experts/expert_cache_disk.hpp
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

#include <atomic>
#include <climits>
#include <cstdint>
#include <deque>
#include <thread>
#include <vector>

namespace helios {

struct ExpertDisk {
    static constexpr int32_t kOnDisk = INT32_MIN;
    struct Frame {
        int32_t layer = -1, expert = -1;   // -1: libre
        uint64_t last_used = 0;
        bool moving = false;               // en un intercambio con la VRAM que aún no ha acabado
        int32_t preload = -1;              // sitio apartado para este puesto de la precarga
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
    // Un trozo de experto: de dónde sale y a dónde va.
    struct Piece { uint64_t from; uint8_t* to; size_t bytes; };
    // Una capa en decode pide uno o dos expertos: en trozos de 256 KiB dan trabajo a todos los hilos.
    void split(std::vector<Piece>& pieces, size_t layer, int32_t expert, uint32_t frame, size_t piece = size_t(256) << 10);

    // Lectura en marcha de una capa en decode: la hace una función de anfitrión en el stream de subida,
    // delante de la copia a la VRAM, y la tarjeta calcula mientras los expertos que ya tiene. Solo hay
    // una a la vez: antes de la capa siguiente la CPU espera a la tarjeta, que espera a la subida.
    std::vector<Piece> pieces;
    std::atomic<bool> failed{false};
    static void read_pieces(void* disk);

    // Precarga: al abrir el modelo la RAM está vacía y un hilo la va llenando con los más usados según el
    // perfil (sin perfil, los primeros de cada capa). El hilo solo lee: los mapas los toca quien genera,
    // que recoge los que han acabado y se queda con el sitio de los que no han empezado si le hace falta.
    enum : int { kPending, kReading, kDone, kGone };
    struct Preload {
        size_t layer = 0;
        int32_t expert = -1;
        uint32_t frame = 0;
        std::atomic<int> state{kPending};
    };
    std::deque<Preload> preloads;
    std::vector<int32_t> preload_of;       // [capas, E]: su puesto en la precarga, o -1
    size_t preloads_open = 0;              // los que quien genera no ha recogido ni quitado
    std::thread preloader;
    std::atomic<bool> preload_stop{false};

    CpuPool readers{8, false};                    // un NVMe da el doble con ocho lecturas a la vez que con una
    uint64_t reads = 0, decode_reads = 0, read_bytes = 0;
    double seconds = 0.0;
};

}  // namespace helios
