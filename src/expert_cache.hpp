// src/expert_cache.hpp
// ============================================================================
// Caché de expertos de un MoE que no cabe entero en la VRAM
// ============================================================================
//
// Qwen3.6-35B-A3B son 17,8 GiB de expertos: 256 por capa, de los que cada token usa 8.
// Con dos tarjetas de 11 y 12 GB entran todos o casi, pero no queda sitio para la ventana.
// Cuáles se usan depende del texto (medido: los 224 más usados de un texto en inglés
// dejan fuera una de cada diez elecciones en español y código), así que no vale decidir
// de antemano cuáles se quedan fuera.
//
// En VRAM, cada capa tiene `slots` huecos. Un mapa por capa dice dónde está cada experto.
// Si un token elige uno que no está en VRAM, el kernel lo lee de la RAM en ese mismo
// momento: el resultado es el correcto y el grafo de decode no se entera. Al acabar el
// token, after_token() mira qué faltó y lo sube al sitio del experto que lleve más tiempo
// sin usarse.
//
// Dónde están los que no caben en VRAM lo elige la carga según la RAM (host_ram.hpp,
// ExpertMemory) y el cargador lo aplica:
//
//   COMPLETA. Todos los expertos siguen en la copia anclada del cargador y de ahí se leen;
//   un fallo es una sola copia por PCIe. La más rápida, y la que más RAM ancla.
//
//   RESERVA. Una reserva de RAM anclada con sitio solo para los que no están en VRAM:
//   E - slots + 1 por capa (2,3 GiB en el 35B con 224 huecos). El cargador no lee estos
//   expertos: la caché los trae del fichero a la VRAM y a la reserva, así que la copia
//   completa no llega a ocupar RAM. Cada experto está en un único sitio. Para poder
//   intercambiar sin memoria intermedia, un hueco de VRAM de cada capa se deja libre: el
//   que sube se copia ahí, el desalojado baja al sitio de la reserva que el otro deja, y su
//   hueco pasa a ser el libre. Son dos copias por fallo: un 20-25 % más lenta que la
//   completa con muchos fallos (26B y 35B en una 4070 Ti, 2026-12-04). En decode el
//   intercambio se hace en cada capa, tras el router y antes de calcular (fetch_reserve),
//   así que el kernel lee los expertos de la VRAM en vez de cruzar el PCIe a por ellos y
//   luego subirlos: tres pasos por el PCIe por fallo pasan a dos. Como en mapeo, el decode
//   deja de ir en CUDA Graph, así que solo se hace con menos de cinco sextos de los expertos
//   en VRAM (con más, fallan pocos por token). Medido en una RTX 5070 Laptop, texto idéntico:
//   el 26B con 21 de 128 huecos, de 10-12 a 17-21 tok/s; el MiniCPM5 hq31e con 115 de 160,
//   de 67 a 80. HELIOS_RESERVA_PREVIA=1 y HELIOS_RESERVA_DIRECTA=1 fuerzan uno u otro.
//
//   DISCO. La reserva cuando no cabe: los mismos intercambios, pero la RAM es otra caché, común a
//   todas las capas con expertos del mismo tamaño, y los que no entran se quedan en el fichero (expert_cache_disk.hpp).
//
//   FICHERO (solo Linux). La copia completa es el fichero mapeado: cada lectura son fallos
//   de página atendidos de 4 KiB en 4 KiB, y si el fichero no cabe en la caché de disco,
//   además van al disco. No ancla nada; es el último recurso cuando la RAM no da para más.
//
//   MAPEO. La copia completa es el fichero mapeado, pero la tarjeta no lo lee: en cada
//   capa, con el router ya calculado, los kernels de expertos paran y llaman a fetch(), que
//   copia con la CPU los que faltan a un anillo anclado de E - slots expertos y apunta el
//   mapa de la capa a él; el tensor de expertos de cada capa es ese anillo, el mismo para
//   todas. Ancla solo el anillo, así que vale en Windows, donde la RAM anclada no puede
//   pasar de la mitad de la RAM (host_ram.hpp). Cuesta una espera por capa (unos 77 µs en
//   una RTX 5070 Laptop) y la copia (15 GB/s con un hilo si el fichero está en la caché de
//   disco; del disco, mucho menos), y el decode deja de ir en CUDA Graph. after_token sube
//   a la VRAM lo que faltó, como en la completa, leyendo del mapeo.
//
// El prefill lee de la caché lo que está y de la RAM lo que no, y no la mueve: en una
// tanda de 1.024 tokens salen elegidos casi todos los expertos de cada capa.
//
// Hay una por motor: con el modelo repartido, cada tarjeta lleva la caché de sus capas.
//
// Implementación: expert_cache.cpp (montaje y registro), expert_cache_policy.cpp (qué
// experto ocupa cada hueco: after_token, fetch), expert_cache_async.cpp (subidas en
// segundo plano), expert_cache_cpu.cpp (expertos calculados en la CPU), expert_cache_disk.cpp
// (los que no caben ni en la RAM) y expert_cache_io.cpp
// (lecturas del fichero y consejos al sistema).
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"
#include "host_ram.hpp"
#include "platform.hpp"
#include "../kernels/kernels.hpp"
#include "../kernels/moe_prefill_host.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

class ExpertCpu;   // expert_cache_cpu.cpp
struct ExpertDisk;   // expert_cache_disk.hpp

class ExpertCache {
public:
    // Modo disco: sitios de RAM de más sobre los de una capa, para los intercambios en marcha.
    static constexpr size_t kDiskSpareFrames = 8;

    // Sube a la VRAM los primeros expertos de cada capa de este motor y deja el resto en la
    // reserva. Con el motor activo. `loader` es el que cargó estos tensores: con él la
    // reserva se lee del fichero directamente, que por USB va cuatro veces más rápido que a
    // través del mapa.
    //
    // `visits`: cuántas veces pasa un token por cada capa. Inkling 2 recorre las capas de su bucle
    // varias veces por token, cada pasada con sus propios expertos; cada una apunta lo que eligió
    // en su registro (`record`, `record1`, `record2`…, record_name) y after_token los mira todos.
    ExpertCache(Engine& engine, const ArchDescriptor& arch, uint32_t slots, const HnfLoader* loader = nullptr,
                uint32_t visits = 1);
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    bool empty() const { return layers_.empty(); }
    uint64_t misses() const { return misses_; }
    uint64_t tokens() const { return tokens_; }
    // Bytes de RAM anclada de la reserva; 0 si se trabaja con la copia completa.
    size_t reserve_bytes() const { return reserve_bytes_; }

    // El nombre del registro de la pasada `visit` por una capa (ver el constructor).
    static std::string record_name(uint32_t visit) { return visit ? "record" + std::to_string(visit) : "record"; }

    // Subidas en segundo plano (solo con la copia completa en RAM y fuera de CUDA Graph; ver
    // expert_cache_async.cpp): after_token deja subiendo lo que faltó por un stream aparte mientras la
    // tarjeta calcula el token siguiente, y el mapa de cada capa se pone al día en la cola de la GPU
    // justo antes de que esa capa calcule (kernels::set_moe_ready_hook). Mientras tanto, el mapa de la
    // tarjeta dice que el que sale y el que entra están en la RAM: es verdad y se puede leer. Devuelve
    // false si el modo no lo permite (reserva o mapeo), y entonces todo sigue como antes.
    bool set_async_uploads(bool on);

    // Subida antes de calcular (solo con la copia completa): en cada capa del decode, los elegidos
    // que no están en VRAM suben encima de los más antiguos y el kernel los lee de la VRAM. Cada fallo
    // cruza el PCIe una vez, en vez de leerse de la RAM y subirse después; a cambio la CPU espera al
    // enrutador en cada capa (no cabe en un CUDA Graph). En Inkling 2 (4070 Ti, PCIe x8) el decode va
    // de 34,9 a 38,6 tok/s con 63 de 128 huecos y de 15,4 a 22,6 con 32, con los mismos logits. Apaga
    // las subidas en segundo plano. false si el modo no lo permite (reserva o mapeo).
    bool set_upload_before(bool on);

    // Expertos en la CPU (solo en mapeo; cuándo, en host_ram.hpp): en decode, los que no
    // están en VRAM los calcula la CPU leyéndolos del fichero mapeado mientras la tarjeta hace los
    // suyos (kernels/moe_host.cu). Nada sube antes de calcular; tras cada token suben unos pocos, los
    // que se usan más que el menos usado de la VRAM. false si el modo, el formato o la CPU no dan.
    bool set_cpu_compute();

    // Tras un token de decode ya terminado, con el motor activo: apunta qué se usó y sube
    // lo que hubo que leer de la RAM.
    void after_token();

private:
    friend class ExpertCpu;
    friend class ExpertPrefillCpu;
    struct Part {
        const uint8_t* all = nullptr;    // la copia completa, en RAM (en mapeo, el fichero mapeado); nullptr con reserva
        uint8_t* reserve = nullptr;      // [E - used] en RAM anclada; nullptr sin reserva
        uint8_t* ring = nullptr;         // en mapeo: el anillo, [E - used] en RAM anclada, compartido
        uint8_t* cache = nullptr;        // [slots] en VRAM
        size_t stride = 0;
    };
    struct Layer {
        uint32_t index = 0;
        Part gate_up, down;
        // slot_of[experto]: su hueco de VRAM o, si no está, -1 - (su sitio en la RAM).
        // expert_in[hueco]: el experto que lo ocupa, o -1 si es el libre.
        std::vector<int32_t> slot_of, expert_in;
        std::vector<uint64_t> last_used;
        uint32_t spare = 0;              // con reserva: el hueco de VRAM que está libre
        // Con bajada en segundo plano (async_down_): los huecos libres y los que están bajando a la reserva.
        std::vector<uint32_t> free_slots;
        std::vector<uint8_t> leaving;
    };

    void build_layers(const ArchDescriptor& arch, const std::vector<uint32_t>& indices,
                      const std::vector<void*>& pool);

    // Suelta lo que es de la caché (lo adoptado por el registro lo suelta el registro).
    void release();

    // Perfil de expertos (expert_cache_profile.cpp): con cuáles empieza la VRAM y la cuenta de usos
    // que se guarda al soltar la caché.
    void load_profile(const std::vector<uint32_t>& indices);
    // En mapeo: trae a la caché de disco, en un hilo aparte, los expertos que no están en VRAM (con
    // perfil, los más usados antes). Sin esto, la CPU los va leyendo del disco en los primeros tokens.
    void start_warmup();
    // Prefill corto con los expertos de RAM en la CPU (expert_cache_prefill.cpp; HELIOS_PREFILL_CPU=1).
    void start_prefill_cpu();
    void stop_prefill_cpu();
    void stop_warmup();
    bool read_profile(const std::string& path, const std::vector<uint32_t>& indices);
    void save_profile();
    void count_use(size_t layer, int32_t expert) {
        if (!uses_.empty() && expert >= 0 && uint32_t(expert) < E_) ++uses_[layer * E_ + size_t(expert)];
    }
    void close_file();

    static std::string expert_name(const std::string& prefix, uint32_t layer, const char* which) {
        return prefix + ".layer" + std::to_string(layer) + ".moe.experts." + which + ".weight";
    }
    static std::string expert_name(const ArchDescriptor& arch, uint32_t layer, const char* which) {
        return expert_name(arch.prefix, layer, which);
    }

    // El hueco ocupado que lleva más tiempo sin usarse.
    uint32_t oldest(const Layer& layer) const;

    // Sin reserva: el que falta se copia encima del más antiguo, que sigue en la copia completa.
    void replace(Layer& layer, int32_t expert, bool copy = true);   // sin `copy`, solo cambia el estado

    // Con reserva: el que falta sube al hueco libre, el más antiguo baja al sitio de la
    // reserva que el otro deja, y su hueco pasa a ser el libre. En ningún momento hay un
    // experto sin sitio, y el mapa solo cambia cuando las dos copias han terminado.
    // `stamp` es la marca de uso del que sube, que nunca sale como víctima de su subida.
    void swap_in(Layer& layer, int32_t expert, uint64_t stamp);

    // Bajada en segundo plano (expert_cache_policy.cpp): con intercambio antes de calcular, el que sale
    // no se baja a la reserva antes de seguir; baja por down_stream_ y sigue en su hueco, legible, hasta
    // que la copia acaba. settle_downs apunta las que han terminado (y espera una de la capa `wait`).
    void settle_downs(size_t wait = SIZE_MAX);
    uint32_t oldest_staying(const Layer& layer) const;

    // Con reserva, en decode: intercambia antes de calcular los que este token pide y no
    // están en VRAM. En prefill no hace nada (la tanda lee de la reserva).
    void fetch_reserve(size_t i, const int32_t* indices, size_t count, kernels::MoeFetchResult* result = nullptr);

    // Modo disco (expert_cache_disk.cpp): fetch_disk deja en la RAM los elegidos de una pasada, y los
    // otros dos llevan la cuenta de los sitios durante los intercambios de fetch_reserve.
    void open_disk(const std::vector<uint32_t>& indices);
    void close_disk();
    void start_disk_preload();
    void collect_preloads();   // apunta en los mapas los que la precarga ha terminado
    void fetch_disk(size_t i, const int32_t* indices, size_t count, bool overlap);
    void open_up_stream();
    void frame_moving(uint32_t place, size_t layer, int32_t expert);
    void frame_settled(uint32_t place, size_t layer, uint64_t last_used);

    static double seconds_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }

    static void check(cudaError_t error, const char* what) {
        if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }

    Part part(const std::string& source, const std::string& cached, void* reserve, uint8_t* ring, void* ring_device,
              size_t ring_bytes);
    const TensorEntry* file_entry(const std::string& name) const;

    // Modo mapeo: los kernels de expertos de la capa con este mapa piden los que faltan.
    static void fetch_hook(void* owner, const int32_t* slot_map, const int32_t* indices, size_t count,
                           kernels::MoeFetchResult* result);

    // Copia al anillo los expertos elegidos que no están en VRAM y apunta a él el mapa de la
    // capa. El anillo es de todas las capas: lo que dejó la anterior no vale, y por eso todo
    // experto con sitio negativo se vuelve a copiar.
    void fetch(size_t i, const int32_t* indices, size_t count);
    // La subida antes de calcular (set_upload_before) de una capa.
    void fetch_complete(size_t i, const int32_t* indices, size_t count, kernels::MoeFetchResult* result = nullptr);
    void fill(Part& p, const TensorInfo& all, const std::string& source, const std::string& cached,
              void* reserve, bool from_file);

    // Lee `bytes` de un tensor directamente del fichero, a partir de `offset`, y los saca de
    // la caché de disco. false si no se puede: quien llama tiene otro camino.
    bool read_from_file(const std::string& name, size_t offset, void* destination, size_t bytes);

    // Sube a los huecos 0.. de `device` los expertos `experts` de un tensor, leídos del fichero de uno
    // en uno a través de un búfer anclado del tamaño de un experto.
    void upload_experts_from_file(const std::string& name, const std::vector<int32_t>& experts, uint8_t* device,
                                  size_t stride);

    // Sube a la VRAM `bytes` de un tensor leídos del fichero, a trozos y a través de un búfer
    // anclado pequeño: es lo único que pasa por la RAM.
    void upload_from_file(const std::string& name, size_t offset, uint8_t* device, size_t bytes);

    // Consejo al sistema sobre `bytes` de un tensor que vive en el fichero mapeado, a partir
    // de `offset`. Sin efecto si la copia está en RAM anclada.
    static int advise(const TensorInfo& tensor, size_t offset, size_t bytes, int advice);
    void view(const std::string& name, int32_t* ptr, uint32_t count);
    void upload(const Part& p, const uint8_t* from, uint32_t slot);
    void download(const Part& p, uint32_t slot, uint32_t place);
    void push_map(size_t i);
    // Subidas en segundo plano (expert_cache_async.cpp).
    static void ready_hook(void* owner, const int32_t* slot_map, cudaStream_t stream);
    void settle_uploads();
    void start_uploads(size_t i, const std::vector<int32_t>& incoming);
    void stop_async();

    Engine& engine_;
    const HnfLoader* loader_ = nullptr;
    int fd_ = -1;                    // el fichero del modelo, solo mientras se llena la reserva
    BulkReader bulk_;                // lo mismo en Windows
    std::string arch_prefix_;
    uint32_t E_ = 0, K_ = 0, slots_ = 0, visits_ = 1;
    uint32_t used_ = 0;              // huecos ocupados: slots_, o slots_ - 1 con reserva
    bool reserve_ = false;
    size_t reserve_bytes_ = 0;
    bool mapeo_ = false;
    bool reserve_before_ = false;    // con reserva: intercambio en cada capa (fetch_reserve)
    bool complete_before_ = false;   // con la copia completa: subida en cada capa (fetch_complete)
    bool async_down_ = false;        // con reserva e intercambio antes: bajada en segundo plano
    cudaStream_t down_stream_ = nullptr;
    // Subida sin esperar (HELIOS_RESERVA_SOLAPE, por defecto con async_down_): sube por up_stream_ y la
    // capa calcula antes lo que ya estaba (launch_moe_experts_split). Un solo evento basta: antes de la
    // capa siguiente la CPU espera al stream de cálculo, que ya esperó a este.
    bool overlap_up_ = false;
    cudaStream_t up_stream_ = nullptr;
    cudaEvent_t up_ready_ = nullptr;
    struct Down { size_t layer; uint32_t slot; int32_t expert; uint32_t place; cudaEvent_t done; };
    std::vector<Down> downs_;
    std::vector<cudaEvent_t> spare_events_;
    uint64_t downs_waited_ = 0;
    uint32_t ring_experts_ = 0;      // en mapeo: cuántos expertos caben en el anillo
    uint8_t* ring_gate_up_ = nullptr;
    uint8_t* ring_down_ = nullptr;
    void* ring_gate_up_device_ = nullptr;
    void* ring_down_device_ = nullptr;
    size_t ring_gate_up_bytes_ = 0, ring_down_bytes_ = 0;
    std::vector<platform::Mapping> mappings_;   // en mapeo: los expertos de cada capa en el fichero
    uint64_t fetch_calls_ = 0, fetched_ = 0, fetched_bytes_ = 0;
    double fetch_s_ = 0.0;
    static constexpr int kPinAttempts = 4;   // intentos de anclar cada parte de la reserva
    size_t adopted_ = 0;            // partes de la reserva que ya son de un tensor del registro
    double fill_s_ = 0.0, reserve_s_ = 0.0;   // lo que tardó la carga, para el registro
    std::vector<Layer> layers_;
    std::vector<std::string> names_;
    int32_t* maps_ = nullptr;
    int32_t* records_ = nullptr;
    std::unique_ptr<ExpertCpu> cpu_;
    std::unique_ptr<ExpertDisk> disk_;   // modo disco; con él, reserve_ también
    std::unique_ptr<kernels::MoePrefillHost> prefill_;
    bool async_ = false;
    cudaStream_t upload_stream_ = nullptr;
    std::vector<cudaEvent_t> upload_done_;   // por capa: la última tanda de subidas
    std::vector<uint8_t> pending_;           // por capa: subidas cuyo mapa aún no está en la tarjeta
    int32_t* staged_maps_ = nullptr;         // [capas, E] en RAM anclada: el mapa al acabar de subir
    std::vector<int32_t> host_records_;
    std::vector<uint32_t> uses_;             // [capas, E]: elecciones de cada experto en decode
    std::vector<uint64_t> profile_counts_;   // [capas, E]: el perfil leído al cargar, si hay
    uint64_t profile_tokens_ = 0;
    bool profile_saved_ = false;
    std::thread warmup_;
    std::atomic<bool> warmup_stop_{false};
    std::vector<std::vector<int32_t>> initial_;   // por capa: los que van a VRAM al cargar (vacío: los primeros)
    const std::vector<int32_t>* filling_ = nullptr;   // los de la capa que fill() está llenando
    uint64_t clock_ = 0, tokens_ = 0, misses_ = 0, uploads_ = 0;
};

}  // namespace helios
