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
//   completa con muchos fallos (26B y 35B en una 4070 Ti, 2026-12-04).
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
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"
#include "host_ram.hpp"
#include "platform.hpp"
#include "../kernels/kernels.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
// En Windows no hay fichero mapeado que aconsejar (la copia completa va en RAM anclada):
// los consejos no hacen nada y solo hace falta que los nombres existan.
#define MADV_SEQUENTIAL 0
#define MADV_RANDOM 0
#define MADV_PAGEOUT 0
#else
// Por si las cabeceras del sistema son anteriores a Linux 5.4.
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
#endif

namespace helios {

class ExpertCache {
public:
    // Sube a la VRAM los primeros expertos de cada capa de este motor y deja el resto en la
    // reserva. Con el motor activo. `loader` es el que cargó estos tensores: con él la
    // reserva se lee del fichero directamente, que por USB va cuatro veces más rápido que a
    // través del mapa.
    ExpertCache(Engine& engine, const ArchDescriptor& arch, uint32_t slots, const HnfLoader* loader = nullptr)
        : engine_(engine), loader_(loader) {
        const uint32_t E = arch.moe_experts;
        K_ = arch.moe_top_k;
        E_ = E;
        slots_ = std::min(slots, E);
        // El modo lo eligió la carga según la RAM (host_ram.hpp) y el cargador lo aplicó.
        const ExpertMemory mode = loader ? loader->expert_memory() : ExpertMemory::Completa;
        reserve_ = slots_ < E && mode == ExpertMemory::Reserva;
        mapeo_ = slots_ < E && mode == ExpertMemory::Mapeo;
        if (slots_ < K_) throw std::invalid_argument("la caché de expertos necesita al menos top-k huecos");
        if (reserve_ && slots_ <= K_) {
            throw std::invalid_argument("la reserva de expertos necesita más huecos que expertos por token");
        }
        std::vector<uint32_t> indices;
        for (uint32_t l = 0; l < arch.num_layers; ++l) {
            if (engine.tensors().exists(expert_name(arch, l, "gate_up"))) indices.push_back(l);
        }
        // La reserva de todas las capas se pide antes de tocar nada. Su tamaño ya lo contó
        // la carga al elegir el modo; si aun así no se puede anclar, no hay copia completa a
        // la que volver (el cargador no la leyó) y la carga falla con un error claro.
        std::vector<void*> pool;
        const auto t_pool = std::chrono::steady_clock::now();
        if (reserve_) {
            used_ = slots_ - 1;
            for (uint32_t l : indices) {
                for (const char* which : {"gate_up", "down"}) {
                    const TensorInfo& all = engine.tensors().at(expert_name(arch, l, which));
                    // La RAM se contó al empezar la carga y otro proceso puede habérsela
                    // llevado desde entonces: pasó una vez en Windows con el 26B (2026-12-04),
                    // a los 9,9 de 11,2 GiB, muy probablemente porque otro modelo se estaba
                    // cargando a la vez. Se espera y se reintenta antes de rendirse.
                    void* host = nullptr;
                    cudaError_t pinned = cudaErrorMemoryAllocation;
                    for (int attempt = 0; attempt < kPinAttempts; ++attempt) {
                        pinned = cudaHostAlloc(&host, all.size_bytes / E * (E - used_), cudaHostAllocMapped);
                        if (pinned == cudaSuccess) break;
                        (void)cudaGetLastError();
                        host = nullptr;
                        if (attempt + 1 < kPinAttempts) {
                            std::cerr << "[caché de expertos] no pude anclar la reserva a los "
                                      << (reserve_bytes_ >> 20) << " MiB: reintento en 1 s" << std::endl;
                            std::this_thread::sleep_for(std::chrono::seconds(1));
                        }
                    }
                    if (pinned != cudaSuccess) break;
                    pool.push_back(host);
                    reserve_bytes_ += all.size_bytes / E * (E - used_);
                }
                if (pool.size() % 2) break;
            }
            if (pool.size() != indices.size() * 2) {
                (void)cudaGetLastError();
                for (void* host : pool) cudaFreeHost(host);
                throw std::runtime_error("no pude anclar la reserva de expertos (" +
                                         std::to_string(reserve_bytes_ >> 20) + " MiB pedidos hasta el fallo, tras " +
                                         std::to_string(kPinAttempts) + " intentos); cierra programas que usen "
                                         "mucha RAM y vuelve a cargar, o prueba HELIOS_EXPERTOS_RAM=completa");
            }
        }
        if (!reserve_) used_ = slots_;
        if (mapeo_ && !indices.empty()) {
            // El anillo: sitio para todos los que no están en VRAM de una capa (en el prefill
            // pueden faltar todos), del tamaño de la capa más grande.
            ring_experts_ = E - used_;
            size_t gate_up_stride = 0, down_stride = 0;
            for (uint32_t l : indices) {
                gate_up_stride = std::max(gate_up_stride, engine.tensors().at(expert_name(arch, l, "gate_up")).size_bytes / E);
                down_stride = std::max(down_stride, engine.tensors().at(expert_name(arch, l, "down")).size_bytes / E);
            }
            ring_gate_up_bytes_ = gate_up_stride * ring_experts_;
            ring_down_bytes_ = down_stride * ring_experts_;
            void* host = nullptr;
            if (cudaHostAlloc(&host, ring_gate_up_bytes_, cudaHostAllocMapped) != cudaSuccess) {
                (void)cudaGetLastError();
                throw std::runtime_error("no pude anclar el anillo de expertos (" + std::to_string(ring_gate_up_bytes_ >> 20) + " MiB)");
            }
            ring_gate_up_ = static_cast<uint8_t*>(host);
            if (cudaHostAlloc(&host, ring_down_bytes_, cudaHostAllocMapped) != cudaSuccess) {
                (void)cudaGetLastError();
                cudaFreeHost(ring_gate_up_);
                ring_gate_up_ = nullptr;
                throw std::runtime_error("no pude anclar el anillo de expertos (" + std::to_string(ring_down_bytes_ >> 20) + " MiB)");
            }
            ring_down_ = static_cast<uint8_t*>(host);
            check(cudaHostGetDevicePointer(&ring_gate_up_device_, ring_gate_up_, 0), "ver el anillo desde la tarjeta");
            check(cudaHostGetDevicePointer(&ring_down_device_, ring_down_, 0), "ver el anillo desde la tarjeta");
        }
        const double pool_s = seconds_since(t_pool);
        // Si algo falla a medias (el fichero no se lee, la VRAM no da), el destructor no
        // llega a ejecutarse: se suelta aquí todo lo pedido, incluida la parte de la reserva
        // que aún no adoptó ningún tensor, para que un servidor pueda cargar otro modelo.
        try {
            build_layers(arch, indices, pool);
        } catch (...) {
            for (size_t j = adopted_; j < pool.size(); ++j) cudaFreeHost(pool[j]);
            close_file();
            release();
            throw;
        }
        if (layers_.empty()) return;
        if (reserve_) {
            std::cerr << "[caché de expertos] " << layers_.size() << " capas: anclar la reserva " << pool_s
                      << " s, llenar la VRAM " << fill_s_ << " s, llenar la reserva " << reserve_s_ << " s" << std::endl;
        }
        if (mapeo_) {
            std::cerr << "[caché de expertos] " << layers_.size() << " capas en mapeo: anillo de " << ring_experts_
                      << " expertos (" << ((ring_gate_up_bytes_ + ring_down_bytes_) >> 20) << " MiB anclados), llenar la VRAM "
                      << fill_s_ << " s" << std::endl;
        }
    }

    ~ExpertCache() {
        release();
        if (tokens_) {
            std::cerr << "[caché de expertos] " << layers_.size() << " capas, " << slots_ << " de " << E_
                      << " huecos: " << tokens_ << " tokens, " << double(misses_) / double(tokens_)
                      << " lecturas de RAM por token, " << uploads_ << " expertos subidos" << std::endl;
        }
        if (fetch_calls_) {
            std::cerr << "[caché de expertos] mapeo: " << fetch_calls_ << " capas con fallos, " << fetched_
                      << " expertos copiados al anillo (" << (fetched_bytes_ >> 20) << " MiB) en " << fetch_s_ << " s" << std::endl;
        }
    }

private:
    void build_layers(const ArchDescriptor& arch, const std::vector<uint32_t>& indices,
                      const std::vector<void*>& pool) {
        const uint32_t E = E_;
        for (size_t i = 0; i < indices.size(); ++i) {
            const uint32_t l = indices[i];
            // Se apunta antes de llenarla: si la segunda parte falla, release() suelta la primera.
            layers_.emplace_back();
            Layer& layer = layers_.back();
            layer.index = l;
            layer.gate_up = part(expert_name(arch, l, "gate_up"), GraphBuilder::expert_cache_name(arch, l, "gate_up"),
                                 reserve_ ? pool[2 * i] : nullptr, ring_gate_up_, ring_gate_up_device_, ring_gate_up_bytes_);
            layer.down = part(expert_name(arch, l, "down"), GraphBuilder::expert_cache_name(arch, l, "down"),
                              reserve_ ? pool[2 * i + 1] : nullptr, ring_down_, ring_down_device_, ring_down_bytes_);
            layer.slot_of.resize(E);
            layer.expert_in.assign(slots_, -1);
            layer.last_used.assign(slots_, 0);
            for (uint32_t s = 0; s < used_; ++s) { layer.slot_of[s] = int32_t(s); layer.expert_in[s] = int32_t(s); }
            // Los demás, en la RAM: en su sitio de la reserva o, sin ella, en el suyo de siempre.
            // En mapeo no están en ningún sitio que la tarjeta lea hasta que fetch() los trae.
            for (uint32_t e = used_; e < E; ++e) layer.slot_of[e] = mapeo_ ? -1 : -1 - int32_t(reserve_ ? e - used_ : e);
            layer.spare = used_;
        }
        close_file();
        if (layers_.empty()) return;
        // Mapas y registros de todas las capas, seguidos: se leen y escriben de una vez.
        check(cudaMalloc(&maps_, layers_.size() * E * sizeof(int32_t)), "reservar los mapas de la caché");
        check(cudaMalloc(&records_, layers_.size() * K_ * sizeof(int32_t)), "reservar los registros de la caché");
        check(cudaMemset(records_, 0xFF, layers_.size() * K_ * sizeof(int32_t)), "limpiar los registros");
        host_records_.resize(layers_.size() * K_);
        for (size_t i = 0; i < layers_.size(); ++i) {
            view(GraphBuilder::expert_cache_name(arch, layers_[i].index, "map"), maps_ + i * E, E);
            view(GraphBuilder::expert_cache_name(arch, layers_[i].index, "record"), records_ + i * K_, K_);
            push_map(i);
            if (mapeo_) kernels::set_moe_fetch_hook(maps_ + i * E, &ExpertCache::fetch_hook, this);
        }
    }

    // Suelta lo que es de la caché (lo adoptado por el registro lo suelta el registro).
    void release() {
        engine_.activate();
        if (maps_) {
            for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_fetch_hook(maps_ + i * E_, nullptr, nullptr);
        }
        for (const platform::Mapping& mapping : mappings_) platform::unmap(mapping.base, mapping.size);
        mappings_.clear();
        if (ring_gate_up_) cudaFreeHost(ring_gate_up_);
        if (ring_down_) cudaFreeHost(ring_down_);
        ring_gate_up_ = ring_down_ = nullptr;
        for (const std::string& name : names_) engine_.tensors().remove(name);
        names_.clear();
        for (Layer& layer : layers_) {
            cudaFree(layer.gate_up.cache);
            cudaFree(layer.down.cache);
            layer.gate_up.cache = layer.down.cache = nullptr;
        }
        if (maps_) cudaFree(maps_);
        if (records_) cudaFree(records_);
        maps_ = nullptr;
        records_ = nullptr;
    }

    void close_file() {
#ifndef _WIN32
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

public:
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    bool empty() const { return layers_.empty(); }
    uint64_t misses() const { return misses_; }
    uint64_t tokens() const { return tokens_; }
    // Bytes de RAM anclada de la reserva; 0 si se trabaja con la copia completa.
    size_t reserve_bytes() const { return reserve_bytes_; }

    // Tras un token de decode ya terminado, con el motor activo: apunta qué se usó y sube
    // lo que hubo que leer de la RAM.
    void after_token() {
        if (layers_.empty()) return;
        check(cudaMemcpy(host_records_.data(), records_, host_records_.size() * sizeof(int32_t),
                         cudaMemcpyDeviceToHost), "leer los registros de la caché");
        ++clock_;
        ++tokens_;
        for (size_t i = 0; i < layers_.size(); ++i) {
            Layer& layer = layers_[i];
            const int32_t* record = host_records_.data() + i * K_;
            // Primero lo que sí estaba: que no se desaloje en este mismo token.
            for (uint32_t k = 0; k < K_; ++k) {
                if (record[k] < 0 || (record[k] & kernels::MOE_CACHE_MISS)) continue;
                const int32_t slot = layer.slot_of[size_t(record[k])];
                if (slot >= 0) layer.last_used[size_t(slot)] = clock_;
            }
            bool changed = false;
            for (uint32_t k = 0; k < K_; ++k) {
                if (record[k] < 0 || !(record[k] & kernels::MOE_CACHE_MISS)) continue;
                const int32_t expert = record[k] & ~kernels::MOE_CACHE_MISS;
                ++misses_;
                if (uint32_t(expert) >= E_ || layer.slot_of[size_t(expert)] >= 0) continue;
                if (reserve_) swap_in(layer, expert);
                else replace(layer, expert);
                ++uploads_;
                changed = true;
            }
            if (changed) push_map(i);
        }
    }

private:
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
    };

    static std::string expert_name(const ArchDescriptor& arch, uint32_t layer, const char* which) {
        return arch.prefix + ".layer" + std::to_string(layer) + ".moe.experts." + which + ".weight";
    }

    // El hueco ocupado que lleva más tiempo sin usarse.
    uint32_t oldest(const Layer& layer) const {
        uint32_t victim = slots_;
        for (uint32_t s = 0; s < slots_; ++s) {
            if (layer.expert_in[s] < 0) continue;
            if (victim == slots_ || layer.last_used[s] < layer.last_used[victim]) victim = s;
        }
        return victim;
    }

    // Sin reserva: el que falta se copia encima del más antiguo, que sigue en la copia completa.
    void replace(Layer& layer, int32_t expert) {
        const uint32_t victim = oldest(layer);
        const int32_t out = layer.expert_in[victim];
        layer.slot_of[size_t(out)] = -1 - out;
        layer.slot_of[size_t(expert)] = int32_t(victim);
        layer.expert_in[victim] = expert;
        layer.last_used[victim] = clock_;
        upload(layer.gate_up, layer.gate_up.all + size_t(expert) * layer.gate_up.stride, victim);
        upload(layer.down, layer.down.all + size_t(expert) * layer.down.stride, victim);
    }

    // Con reserva: el que falta sube al hueco libre, el más antiguo baja al sitio de la
    // reserva que el otro deja, y su hueco pasa a ser el libre. En ningún momento hay un
    // experto sin sitio, y el mapa solo cambia cuando las dos copias han terminado.
    void swap_in(Layer& layer, int32_t expert) {
        const uint32_t place = uint32_t(-1 - layer.slot_of[size_t(expert)]);
        const uint32_t target = layer.spare;
        upload(layer.gate_up, layer.gate_up.reserve + size_t(place) * layer.gate_up.stride, target);
        upload(layer.down, layer.down.reserve + size_t(place) * layer.down.stride, target);
        layer.slot_of[size_t(expert)] = int32_t(target);
        layer.expert_in[target] = expert;
        layer.last_used[target] = clock_;
        const uint32_t victim = oldest(layer);
        const int32_t out = layer.expert_in[victim];
        download(layer.gate_up, victim, place);
        download(layer.down, victim, place);
        layer.slot_of[size_t(out)] = -1 - int32_t(place);
        layer.expert_in[victim] = -1;
        layer.spare = victim;
    }

    static double seconds_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    }

    static void check(cudaError_t error, const char* what) {
        if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }

    Part part(const std::string& source, const std::string& cached, void* reserve, uint8_t* ring, void* ring_device,
              size_t ring_bytes) {
        const TensorInfo& all = engine_.tensors().at(source);
        if (all.shape.size() != 3 || all.shape[0] != E_) throw std::runtime_error(source + ": no son expertos empaquetados");
        // Sin datos: el cargador lo dejó para que se lea aquí del fichero (modos Reserva y Mapeo).
        const bool from_file = all.ptr == nullptr;
        if (from_file && !reserve && !mapeo_) {
            throw std::runtime_error(source + ": los expertos sin cargar solo valen con reserva o mapeo");
        }
        if (mapeo_ && !from_file) throw std::runtime_error(source + ": en mapeo el cargador no debía leer los expertos");
        if (!from_file && !all.host_mapped && !all.file_mapped) {
            throw std::runtime_error(source + ": con caché de expertos, la copia completa tiene que estar en RAM");
        }
        Part p;
        p.all = static_cast<const uint8_t*>(all.ptr);
        p.stride = all.size_bytes / E_;
        check(cudaMalloc(&p.cache, p.stride * slots_), "reservar la caché de expertos");
        try {
            fill(p, all, source, cached, reserve, from_file);
            if (mapeo_) {
                // La copia completa se queda en el fichero mapeado (de ahí copia fetch() y sube
                // after_token), y el tensor de expertos de la capa pasa a ser el anillo.
                const TensorEntry* entry = file_entry(source);
                if (!entry) throw std::runtime_error(source + ": no está en el fichero");
                const platform::Mapping mapping =
                    platform::map_file_readonly(loader_->file_path(), entry->offset, size_t(entry->size));
                if (!mapping) throw std::runtime_error(source + ": no pude mapear los expertos del fichero");
                mappings_.push_back(mapping);
                platform::advise(mapping.base, mapping.size, platform::Advice::Random);
                p.all = static_cast<const uint8_t*>(mapping.data);
                p.ring = ring;
                engine_.tensors().point_storage(source, ring_device, ring_bytes, true);
            }
        } catch (...) {
            cudaFree(p.cache);
            throw;
        }
        return p;
    }

    const TensorEntry* file_entry(const std::string& name) const {
        if (!loader_ || loader_->file_path().empty()) return nullptr;
        for (const TensorEntry& candidate : loader_->tensors()) {
            if (candidate.name == name) return &candidate;
        }
        return nullptr;
    }

    // Modo mapeo: los kernels de expertos de la capa con este mapa piden los que faltan.
    static void fetch_hook(void* owner, const int32_t* slot_map, const int32_t* indices, size_t count) {
        ExpertCache& cache = *static_cast<ExpertCache*>(owner);
        cache.fetch(size_t(slot_map - cache.maps_) / cache.E_, indices, count);
    }

    // Copia al anillo los expertos elegidos que no están en VRAM y apunta a él el mapa de la
    // capa. El anillo es de todas las capas: lo que dejó la anterior no vale, y por eso todo
    // experto con sitio negativo se vuelve a copiar.
    void fetch(size_t i, const int32_t* indices, size_t count) {
        const auto t = std::chrono::steady_clock::now();
        Layer& layer = layers_.at(i);
        std::vector<int32_t> want;
        std::vector<char> seen(E_, 0);
        for (size_t c = 0; c < count; ++c) {
            const int32_t expert = indices[c];
            if (expert < 0 || uint32_t(expert) >= E_ || seen[size_t(expert)]) continue;
            seen[size_t(expert)] = 1;
            if (layer.slot_of[size_t(expert)] < 0) want.push_back(expert);
        }
        if (want.empty()) return;
        if (want.size() > ring_experts_) throw std::runtime_error("caché de expertos: el anillo se quedó corto");
        // Un solo token (decode): los que faltan se suben a la VRAM ahora, encima de los que
        // lleven más tiempo sin usarse, y el kernel los lee de allí. Así cada uno se lee del
        // fichero y cruza el PCIe una sola vez; si los leyera del anillo, after_token tendría
        // que volver a leerlos del fichero para subirlos. Lo elegido en este token que ya
        // estaba en VRAM se marca antes como usado, para que no salga como víctima.
        const bool promote = count <= K_ && want.size() < slots_;
        std::vector<uint32_t> victims;
        if (promote) {
            for (size_t c = 0; c < count; ++c) {
                const int32_t expert = indices[c];
                if (expert < 0 || uint32_t(expert) >= E_) continue;
                const int32_t slot = layer.slot_of[size_t(expert)];
                if (slot >= 0) layer.last_used[size_t(slot)] = clock_ + 1;
            }
            for (size_t pos = 0; pos < want.size(); ++pos) {
                const uint32_t victim = oldest(layer);
                victims.push_back(victim);
                layer.last_used[victim] = clock_ + 1;   // que no lo vuelva a elegir este mismo token
            }
        }
        struct Copy { uint8_t* to; const uint8_t* from; size_t bytes; };
        std::vector<Copy> copies;
        copies.reserve(want.size() * 2);
        size_t bytes = 0;
        for (size_t pos = 0; pos < want.size(); ++pos) {
            for (const Part* p : {&layer.gate_up, &layer.down}) {
                copies.push_back({p->ring + pos * p->stride, p->all + size_t(want[pos]) * p->stride, p->stride});
                bytes += p->stride;
            }
            if (!promote) layer.slot_of[size_t(want[pos])] = -1 - int32_t(pos);
        }
        // Lo que no esté en la caché de disco se pide de golpe antes de copiar (platform::prefetch).
        std::vector<platform::Range> ranges;
        ranges.reserve(copies.size());
        for (const Copy& c : copies) ranges.push_back({c.from, c.bytes});
        platform::prefetch(ranges);
        // Con el fichero en la caché de disco, un hilo copia a unos 15 GB/s y cuatro a unos 30.
        const size_t threads = bytes > (size_t(8) << 20) ? std::min<size_t>(4, copies.size()) : 1;
        if (threads == 1) {
            for (const Copy& c : copies) std::memcpy(c.to, c.from, c.bytes);
        } else {
            std::vector<std::thread> pool;
            for (size_t h = 0; h < threads; ++h) {
                pool.emplace_back([&copies, h, threads] {
                    for (size_t c = h; c < copies.size(); c += threads) std::memcpy(copies[c].to, copies[c].from, copies[c].bytes);
                });
            }
            for (std::thread& th : pool) th.join();
        }
        if (promote) {
            for (size_t pos = 0; pos < want.size(); ++pos) {
                const uint32_t victim = victims[pos];
                const int32_t out = layer.expert_in[victim];
                for (const Part* p : {&layer.gate_up, &layer.down}) {
                    check(cudaMemcpy(p->cache + size_t(victim) * p->stride, p->ring + pos * p->stride, p->stride,
                                     cudaMemcpyHostToDevice), "subir un experto del anillo a la caché");
                }
                if (out >= 0) layer.slot_of[size_t(out)] = -1;
                layer.slot_of[size_t(want[pos])] = int32_t(victim);
                layer.expert_in[victim] = want[pos];
            }
            uploads_ += want.size();
        }
        push_map(i);
        ++fetch_calls_;
        fetched_ += want.size();
        fetched_bytes_ += bytes;
        fetch_s_ += seconds_since(t);
    }

    void fill(Part& p, const TensorInfo& all, const std::string& source, const std::string& cached,
              void* reserve, bool from_file) {
        // El fichero mapeado va marcado como de acceso aleatorio, que es lo suyo para leer
        // después un experto suelto. Aquí se lee casi entero y de seguido, y con esa marca
        // cada página de 4 KiB se pide al disco por separado: llenar la caché del 35B
        // tardaba 226 s con un disco que lee esos 16 GiB en 45. Se quita mientras dura.
        const auto t_fill = std::chrono::steady_clock::now();
        if (from_file) {
            upload_from_file(source, 0, p.cache, p.stride * used_);
        } else {
            advise(all, 0, p.stride * used_, MADV_SEQUENTIAL);
            check(cudaMemcpy(p.cache, p.all, p.stride * used_, cudaMemcpyDefault), "llenar la caché de expertos");
            advise(all, 0, p.stride * used_, MADV_RANDOM);
        }
        fill_s_ += seconds_since(t_fill);
        TensorInfo info;
        info.ptr = p.cache;
        info.shape = {slots_, all.shape[1], all.shape[2]};
        info.dtype = all.dtype;
        info.size_bytes = p.stride * slots_;
        info.owns_memory = false;
        engine_.tensors().register_tensor(cached, info);
        names_.push_back(cached);
        if (reserve) {
            // El resto, a la reserva; y el tensor de expertos de siempre pasa a ser ella. Con
            // eso se suelta la copia completa (el mapa del fichero o sus 18 GiB anclados) y
            // los kernels, que leen de ese tensor lo que no está en VRAM, leen de la reserva.
            const auto t_reserve = std::chrono::steady_clock::now();
            const size_t bytes = p.stride * (E_ - used_);
            // Ese tramo va a vivir en la reserva, así que no debe quedarse además en la caché
            // de disco: ocuparía dos veces en RAM y echaría de la caché lo que la siguiente
            // carga sí va a leer (medido: 7-10 GiB releídos del disco en cada carga).
            const bool read = (from_file || all.file_mapped) && read_from_file(source, p.stride * used_, reserve, bytes);
            if (!read && from_file) throw std::runtime_error(source + ": no pude leer los expertos del fichero");
            if (!read) {
                // Sin fichero que leer: del mapa, o de la copia anclada del cargador por su
                // dirección de anfitrión. A través del mapa el núcleo trae 128 KiB por fallo
                // de página: los 2,3 GiB del 35B tardan 30 s por USB, contra 7 leyendo.
                advise(all, p.stride * used_, bytes, MADV_SEQUENTIAL);
                const uint8_t* host = all.host_mapped && all.allocation_ptr
                    ? static_cast<const uint8_t*>(all.allocation_ptr) : p.all;
                std::memcpy(reserve, host + p.stride * used_, bytes);
                advise(all, p.stride * used_, bytes, MADV_PAGEOUT);
            }
            void* device = nullptr;
            check(cudaHostGetDevicePointer(&device, reserve, 0), "ver la reserva de expertos desde la tarjeta");
            p.reserve = static_cast<uint8_t*>(reserve);
            p.all = nullptr;
            engine_.tensors().replace_storage(source, device, reserve, bytes, true);
            ++adopted_;   // desde aquí esa parte de la reserva la suelta el registro
            reserve_s_ += seconds_since(t_reserve);
        }
    }

    // Lee `bytes` de un tensor directamente del fichero, a partir de `offset`, y los saca de
    // la caché de disco. false si no se puede: quien llama tiene otro camino.
    bool read_from_file(const std::string& name, size_t offset, void* destination, size_t bytes) {
        if (!loader_ || loader_->file_path().empty()) return false;
        const TensorEntry* entry = nullptr;
        for (const TensorEntry& candidate : loader_->tensors()) {
            if (candidate.name == name) { entry = &candidate; break; }
        }
        if (!entry || offset + bytes > entry->size) return false;
#ifdef _WIN32
        // Sin pread ni consejos a la caché de disco: lectura corriente del fichero.
        std::ifstream file(loader_->file_path(), std::ios::binary);
        if (!file) return false;
        file.seekg(static_cast<std::streamoff>(entry->offset + offset), std::ios::beg);
        size_t read = 0;
        while (file && read < bytes) {
            const size_t chunk = std::min(bytes - read, size_t(8) << 20);
            file.read(static_cast<char*>(destination) + read, static_cast<std::streamsize>(chunk));
            read += size_t(file.gcount());
            if (size_t(file.gcount()) != chunk) break;
        }
        return read == bytes;
#else
        if (fd_ < 0) {
            fd_ = ::open(loader_->file_path().c_str(), O_RDONLY | O_CLOEXEC);
            if (fd_ < 0) return false;
            (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
        }
        const off_t start = off_t(entry->offset + offset);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t n = ::pread(fd_, static_cast<uint8_t*>(destination) + done,
                                      std::min(bytes - done, size_t(8) << 20), start + off_t(done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += size_t(n);
        }
        (void)posix_fadvise(fd_, start, off_t(bytes), POSIX_FADV_DONTNEED);
        return true;
#endif
    }

    // Sube a la VRAM `bytes` de un tensor leídos del fichero, a trozos y a través de un búfer
    // anclado pequeño: es lo único que pasa por la RAM.
    void upload_from_file(const std::string& name, size_t offset, uint8_t* device, size_t bytes) {
        constexpr size_t kChunk = size_t(64) << 20;
        void* staging = nullptr;
        check(cudaHostAlloc(&staging, std::min(bytes, kChunk), cudaHostAllocDefault), "anclar el búfer de paso");
        try {
            for (size_t done = 0; done < bytes;) {
                const size_t n = std::min(bytes - done, kChunk);
                if (!read_from_file(name, offset + done, staging, n)) {
                    throw std::runtime_error(name + ": no pude leer los expertos del fichero");
                }
                check(cudaMemcpy(device + done, staging, n, cudaMemcpyHostToDevice), "subir expertos a la caché");
                done += n;
            }
        } catch (...) {
            cudaFreeHost(staging);
            throw;
        }
        cudaFreeHost(staging);
    }

    // Consejo al sistema sobre `bytes` de un tensor que vive en el fichero mapeado, a partir
    // de `offset`. Sin efecto si la copia está en RAM anclada.
    static int advise(const TensorInfo& tensor, size_t offset, size_t bytes, int advice) {
        if (!tensor.file_mapped) return 0;
#ifdef _WIN32
        (void)offset; (void)bytes; (void)advice;
        return 0;
#else
        const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
        const uintptr_t begin = (uintptr_t(tensor.ptr) + offset) & ~(page - 1);
        const uintptr_t end = (uintptr_t(tensor.ptr) + offset + bytes + page - 1) & ~(page - 1);
        return madvise(reinterpret_cast<void*>(begin), end - begin, advice);
#endif
    }

    void view(const std::string& name, int32_t* ptr, uint32_t count) {
        TensorInfo info;
        info.ptr = ptr;
        info.shape = {count};
        info.dtype = dtype::INT32();
        info.size_bytes = size_t(count) * sizeof(int32_t);
        info.owns_memory = false;
        engine_.tensors().register_tensor(name, info);
        names_.push_back(name);
    }

    void upload(const Part& p, const uint8_t* from, uint32_t slot) {
        check(cudaMemcpy(p.cache + size_t(slot) * p.stride, from, p.stride, cudaMemcpyDefault),
              "subir un experto a la caché");
    }

    void download(const Part& p, uint32_t slot, uint32_t place) {
        check(cudaMemcpy(p.reserve + size_t(place) * p.stride, p.cache + size_t(slot) * p.stride, p.stride,
                         cudaMemcpyDeviceToHost), "bajar un experto a la reserva");
    }

    void push_map(size_t i) {
        check(cudaMemcpy(maps_ + i * E_, layers_[i].slot_of.data(), E_ * sizeof(int32_t), cudaMemcpyHostToDevice),
              "actualizar el mapa de la caché");
    }

    Engine& engine_;
    const HnfLoader* loader_ = nullptr;
    int fd_ = -1;                    // el fichero del modelo, solo mientras se llena la reserva
    uint32_t E_ = 0, K_ = 0, slots_ = 0;
    uint32_t used_ = 0;              // huecos ocupados: slots_, o slots_ - 1 con reserva
    bool reserve_ = false;
    size_t reserve_bytes_ = 0;
    bool mapeo_ = false;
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
    std::vector<int32_t> host_records_;
    uint64_t clock_ = 0, tokens_ = 0, misses_ = 0, uploads_ = 0;
};

}  // namespace helios
