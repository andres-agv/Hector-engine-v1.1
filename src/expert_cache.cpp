// expert_cache.cpp
// Montaje y desmontaje de la caché de expertos (expert_cache.hpp): reserva, anillo,
// huecos de VRAM por capa y los tensores que ve el grafo.

#include "expert_cache.hpp"
#include "expert_cache_cpu.hpp"
#include "expert_cache_disk.hpp"
#include "../kernels/kernels.hpp"
#include "../kernels/moe_prefill_stage.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace helios {

ExpertCache::ExpertCache(Engine& engine, const ArchDescriptor& arch, uint32_t slots, const HnfLoader* loader,
                         uint32_t visits)
    : engine_(engine), loader_(loader), visits_(std::max(visits, 1u)) {
    const uint32_t E = arch.moe_experts;
    arch_prefix_ = arch.prefix;
    K_ = arch.moe_top_k;
    E_ = E;
    slots_ = std::min(slots, E);
    // El modo lo eligió la carga según la RAM (host_ram.hpp) y el cargador lo aplicó.
    const ExpertMemory mode = loader ? loader->expert_memory() : ExpertMemory::Completa;
    // El modo disco es una reserva con menos sitios que expertos: comparte sus intercambios.
    const bool disk = slots_ < E && mode == ExpertMemory::Disco;
    reserve_ = disk || (slots_ < E && mode == ExpertMemory::Reserva);
    mapeo_ = slots_ < E && mode == ExpertMemory::Mapeo;
    if (slots_ < K_) throw std::invalid_argument("la caché de expertos necesita al menos top-k huecos");
    if (disk && slots_ <= K_ + 1) throw std::invalid_argument("el modo disco necesita dos huecos más que expertos por token");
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
    // Lo que decide cómo se intercambia con reserva se mira antes de contar los huecos: la bajada en
    // segundo plano deja dos libres por capa en vez de uno.
    // Con menos de cinco sextos de los expertos en VRAM compensa parar en cada capa e
    // intercambiar los que faltan antes de calcular; con más, fallan pocos y gana el decode
    // en CUDA Graph. MiniCPM5 en la 5070 Laptop (2026-12-15), directa y previa en tok/s: 90 de
    // 160 huecos, 48 y 62; 115, 67 y 80; 130, 85 y 89; 142, 98 y 93. El límite era la mitad.
    // HELIOS_RESERVA_PREVIA / HELIOS_RESERVA_DIRECTA lo fuerzan.
    reserve_before_ = reserve_ && (disk || std::getenv("HELIOS_RESERVA_PREVIA") ||
                                   (!std::getenv("HELIOS_RESERVA_DIRECTA") && 6 * size_t(slots_) < 5 * E));
    {
        const char* d = std::getenv("HELIOS_RESERVA_BAJADA");
        async_down_ = disk || (reserve_before_ && slots_ > K_ + 1 && !(d && *d == '0'));
        const char* o = std::getenv("HELIOS_RESERVA_SOLAPE");
        overlap_up_ = async_down_ && !(o && *o == '0');
    }
    if (reserve_) {
        used_ = slots_ - (async_down_ ? 2 : 1);
        if (disk) {
            try {
                open_disk(indices);
            } catch (...) {
                close_disk();
                throw;
            }
        }
        for (uint32_t l : indices) {
            if (disk) break;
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
        if (!disk && pool.size() != indices.size() * 2) {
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
        load_profile(indices);
        build_layers(arch, indices, pool);
    } catch (...) {
        for (size_t j = adopted_; j < pool.size(); ++j) cudaFreeHost(pool[j]);
        close_file();
        release();
        throw;
    }
    if (layers_.empty()) return;
    uses_.assign(layers_.size() * E_, 0);
    if (mapeo_) start_warmup();
    if (disk_) start_disk_preload();
    start_prefill_cpu();
    if (async_down_) std::cerr << "[caché de expertos] reserva: el que sale baja en segundo plano (dos huecos libres por capa)"
                               << (overlap_up_ ? "; la subida se solapa con los que ya están" : "") << std::endl;
    if (reserve_ && !disk) {
        std::cerr << "[caché de expertos] " << layers_.size() << " capas: anclar la reserva " << pool_s
                  << " s, llenar la VRAM " << fill_s_ << " s, llenar la reserva " << reserve_s_ << " s" << std::endl;
    }
    if (mapeo_) {
        std::cerr << "[caché de expertos] " << layers_.size() << " capas en mapeo: anillo de " << ring_experts_
                  << " expertos (" << ((ring_gate_up_bytes_ + ring_down_bytes_) >> 20) << " MiB anclados), llenar la VRAM "
                  << fill_s_ << " s" << std::endl;
    }
}

ExpertCache::~ExpertCache() {
    release();
    if (tokens_) {
        std::cerr << "[caché de expertos] " << layers_.size() << " capas, " << slots_ << " de " << E_
                  << " huecos: " << tokens_ << " tokens, " << double(misses_) / double(tokens_)
                  << " lecturas de RAM por token, " << uploads_ << " expertos subidos" << std::endl;
    }
    if (fetch_calls_ && reserve_) {
        std::cerr << "[caché de expertos] reserva: " << fetch_calls_ << " capas con fallos, intercambio antes de calcular en "
                  << fetch_s_ << " s" << std::endl;
    } else if (fetch_calls_ && complete_before_) {
        std::cerr << "[caché de expertos] copia completa: " << fetch_calls_ << " capas con fallos, subida antes de calcular en "
                  << fetch_s_ << " s" << std::endl;
    } else if (fetch_calls_) {
        std::cerr << "[caché de expertos] mapeo: " << fetch_calls_ << " capas con fallos, " << fetched_
                  << " expertos copiados al anillo (" << (fetched_bytes_ >> 20) << " MiB) en " << fetch_s_ << " s" << std::endl;
    }
}

void ExpertCache::build_layers(const ArchDescriptor& arch, const std::vector<uint32_t>& indices,
                               const std::vector<void*>& pool) {
    const uint32_t E = E_;
    for (size_t i = 0; i < indices.size(); ++i) {
        const uint32_t l = indices[i];
        // Se apunta antes de llenarla: si la segunda parte falla, release() suelta la primera.
        layers_.emplace_back();
        Layer& layer = layers_.back();
        layer.index = l;
        filling_ = initial_.empty() ? nullptr : &initial_[i];
        layer.gate_up = part(expert_name(arch, l, "gate_up"), GraphBuilder::expert_cache_name(arch, l, "gate_up"),
                             pool.empty() ? nullptr : pool[2 * i], ring_gate_up_, ring_gate_up_device_, ring_gate_up_bytes_);
        layer.down = part(expert_name(arch, l, "down"), GraphBuilder::expert_cache_name(arch, l, "down"),
                          pool.empty() ? nullptr : pool[2 * i + 1], ring_down_, ring_down_device_, ring_down_bytes_);
        layer.slot_of.resize(E);
        layer.expert_in.assign(slots_, -1);
        layer.last_used.assign(slots_, 0);
        // Los de VRAM: los primeros o, con perfil, los suyos (en el orden en que fill() los subió).
        std::vector<char> in_vram(E, 0);
        for (uint32_t s = 0; s < used_; ++s) {
            const int32_t e = filling_ ? (*filling_)[s] : int32_t(s);
            layer.slot_of[size_t(e)] = int32_t(s);
            layer.expert_in[s] = e;
            in_vram[size_t(e)] = 1;
        }
        filling_ = nullptr;
        // Los demás, en la RAM: en su sitio de la reserva (por orden) o, sin ella, en el suyo de siempre.
        // En mapeo no están en ningún sitio que la tarjeta lea hasta que fetch() los trae.
        int32_t place = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (!in_vram[e]) layer.slot_of[e] = disk_ ? ExpertDisk::kOnDisk : mapeo_ ? -1 : -1 - (reserve_ ? place++ : int32_t(e));
        }
        layer.spare = used_;
        if (async_down_) {
            for (uint32_t slot = used_; slot < slots_; ++slot) layer.free_slots.push_back(slot);
            layer.leaving.assign(slots_, 0);
        }
    }
    close_file();
    if (layers_.empty()) return;
    // Mapas y registros de todas las capas, seguidos: se leen y escriben de una vez.
    check(cudaMalloc(&maps_, layers_.size() * E * sizeof(int32_t)), "reservar los mapas de la caché");
    // Un registro por pasada; una pasada que no corre deja el suyo a -1 (nada que apuntar).
    const size_t record_count = layers_.size() * visits_ * K_;
    check(cudaMalloc(&records_, record_count * sizeof(int32_t)), "reservar los registros de la caché");
    check(cudaMemset(records_, 0xFF, record_count * sizeof(int32_t)), "limpiar los registros");
    host_records_.resize(record_count);
    for (size_t i = 0; i < layers_.size(); ++i) {
        view(GraphBuilder::expert_cache_name(arch, layers_[i].index, "map"), maps_ + i * E, E);
        for (uint32_t v = 0; v < visits_; ++v)
            view(GraphBuilder::expert_cache_name(arch, layers_[i].index, record_name(v)), records_ + (i * visits_ + v) * K_, K_);
        push_map(i);
        if (mapeo_ || reserve_before_) kernels::set_moe_fetch_hook(maps_ + i * E, &ExpertCache::fetch_hook, this);
        // Prefill: los que no están en VRAM suben a un búfer de la tarjeta (moe_prefill_stage.hpp) si su copia
        // de RAM es memoria anclada: la reserva, el anillo del mapeo o la copia completa. El fichero mapeado, no.
        unsigned int flags = 0;
        bool pinned = reserve_ || mapeo_;
        if (!pinned && cudaHostGetFlags(&flags, const_cast<uint8_t*>(layers_[i].gate_up.all)) == cudaSuccess) pinned = true;
        else if (!pinned) (void)cudaGetLastError();
        kernels::set_moe_prefill_stage(maps_ + i * E, pinned);
    }
}

void ExpertCache::release() {
    stop_warmup();   // antes de soltar el mapa que está leyendo
    stop_prefill_cpu();
    save_profile();
    engine_.activate();
    if (down_stream_) {
        cudaStreamSynchronize(down_stream_);
        for (const Down& d : downs_) cudaEventDestroy(d.done);
        for (cudaEvent_t e : spare_events_) cudaEventDestroy(e);
        downs_.clear();
        spare_events_.clear();
        cudaStreamDestroy(down_stream_);
        down_stream_ = nullptr;
    }
    if (up_stream_) {
        cudaStreamSynchronize(up_stream_);
        cudaEventDestroy(up_ready_);
        cudaStreamDestroy(up_stream_);
        up_stream_ = nullptr;
        up_ready_ = nullptr;
    }
    stop_async();
    close_disk();   // con los streams de intercambio ya parados
    if (cpu_) {
        cpu_->report();
        cpu_.reset();
    }
    if (maps_) {
        for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_fetch_hook(maps_ + i * E_, nullptr, nullptr);
        for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_prefill_stage(maps_ + i * E_, false);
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

ExpertCache::Part ExpertCache::part(const std::string& source, const std::string& cached, void* reserve,
                                    uint8_t* ring, void* ring_device, size_t ring_bytes) {
    const TensorInfo& all = engine_.tensors().at(source);
    if (all.shape.size() != 3 || all.shape[0] != E_) throw std::runtime_error(source + ": no son expertos empaquetados");
    // Sin datos: el cargador lo dejó para que se lea aquí del fichero (modos Reserva y Mapeo).
    const bool from_file = all.ptr == nullptr;
    if (from_file && !reserve && !mapeo_ && !disk_) {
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
        if (disk_) {
            // El tensor de expertos de la capa pasa a ser la RAM común, con sus sitios.
            const bool up = source.find("gate_up") != std::string::npos;
            p.all = nullptr;
            const ExpertDisk::Pool& pool = disk_->pool_of(layers_.size() - 1);   // la capa que se está montando
            p.reserve = up ? pool.gate_up : pool.down;
            engine_.tensors().point_storage(source, up ? pool.gate_up_device : pool.down_device,
                                            p.stride * pool.frames.size(), true);
        }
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

const TensorEntry* ExpertCache::file_entry(const std::string& name) const {
    if (!loader_ || loader_->file_path().empty()) return nullptr;
    for (const TensorEntry& candidate : loader_->tensors()) {
        if (candidate.name == name) return &candidate;
    }
    return nullptr;
}

void ExpertCache::view(const std::string& name, int32_t* ptr, uint32_t count) {
    TensorInfo info;
    info.ptr = ptr;
    info.shape = {count};
    info.dtype = dtype::INT32();
    info.size_bytes = size_t(count) * sizeof(int32_t);
    info.owns_memory = false;
    engine_.tensors().register_tensor(name, info);
    names_.push_back(name);
}

void ExpertCache::push_map(size_t i) {
    check(cudaMemcpy(maps_ + i * E_, layers_[i].slot_of.data(), E_ * sizeof(int32_t), cudaMemcpyHostToDevice),
          "actualizar el mapa de la caché");
}

}  // namespace helios
