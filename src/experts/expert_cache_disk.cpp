// src/experts/expert_cache_disk.cpp
// Los expertos que no caben ni en VRAM ni en RAM (expert_cache_disk.hpp).

#include "expert_cache.hpp"
#include "expert_cache_disk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <utility>

namespace helios {

void ExpertCache::open_disk(const std::vector<uint32_t>& indices) {
    disk_ = std::make_unique<ExpertDisk>();
    ExpertDisk& d = *disk_;
    size_t outside_bytes = 0;   // todos los que no están en VRAM
    const size_t outside = E_ - used_;
    for (uint32_t l : indices) {
        const std::string up = expert_name(arch_prefix_, l, "gate_up"), down = expert_name(arch_prefix_, l, "down");
        const TensorEntry *g = file_entry(up), *w = file_entry(down);
        if (!g || !w) throw std::runtime_error(up + ": no está en el fichero");
        const size_t gate_up_stride = g->size / E_, down_stride = w->size / E_;
        size_t p = 0;
        while (p < d.pools.size() && (d.pools[p].gate_up_stride != gate_up_stride || d.pools[p].down_stride != down_stride)) ++p;
        if (p == d.pools.size()) {
            d.pools.emplace_back();
            d.pools[p].gate_up_stride = gate_up_stride;
            d.pools[p].down_stride = down_stride;
        }
        ++d.pools[p].layers;
        d.sources.push_back({p, g->offset, w->offset});
        outside_bytes += outside * (gate_up_stride + down_stride);
    }
    if (!d.file.open(loader_->file_path())) throw std::runtime_error("modo disco: no pude abrir el fichero del modelo");
    // Con el modelo repartido, cada tarjeta se lleva la parte de la RAM que toca a sus capas. Cada
    // tamaño tiene lo mínimo (los de una capa) y lo demás se reparte según sus capas.
    const double budget = double(loader_->expert_ram_bytes()) * double(indices.size()) /
                          double(std::max<size_t>(loader_->expert_layers(), 1));
    double least = 0.0;
    for (const ExpertDisk::Pool& p : d.pools) least += double(std::min(outside + kDiskSpareFrames, outside * p.layers) * p.expert_bytes());
    const double rest = double(outside_bytes) - least;
    const double share = rest > 0.0 ? std::min(1.0, std::max(0.0, (budget - least) / rest)) : 0.0;
    void* host = nullptr;
    const auto pin = [&](size_t bytes, uint8_t*& to, void*& device) {
        if (cudaHostAlloc(&host, bytes, cudaHostAllocMapped) != cudaSuccess) {
            (void)cudaGetLastError();
            throw std::runtime_error("no pude anclar la RAM de los expertos (" + std::to_string(bytes >> 20) + " MiB)");
        }
        to = static_cast<uint8_t*>(host);
        check(cudaHostGetDevicePointer(&device, host, 0), "ver la RAM de los expertos desde la tarjeta");
    };
    size_t places = 0;
    for (ExpertDisk::Pool& p : d.pools) {
        const size_t whole = outside * p.layers, minimum = std::min(outside + kDiskSpareFrames, whole);
        const size_t count = minimum + size_t(share * double(whole - minimum));
        pin(count * p.gate_up_stride, p.gate_up, p.gate_up_device);
        pin(count * p.down_stride, p.down, p.down_device);
        p.frames.resize(count);
        places += count;
        reserve_bytes_ += count * p.expert_bytes();
    }
    std::cerr << "[caché de expertos] modo disco: sitio en RAM para " << places << " de los " << outside * indices.size()
              << " expertos que no están en VRAM (" << (reserve_bytes_ >> 20) << " MiB, " << d.pools.size()
              << (d.pools.size() == 1 ? " tamaño" : " tamaños") << "), lectura " << (d.file.direct() ? "directa" : "normal") << std::endl;
}

void ExpertCache::close_disk() {
    if (!disk_) return;
    disk_->preload_stop = true;
    if (disk_->preloader.joinable()) disk_->preloader.join();
    for (ExpertDisk::Pool& p : disk_->pools) {
        if (p.gate_up) cudaFreeHost(p.gate_up);
        if (p.down) cudaFreeHost(p.down);
    }
    if (disk_->reads) {
        std::cerr << "[caché de expertos] disco: " << disk_->reads << " expertos leídos (" << (disk_->read_bytes >> 20)
                  << " MiB en " << disk_->seconds << " s), "
                  << double(disk_->decode_reads) / double(std::max<uint64_t>(tokens_, 1)) << " por token al generar" << std::endl;
    }
    disk_.reset();
}

void ExpertCache::frame_moving(uint32_t place, size_t layer, int32_t expert) {
    if (!disk_) return;
    ExpertDisk::Frame& f = disk_->pool_of(layer).frames[place];
    f.layer = int32_t(layer);
    f.expert = expert;
    f.moving = true;
}

void ExpertCache::frame_settled(uint32_t place, size_t layer, uint64_t last_used) {
    if (!disk_) return;
    ExpertDisk::Frame& f = disk_->pool_of(layer).frames[place];
    f.moving = false;
    f.last_used = last_used;
}

void ExpertDisk::split(std::vector<Piece>& to, size_t layer, int32_t expert, uint32_t frame, size_t piece) {
    const Pool& pool = pool_of(layer);
    const Source& source = sources[layer];
    const auto add = [&](uint64_t from, uint8_t* at, size_t bytes) {
        while (bytes) {
            const size_t n = std::min<size_t>(bytes, piece - size_t(from % piece));
            to.push_back({from, at, n});
            from += n, at += n, bytes -= n;
        }
    };
    add(source.gate_up + uint64_t(expert) * pool.gate_up_stride, pool.gate_up + size_t(frame) * pool.gate_up_stride, pool.gate_up_stride);
    add(source.down + uint64_t(expert) * pool.down_stride, pool.down + size_t(frame) * pool.down_stride, pool.down_stride);
}

void ExpertDisk::read_pieces(void* disk) {
    ExpertDisk& d = *static_cast<ExpertDisk*>(disk);
    const auto t = std::chrono::steady_clock::now();
    d.readers.run(int(d.pieces.size()), [&](int p) {
        const Piece& piece = d.pieces[size_t(p)];
        if (!d.file.read(piece.from, piece.to, piece.bytes)) d.failed = true;
    });
    d.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

void ExpertCache::start_disk_preload() {
    const char* off = std::getenv("HELIOS_EXPERTOS_PRECARGA");
    if (off && *off == '0') return;
    ExpertDisk& d = *disk_;
    d.preload_of.assign(layers_.size() * E_, -1);
    // Por uso según el perfil; sin él, los primeros de cada capa por turnos.
    struct Item { uint64_t count; size_t layer; int32_t expert; };
    std::vector<Item> items;
    for (uint32_t e = 0; e < E_; ++e) {
        for (size_t i = 0; i < layers_.size(); ++i) {
            if (layers_[i].slot_of[e] == ExpertDisk::kOnDisk)
                items.push_back({profile_counts_.empty() ? 0 : profile_counts_[i * E_ + e], i, int32_t(e)});
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.count > b.count; });
    // Los sitios se dan del último al primero: quien genera coge antes los primeros, los de los menos usados.
    std::vector<size_t> left;
    for (const ExpertDisk::Pool& p : d.pools) left.push_back(p.frames.size());
    for (const Item& item : items) {
        size_t& room = left[d.sources[item.layer].pool];
        if (!room) continue;
        const int32_t at = int32_t(d.preloads.size());
        ExpertDisk::Preload& p = d.preloads.emplace_back();
        p.layer = item.layer;
        p.expert = item.expert;
        p.frame = uint32_t(--room);
        d.pool_of(item.layer).frames[p.frame].preload = at;
        d.preload_of[item.layer * E_ + size_t(item.expert)] = at;
    }
    d.preloads_open = d.preloads.size();
    d.preloader = std::thread([&d] {
        const auto t = std::chrono::steady_clock::now();
        CpuPool pool(8, false);
        std::vector<ExpertDisk::Piece> pieces;
        size_t bytes = 0;
        // Por tandas de expertos y en trozos de 1 MiB: así el SSD tiene siempre varias lecturas pendientes.
        constexpr size_t kBatch = 8;
        std::vector<ExpertDisk::Preload*> batch;
        for (size_t next = 0; next < d.preloads.size() && !d.preload_stop;) {
            pieces.clear();
            batch.clear();
            for (; next < d.preloads.size() && batch.size() < kBatch; ++next) {
                ExpertDisk::Preload& p = d.preloads[next];
                int expected = ExpertDisk::kPending;
                if (!p.state.compare_exchange_strong(expected, ExpertDisk::kReading)) continue;
                d.split(pieces, p.layer, p.expert, p.frame, DirectFile::kPiece);
                batch.push_back(&p);
            }
            pool.run(int(pieces.size()), [&](int k) {
                const ExpertDisk::Piece& piece = pieces[size_t(k)];
                if (!d.file.read(piece.from, piece.to, piece.bytes)) d.failed = true;
            });
            for (const ExpertDisk::Piece& piece : pieces) bytes += piece.bytes;
            for (ExpertDisk::Preload* p : batch) p->state.store(ExpertDisk::kDone, std::memory_order_release);
        }
        std::cerr << "[caché de expertos] precarga de la RAM: " << (bytes >> 20) << " MiB en " << seconds_since(t) << " s" << std::endl;
    });
}

void ExpertCache::collect_preloads() {
    ExpertDisk& d = *disk_;
    if (!d.preloads_open) return;
    for (ExpertDisk::Preload& p : d.preloads) {
        const int state = p.state.load(std::memory_order_acquire);
        if (state == ExpertDisk::kPending) break;   // van en orden: detrás no hay ninguno acabado
        if (state != ExpertDisk::kDone) continue;
        p.state = ExpertDisk::kGone;
        --d.preloads_open;
        ExpertDisk::Frame& frame = d.pool_of(p.layer).frames[p.frame];
        frame.preload = -1;
        frame.layer = int32_t(p.layer);
        frame.expert = p.expert;
        frame.last_used = 0;
        layers_[p.layer].slot_of[size_t(p.expert)] = -1 - int32_t(p.frame);
    }
}

void ExpertCache::fetch_disk(size_t i, const int32_t* indices, size_t count, bool overlap) {
    ExpertDisk& d = *disk_;
    ExpertDisk::Pool& pool = d.pool_of(i);
    Layer& layer = layers_.at(i);
    const uint64_t stamp = clock_ + 1;
    const bool decode = count <= K_;
    // En la tanda la tarjeta lee de la RAM lo que no está en VRAM, y aquí se cambia lo que hay en ella:
    // los intercambios del último token tienen que haber acabado.
    if (!decode) {
        if (up_stream_) check(cudaStreamSynchronize(up_stream_), "esperar a las subidas");
        if (!downs_.empty()) {
            check(cudaStreamSynchronize(down_stream_), "esperar a las bajadas");
            settle_downs();
        }
    }
    collect_preloads();
    // Lo que esta pasada necesita: lo que ya está se marca (no puede salir) y el resto se lee.
    std::vector<int32_t> want;
    std::vector<char> seen(E_, 0);
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_ || seen[size_t(expert)]) continue;
        seen[size_t(expert)] = 1;
        if (layer.slot_of[size_t(expert)] == ExpertDisk::kOnDisk && d.preloads_open) {
            // Si la precarga lo está leyendo ahora mismo, se la espera; si no ha empezado, se le quita.
            const int32_t at = d.preload_of[i * E_ + size_t(expert)];
            if (at >= 0) {
                ExpertDisk::Preload& p = d.preloads[size_t(at)];
                int state = ExpertDisk::kPending;
                if (p.state.compare_exchange_strong(state, ExpertDisk::kGone)) {
                    --d.preloads_open;
                    pool.frames[p.frame].preload = -1;
                } else if (state != ExpertDisk::kGone) {
                    while (p.state.load(std::memory_order_acquire) == ExpertDisk::kReading) std::this_thread::yield();
                    collect_preloads();
                }
            }
        }
        const int32_t at = layer.slot_of[size_t(expert)];
        if (at == ExpertDisk::kOnDisk) want.push_back(expert);
        else if (at >= 0) layer.last_used[size_t(at)] = stamp;
        else pool.frames[size_t(-1 - at)].last_used = stamp;
    }
    // La precarga puede haber cambiado sitios de esta capa que la tarjeta aún no conoce.
    if (want.empty()) {
        if (!decode) push_map(i);
        return;
    }
    // Quién sale: primero los sitios libres y luego el que lleva más tiempo sin usarse. A igualdad (una
    // tanda larga usa casi todos los expertos de cada capa), el de la capa que más tardará en volver a
    // calcularse, que es la que se acaba de dejar atrás: con el más antiguo a secas, cada tanda
    // echaría justo lo que la siguiente pide.
    const size_t L = layers_.size();
    std::vector<std::pair<uint64_t, uint32_t>> candidates;
    const auto collect = [&] {
        candidates.clear();
        for (uint32_t f = 0; f < pool.frames.size(); ++f) {
            const ExpertDisk::Frame& frame = pool.frames[f];
            if (frame.moving) continue;
            if (frame.preload >= 0 && d.preloads[size_t(frame.preload)].state != ExpertDisk::kPending) continue;
            if (frame.expert < 0) { candidates.push_back({0, f}); continue; }
            if (size_t(frame.layer) == i && seen[size_t(frame.expert)]) continue;
            candidates.push_back({(frame.last_used + 1) * L + (i + L - size_t(frame.layer)) % L, f});
        }
    };
    for (bool chosen = false; !chosen;) {
        collect();
        if (candidates.size() < want.size() && !downs_.empty()) {
            check(cudaStreamSynchronize(down_stream_), "esperar a las bajadas");
            settle_downs();
            collect();
        }
        if (candidates.size() < want.size()) throw std::runtime_error("modo disco: no hay sitio en RAM para los expertos de una capa");
        std::nth_element(candidates.begin(), candidates.begin() + std::ptrdiff_t(want.size() - 1), candidates.end());
        chosen = true;
        for (size_t w = 0; w < want.size(); ++w) {
            ExpertDisk::Frame& frame = pool.frames[candidates[w].second];
            if (frame.preload < 0) continue;
            int state = ExpertDisk::kPending;
            if (d.preloads[size_t(frame.preload)].state.compare_exchange_strong(state, ExpertDisk::kGone)) {
                --d.preloads_open;
                frame.preload = -1;
            } else {
                chosen = false;   // la precarga acaba de empezar con ese sitio: se elige otra vez
            }
        }
    }
    d.pieces.clear();
    for (size_t w = 0; w < want.size(); ++w) {
        const uint32_t f = candidates[w].second;
        ExpertDisk::Frame& frame = pool.frames[f];
        if (frame.expert >= 0) layers_[size_t(frame.layer)].slot_of[size_t(frame.expert)] = ExpertDisk::kOnDisk;
        frame = {};
        frame.layer = int32_t(i);
        frame.expert = want[w];
        frame.last_used = stamp;
        layer.slot_of[size_t(want[w])] = -1 - int32_t(f);
        d.split(d.pieces, i, want[w], f);
    }
    // Un fallo de lectura no tiene arreglo: los sitios ya son de los nuevos. Queda apuntado en `failed` y
    // el turno acaba en error (aquí o en after_token), también los siguientes.
    if (decode && overlap) {
        open_up_stream();
        check(cudaLaunchHostFunc(up_stream_, &ExpertDisk::read_pieces, &d), "pedir la lectura del disco");
    } else {
        ExpertDisk::read_pieces(&d);
    }
    if (d.failed) throw std::runtime_error("modo disco: no pude leer un experto del fichero del modelo");
    // El mapa de la capa de la que ha salido alguno no hace falta subirlo: nadie lee la entrada de un
    // experto sin pasar antes por aquí, y al traerlo se sube. En decode lo sube el intercambio.
    if (!decode) push_map(i);
    d.reads += want.size();
    d.read_bytes += want.size() * pool.expert_bytes();
    if (decode) d.decode_reads += want.size();
}

}  // namespace helios
