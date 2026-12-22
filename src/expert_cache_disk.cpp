// src/expert_cache_disk.cpp
// Los expertos que no caben ni en VRAM ni en RAM (expert_cache_disk.hpp).

#include "expert_cache.hpp"
#include "expert_cache_disk.hpp"

#include <algorithm>
#include <atomic>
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

void ExpertCache::fetch_disk(size_t i, const int32_t* indices, size_t count) {
    ExpertDisk& d = *disk_;
    ExpertDisk::Pool& pool = d.pool_of(i);
    const ExpertDisk::Source& source = d.sources[i];
    Layer& layer = layers_.at(i);
    const uint64_t stamp = clock_ + 1;
    const bool decode = count <= K_;
    // En la tanda la tarjeta lee de la RAM lo que no está en VRAM, y aquí se cambia lo que hay en ella:
    // las bajadas del último token tienen que haber acabado.
    if (!decode && !downs_.empty()) {
        check(cudaStreamSynchronize(down_stream_), "esperar a las bajadas");
        settle_downs();
    }
    // Lo que esta pasada necesita: lo que ya está se marca (no puede salir) y el resto se lee.
    std::vector<int32_t> want;
    std::vector<char> seen(E_, 0);
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_ || seen[size_t(expert)]) continue;
        seen[size_t(expert)] = 1;
        const int32_t at = layer.slot_of[size_t(expert)];
        if (at == ExpertDisk::kOnDisk) want.push_back(expert);
        else if (at >= 0) layer.last_used[size_t(at)] = stamp;
        else pool.frames[size_t(-1 - at)].last_used = stamp;
    }
    if (want.empty()) return;
    const auto t = std::chrono::steady_clock::now();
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
            if (frame.expert < 0) { candidates.push_back({0, f}); continue; }
            if (size_t(frame.layer) == i && seen[size_t(frame.expert)]) continue;
            candidates.push_back({(frame.last_used + 1) * L + (i + L - size_t(frame.layer)) % L, f});
        }
    };
    collect();
    if (candidates.size() < want.size() && !downs_.empty()) {
        check(cudaStreamSynchronize(down_stream_), "esperar a las bajadas");
        settle_downs();
        collect();
    }
    if (candidates.size() < want.size()) throw std::runtime_error("modo disco: no hay sitio en RAM para los expertos de una capa");
    std::nth_element(candidates.begin(), candidates.begin() + std::ptrdiff_t(want.size() - 1), candidates.end());

    struct Piece { uint64_t from; uint8_t* to; size_t bytes; };
    std::vector<Piece> pieces;
    const auto split = [&](uint64_t from, uint8_t* to, size_t bytes) {
        while (bytes) {
            const size_t n = std::min<size_t>(bytes, DirectFile::kPiece - size_t(from % DirectFile::kPiece));
            pieces.push_back({from, to, n});
            from += n, to += n, bytes -= n;
        }
    };
    for (size_t w = 0; w < want.size(); ++w) {
        const uint32_t f = candidates[w].second;
        ExpertDisk::Frame& frame = pool.frames[f];
        if (frame.expert >= 0) layers_[size_t(frame.layer)].slot_of[size_t(frame.expert)] = ExpertDisk::kOnDisk;
        // Libre hasta que esté leído: si la lectura falla, ningún mapa apunta a medio experto.
        frame = {};
        split(source.gate_up + uint64_t(want[w]) * pool.gate_up_stride, pool.gate_up + size_t(f) * pool.gate_up_stride, pool.gate_up_stride);
        split(source.down + uint64_t(want[w]) * pool.down_stride, pool.down + size_t(f) * pool.down_stride, pool.down_stride);
    }
    std::atomic<bool> failed{false};
    d.readers.run(int(pieces.size()), [&](int p) {
        const Piece& piece = pieces[size_t(p)];
        if (!d.file.read(piece.from, piece.to, piece.bytes)) failed = true;
    });
    if (failed) throw std::runtime_error("modo disco: no pude leer un experto del fichero del modelo");
    for (size_t w = 0; w < want.size(); ++w) {
        const uint32_t f = candidates[w].second;
        pool.frames[f].layer = int32_t(i);
        pool.frames[f].expert = want[w];
        pool.frames[f].last_used = stamp;
        layer.slot_of[size_t(want[w])] = -1 - int32_t(f);
    }
    // El mapa de la capa de la que ha salido alguno no hace falta subirlo: nadie lee la entrada de un
    // experto sin pasar antes por aquí, y al traerlo se sube. En decode lo sube el intercambio.
    if (!decode) push_map(i);
    d.reads += want.size();
    d.read_bytes += want.size() * pool.expert_bytes();
    if (decode) d.decode_reads += want.size();
    d.seconds += seconds_since(t);
}

}  // namespace helios
