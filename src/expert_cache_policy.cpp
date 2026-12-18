// expert_cache_policy.cpp
// Qué experto ocupa cada hueco de VRAM: lo que se usó en cada token, el más antiguo
// como víctima, intercambio con la reserva y, en mapeo, la copia al anillo (fetch).

#include "expert_cache.hpp"
#include "expert_cache_cpu.hpp"
#include "../kernels/kernels.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace helios {

void ExpertCache::after_token() {
    if (layers_.empty()) return;
    if (cpu_) {
        cpu_->after_token();
        return;
    }
    check(cudaMemcpy(host_records_.data(), records_, host_records_.size() * sizeof(int32_t),
                     cudaMemcpyDeviceToHost), "leer los registros de la caché");
    if (async_) settle_uploads();
    ++clock_;
    ++tokens_;
    for (size_t i = 0; i < layers_.size(); ++i) {
        Layer& layer = layers_[i];
        // Las K elecciones de cada pasada por la capa, seguidas.
        const int32_t* record = host_records_.data() + i * visits_ * K_;
        const uint32_t choices = visits_ * K_;
        for (uint32_t k = 0; k < choices; ++k) {
            if (record[k] >= 0) count_use(i, record[k] & ~kernels::MOE_CACHE_MISS);
        }
        // Primero lo que sí estaba: que no se desaloje en este mismo token.
        for (uint32_t k = 0; k < choices; ++k) {
            if (record[k] < 0 || (record[k] & kernels::MOE_CACHE_MISS)) continue;
            const int32_t slot = layer.slot_of[size_t(record[k])];
            if (slot >= 0) layer.last_used[size_t(slot)] = clock_;
        }
        bool changed = false;
        std::vector<int32_t> incoming;       // en segundo plano: los que suben en esta capa
        for (uint32_t k = 0; k < choices; ++k) {
            if (record[k] < 0 || !(record[k] & kernels::MOE_CACHE_MISS)) continue;
            const int32_t expert = record[k] & ~kernels::MOE_CACHE_MISS;
            ++misses_;
            if (uint32_t(expert) >= E_ || layer.slot_of[size_t(expert)] >= 0) continue;
            if (reserve_) swap_in(layer, expert, clock_);
            else replace(layer, expert, !async_);
            if (async_) incoming.push_back(expert);
            ++uploads_;
            changed = true;
        }
        if (changed && async_) start_uploads(i, incoming);
        else if (changed) push_map(i);
    }
}

uint32_t ExpertCache::oldest(const Layer& layer) const {
    uint32_t victim = slots_;
    for (uint32_t s = 0; s < slots_; ++s) {
        if (layer.expert_in[s] < 0) continue;
        if (victim == slots_ || layer.last_used[s] < layer.last_used[victim]) victim = s;
    }
    return victim;
}

void ExpertCache::replace(Layer& layer, int32_t expert, bool copy) {
    const uint32_t victim = oldest(layer);
    const int32_t out = layer.expert_in[victim];
    layer.slot_of[size_t(out)] = -1 - out;
    layer.slot_of[size_t(expert)] = int32_t(victim);
    layer.expert_in[victim] = expert;
    layer.last_used[victim] = clock_;
    if (!copy) return;
    upload(layer.gate_up, layer.gate_up.all + size_t(expert) * layer.gate_up.stride, victim);
    upload(layer.down, layer.down.all + size_t(expert) * layer.down.stride, victim);
}

void ExpertCache::swap_in(Layer& layer, int32_t expert, uint64_t stamp) {
    const uint32_t place = uint32_t(-1 - layer.slot_of[size_t(expert)]);
    const uint32_t target = layer.spare;
    upload(layer.gate_up, layer.gate_up.reserve + size_t(place) * layer.gate_up.stride, target);
    upload(layer.down, layer.down.reserve + size_t(place) * layer.down.stride, target);
    layer.slot_of[size_t(expert)] = int32_t(target);
    layer.expert_in[target] = expert;
    layer.last_used[target] = UINT64_MAX;   // el que acaba de subir no es candidato
    const uint32_t victim = oldest(layer);
    layer.last_used[target] = stamp;
    const int32_t out = layer.expert_in[victim];
    download(layer.gate_up, victim, place);
    download(layer.down, victim, place);
    layer.slot_of[size_t(out)] = -1 - int32_t(place);
    layer.expert_in[victim] = -1;
    layer.spare = victim;
}

void ExpertCache::fetch_hook(void* owner, const int32_t* slot_map, const int32_t* indices, size_t count) {
    ExpertCache& cache = *static_cast<ExpertCache*>(owner);
    const size_t layer = size_t(slot_map - cache.maps_) / cache.E_;
    if (cache.reserve_) cache.fetch_reserve(layer, indices, count);
    else if (cache.complete_before_) cache.fetch_complete(layer, indices, count);
    else cache.fetch(layer, indices, count);
}

void ExpertCache::fetch_reserve(size_t i, const int32_t* indices, size_t count) {
    if (count > K_) return;
    const auto t = std::chrono::steady_clock::now();
    Layer& layer = layers_.at(i);
    // Lo que este token usa y ya está no puede salir como víctima: la marca del token
    // (after_token la pone al acabar, con clock_ ya avanzado).
    const uint64_t stamp = clock_ + 1;
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_) continue;
        const int32_t slot = layer.slot_of[size_t(expert)];
        if (slot >= 0) layer.last_used[size_t(slot)] = stamp;
    }
    bool changed = false;
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_ || layer.slot_of[size_t(expert)] >= 0) continue;
        swap_in(layer, expert, stamp);
        ++misses_;
        ++uploads_;
        changed = true;
    }
    if (changed) {
        push_map(i);
        ++fetch_calls_;
    }
    fetch_s_ += seconds_since(t);
}

void ExpertCache::fetch_complete(size_t i, const int32_t* indices, size_t count) {
    if (count > K_) return;   // el prefill lee de la RAM y no mueve la caché
    const auto t = std::chrono::steady_clock::now();
    Layer& layer = layers_.at(i);
    const uint64_t stamp = clock_ + 1;
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_) continue;
        const int32_t slot = layer.slot_of[size_t(expert)];
        if (slot >= 0) layer.last_used[size_t(slot)] = stamp;
    }
    bool changed = false;
    for (size_t c = 0; c < count; ++c) {
        const int32_t expert = indices[c];
        if (expert < 0 || uint32_t(expert) >= E_ || layer.slot_of[size_t(expert)] >= 0) continue;
        replace(layer, expert, true);
        layer.last_used[size_t(layer.slot_of[size_t(expert)])] = stamp;
        ++misses_;
        ++uploads_;
        changed = true;
    }
    if (changed) {
        push_map(i);
        ++fetch_calls_;
    }
    fetch_s_ += seconds_since(t);
}

void ExpertCache::fetch(size_t i, const int32_t* indices, size_t count) {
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

void ExpertCache::upload(const Part& p, const uint8_t* from, uint32_t slot) {
    check(cudaMemcpy(p.cache + size_t(slot) * p.stride, from, p.stride, cudaMemcpyDefault),
          "subir un experto a la caché");
}

void ExpertCache::download(const Part& p, uint32_t slot, uint32_t place) {
    check(cudaMemcpy(p.reserve + size_t(place) * p.stride, p.cache + size_t(slot) * p.stride, p.stride,
                     cudaMemcpyDeviceToHost), "bajar un experto a la reserva");
}

}  // namespace helios
