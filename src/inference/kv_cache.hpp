// src/inference/kv_cache.hpp
// La caché K/V de una conversación, descrita capa a capa: cada una dice sus cabezas, cuántas posiciones
// guarda (menos que el contexto si mira por una ventana: un anillo), su ventana y su formato
// (kv_format.hpp). Una capa puede leer la caché de otra (Gemma 4) o no tener la suya aquí (las lineales, o
// las de la otra GPU). El grafo la encuentra por nombre: "<prefijo>.layerN.k" y ".v", [1, puestos, cabezas,
// head_dim], con el formato en el tipo.
#pragma once

#include "engine.hpp"
#include "kv_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace helios {

struct KvLayer {
    static constexpr uint32_t OWN = std::numeric_limits<uint32_t>::max();

    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t slots = 0;       // posiciones que guarda
    uint32_t window = 0;      // 0: lo ve todo
    KvFormat format = KvFormat::Fp16;
    uint32_t source = OWN;    // la capa anterior cuya caché lee, si no es suya
    bool hosted = true;       // false: esta caché no la lleva

    // Lo que ocupa su K (o su V).
    uint64_t bytes(uint32_t batch = 1) const {
        return uint64_t(batch) * slots * kv_row_bytes(format, kv_heads, head_dim);
    }
    bool same_storage(const KvLayer& o) const {
        return kv_heads == o.kv_heads && head_dim == o.head_dim && slots == o.slots && window == o.window && format == o.format;
    }

    // Las posiciones de una capa con ventana: la ventana y la tanda más larga que se escribe de una vez, que no
    // puede pisarse a sí misma antes de leerse. Con `max_prefill` 0 no hay anillo.
    static uint32_t ring_slots(uint32_t window, uint32_t max_seq_len, uint32_t max_prefill) {
        if (window == 0 || max_prefill == 0) return max_seq_len;
        return uint32_t(std::min<uint64_t>(uint64_t(window) + max_prefill, max_seq_len));
    }
};

class KVCache {
public:
    KVCache() = default;
    ~KVCache() { free(); }
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    KVCache(KVCache&& other) noexcept { swap(other); }
    KVCache& operator=(KVCache&& other) noexcept {
        if (this != &other) {
            free();
            swap(other);
        }
        return *this;
    }

    // `count` capas iguales, sin ventana.
    static std::vector<KvLayer> uniform(uint32_t count, uint32_t kv_heads, uint32_t head_dim, uint32_t slots,
                                        KvFormat format = KvFormat::Fp16) {
        KvLayer layer;
        layer.kv_heads = kv_heads;
        layer.head_dim = head_dim;
        layer.slots = slots;
        layer.format = format;
        return std::vector<KvLayer>(count, layer);
    }

    // K y V de todas las capas, sin reservar nada: con esto se elige la ventana que cabe.
    static uint64_t bytes_required(const std::vector<KvLayer>& layers, uint32_t batch = 1) {
        uint64_t total = 0;
        for (const KvLayer& layer : layers) {
            if (layer.hosted && layer.source == KvLayer::OWN) total += 2 * layer.bytes(batch);
        }
        return total;
    }

    // Con `ring_owner`, las capas con ventana iguales a las suyas no reservan nada: usan los búferes de esa
    // caché. Los turnos van en serie, así que dos sesiones pueden turnarse el sitio: quien presta guarda sus
    // anillos con save_rings, y quien toma prestado guarda los suyos al acabar y los recupera antes de su
    // turno siguiente, o empieza vacío si no tiene copia.
    bool allocate(std::vector<KvLayer> layers, uint32_t max_seq_len, uint32_t batch = 1,
                  const KVCache* ring_owner = nullptr) {
        free();
        if (max_seq_len == 0 || batch == 0) return false;
        layers_ = std::move(layers);
        places_.resize(layers_.size());
        max_seq_len_ = max_seq_len;
        batch_ = batch;
        uint64_t total = 0;
        for (uint32_t i = 0; i < num_layers(); ++i) {
            const KvLayer& layer = layers_[i];
            if (!layer.hosted) continue;
            if (layer.source != KvLayer::OWN) {
                if (layer.source >= i || layers_[layer.source].source != KvLayer::OWN || !layers_[layer.source].hosted ||
                    !layer.same_storage(layers_[layer.source])) {
                    return fail();
                }
                places_[i] = places_[layer.source];
                continue;
            }
            if (!layer.kv_heads || !layer.head_dim || !layer.slots) return fail();
            if (ring_owner && ring_owner->lends(i, layer, batch)) {
                places_[i] = {0, ring_owner->k_data(i), ring_owner->v_data(i)};
                continue;
            }
            places_[i].offset = total;
            total += layer.bytes(batch);
        }
        if (total == 0 || total > std::numeric_limits<size_t>::max() / 2) return fail();
        plane_bytes_ = size_t(total);
        if (cudaMalloc(&k_, plane_bytes_) != cudaSuccess) {
            k_ = nullptr;
            return fail();
        }
        if (cudaMalloc(&v_, plane_bytes_) != cudaSuccess) {
            v_ = nullptr;
            return fail();
        }
        if (cudaMemset(k_, 0, plane_bytes_) != cudaSuccess || cudaMemset(v_, 0, plane_bytes_) != cudaSuccess) return fail();
        return true;
    }

    void free() {
        if (k_) cudaFree(k_);
        if (v_) cudaFree(v_);
        k_ = v_ = nullptr;
        layers_.clear();
        places_.clear();
        plane_bytes_ = 0;
        max_seq_len_ = batch_ = position_ = written_until_ = 0;
    }

    void register_tensors(Engine& engine, const std::string& prefix) {
        if (!is_allocated()) throw std::runtime_error("KVCache: cache is not allocated");
        for (uint32_t i = 0; i < num_layers(); ++i) {
            const KvLayer& layer = layers_[i];
            if (!layer.hosted) continue;
            TensorInfo info;
            info.shape = {batch_, layer.slots, layer.kv_heads, layer.head_dim};
            info.dtype = layer.format == KvFormat::Kv8 ? dtype::KV8() : dtype::FP16();
            info.size_bytes = size_t(layer.bytes(batch_));
            info.owns_memory = false;
            const std::string base = prefix + ".layer" + std::to_string(i);
            info.ptr = k_data(i);
            engine.tensors().register_tensor(base + ".k", info);
            info.ptr = v_data(i);
            engine.tensors().register_tensor(base + ".v", info);
        }
    }
    static void remove_tensors(Engine& engine, const std::string& prefix, uint32_t layer) {
        const std::string base = prefix + ".layer" + std::to_string(layer);
        engine.tensors().remove(base + ".k");
        engine.tensors().remove(base + ".v");
    }

    // La K y la V de una capa; nullptr si esta caché no la lleva.
    uint8_t* k_data(uint32_t layer) const {
        if (!carries(layer)) return nullptr;
        return places_[layer].k ? places_[layer].k : k_ + places_[layer].offset;
    }
    uint8_t* v_data(uint32_t layer) const {
        if (!carries(layer)) return nullptr;
        return places_[layer].v ? places_[layer].v : v_ + places_[layer].offset;
    }

    bool is_allocated() const { return k_ && v_; }
    uint32_t num_layers() const { return uint32_t(layers_.size()); }
    const KvLayer& layer(uint32_t i) const { return layers_.at(i); }
    uint32_t max_batch_size() const { return batch_; }
    uint32_t max_seq_len() const { return max_seq_len_; }
    // Lo reservado aquí: sin los anillos prestados.
    size_t total_bytes() const { return 2 * plane_bytes_; }

    uint32_t position() const { return position_; }
    void reset() { position_ = written_until_ = 0; }
    // Se apunta antes de lanzar el paso: uno que falla puede haber pisado ya parte de las capas.
    void note_write_end(uint32_t end) { written_until_ = std::max(written_until_, std::min(end, max_seq_len_)); }
    void advance(uint32_t tokens = 1) {
        position_ = tokens > max_seq_len_ - position_ ? max_seq_len_ : position_ + tokens;
        note_write_end(position_);
    }
    // Lo escrito más allá de `position` queda como basura que la escritura siguiente pisa, pero no se puede
    // volver si el anillo ya ha pisado la ventana de esa posición (que la incluye a ella).
    bool can_rewind_to(uint32_t position) const {
        if (!is_allocated() || position > position_) return false;
        for (const KvLayer& layer : layers_) {
            if (!layer.window) continue;
            const uint32_t oldest = written_until_ > layer.slots ? written_until_ - layer.slots : 0;
            const uint32_t needed = position >= layer.window ? position - layer.window + 1 : 0;
            if (needed < oldest) return false;
        }
        return true;
    }
    bool rewind_to(uint32_t position) {
        if (!can_rewind_to(position)) return false;
        position_ = position;
        return true;
    }

    bool borrows_rings() const {
        return std::any_of(places_.begin(), places_.end(), [](const Place& p) { return p.k != nullptr; });
    }
    // Copian los anillos a RAM y de vuelta. Las capas sin ventana no se tocan: cada sesión tiene las suyas.
    bool save_rings(std::vector<char>& host) const {
        host.resize(ring_bytes());
        return copy_rings(host.data(), true);
    }
    bool restore_rings(const std::vector<char>& host) {
        return host.size() == ring_bytes() && copy_rings(const_cast<char*>(host.data()), false);
    }

private:
    // Dónde está una capa: a `offset` de lo reservado aquí, o en los búferes de otra caché.
    struct Place {
        uint64_t offset = 0;
        uint8_t* k = nullptr;
        uint8_t* v = nullptr;
    };

    bool carries(uint32_t layer) const { return is_allocated() && layer < num_layers() && layers_[layer].hosted; }
    bool owns_ring(uint32_t i) const { return layers_[i].hosted && layers_[i].window && layers_[i].source == KvLayer::OWN; }
    bool lends(uint32_t i, const KvLayer& wanted, uint32_t batch) const {
        return is_allocated() && i < num_layers() && owns_ring(i) && !places_[i].k && batch == batch_ &&
               layers_[i].same_storage(wanted);
    }
    size_t ring_bytes() const {
        size_t total = 0;
        for (uint32_t i = 0; i < num_layers(); ++i) {
            if (owns_ring(i)) total += 2 * size_t(layers_[i].bytes(batch_));
        }
        return total;
    }
    bool copy_rings(char* host, bool to_host) const {
        for (uint32_t i = 0; i < num_layers(); ++i) {
            if (!owns_ring(i)) continue;
            const size_t bytes = size_t(layers_[i].bytes(batch_));
            for (uint8_t* device : {k_data(i), v_data(i)}) {
                const cudaError_t copied = to_host ? cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost)
                                                   : cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);
                if (copied != cudaSuccess) return false;
                host += bytes;
            }
        }
        return true;
    }

    bool fail() {
        free();
        return false;
    }
    void swap(KVCache& o) noexcept {
        std::swap(layers_, o.layers_);
        std::swap(places_, o.places_);
        std::swap(k_, o.k_);
        std::swap(v_, o.v_);
        std::swap(plane_bytes_, o.plane_bytes_);
        std::swap(max_seq_len_, o.max_seq_len_);
        std::swap(batch_, o.batch_);
        std::swap(position_, o.position_);
        std::swap(written_until_, o.written_until_);
    }

    std::vector<KvLayer> layers_;
    std::vector<Place> places_;
    uint8_t* k_ = nullptr;
    uint8_t* v_ = nullptr;
    size_t plane_bytes_ = 0;
    uint32_t max_seq_len_ = 0, batch_ = 0;
    uint32_t position_ = 0;        // la próxima que se escribe
    uint32_t written_until_ = 0;
};

}  // namespace helios
