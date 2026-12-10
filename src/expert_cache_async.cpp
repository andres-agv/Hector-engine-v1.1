// expert_cache_async.cpp
// Subidas de la caché de expertos en segundo plano (expert_cache.hpp, set_async_uploads).
//
// Con la copia completa en RAM, un experto que falta en un token se lee de la RAM en ese token
// y after_token lo sube a la VRAM. Esa subida, síncrona, deja la tarjeta parada: en Inkling 2
// con 64 de 128 huecos son unos 24 expertos por token (~110 MB por un PCIe de 13 GB/s, ~9 ms de
// unos 34). En segundo plano van por un stream aparte mientras la tarjeta calcula el token
// siguiente:
//
//   1. after_token elige las víctimas como siempre y deja en la tarjeta un mapa en el que el que
//      sale y el que entra están en la RAM (es verdad: la copia completa no se toca), así que el
//      token siguiente nunca lee un hueco a medio escribir.
//   2. Las copias salen por upload_stream_ y un evento por capa marca el final.
//   3. Cuando el token siguiente llega a los expertos de esa capa, ready_hook pone en la cola de
//      la GPU la espera a ese evento y la copia del mapa final (staged_maps_). Las capas del
//      principio tienen sus subidas listas antes; las del final, de sobra.
//   4. Lo que no se haya puesto así (una capa que no corrió) lo pone el after_token siguiente.

#include "expert_cache.hpp"
#include "../kernels/kernels.hpp"

#include <algorithm>
#include <cstring>

namespace helios {

bool ExpertCache::set_upload_before(bool on) {
    if (layers_.empty() || reserve_ || mapeo_) return false;
    if (on) stop_async();
    complete_before_ = on;
    for (size_t i = 0; i < layers_.size(); ++i) {
        kernels::set_moe_fetch_hook(maps_ + i * E_, on ? &ExpertCache::fetch_hook : nullptr, on ? this : nullptr);
    }
    return true;
}

bool ExpertCache::set_async_uploads(bool on) {
    if (!on) {
        stop_async();
        return true;
    }
    if (async_) return true;
    if (layers_.empty() || reserve_ || mapeo_ || reserve_before_ || complete_before_) return false;
    engine_.activate();
    check(cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking), "crear el stream de subidas");
    upload_done_.assign(layers_.size(), nullptr);
    for (cudaEvent_t& done : upload_done_) check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "crear un evento de subidas");
    pending_.assign(layers_.size(), 0);
    void* staged = nullptr;
    check(cudaHostAlloc(&staged, layers_.size() * E_ * sizeof(int32_t), cudaHostAllocDefault), "anclar los mapas de la caché");
    staged_maps_ = static_cast<int32_t*>(staged);
    for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_ready_hook(maps_ + i * E_, &ExpertCache::ready_hook, this);
    async_ = true;
    return true;
}

void ExpertCache::stop_async() {
    if (!async_) return;
    engine_.activate();
    settle_uploads();
    for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_ready_hook(maps_ + i * E_, nullptr, nullptr);
    for (cudaEvent_t done : upload_done_) cudaEventDestroy(done);
    upload_done_.clear();
    pending_.clear();
    cudaStreamDestroy(upload_stream_);
    upload_stream_ = nullptr;
    cudaFreeHost(staged_maps_);
    staged_maps_ = nullptr;
    async_ = false;
}

void ExpertCache::ready_hook(void* owner, const int32_t* slot_map, cudaStream_t stream) {
    ExpertCache& cache = *static_cast<ExpertCache*>(owner);
    const size_t i = size_t(slot_map - cache.maps_) / cache.E_;
    if (!cache.pending_[i]) return;
    check(cudaStreamWaitEvent(stream, cache.upload_done_[i], 0), "esperar a las subidas de la capa");
    check(cudaMemcpyAsync(cache.maps_ + i * cache.E_, cache.staged_maps_ + i * cache.E_, cache.E_ * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream), "poner el mapa de la capa");
    cache.pending_[i] = 0;
}

// Con el token ya terminado (lo que ready_hook puso en la cola ya corrió): las capas que no
// llegaron a poner su mapa lo ponen ahora, tras esperar a sus subidas.
void ExpertCache::settle_uploads() {
    for (size_t i = 0; i < pending_.size(); ++i) {
        if (!pending_[i]) continue;
        check(cudaEventSynchronize(upload_done_[i]), "esperar a las subidas de la capa");
        push_map(i);
        pending_[i] = 0;
    }
}

// Las víctimas ya están elegidas y `slot_of` es el estado final; `incoming`, los que suben. Si en
// un token se eligen más expertos de los que caben (varias pasadas por la capa y pocos huecos), uno
// recién elegido puede salir otra vez como víctima en el mismo token: ese ya no sube.
void ExpertCache::start_uploads(size_t i, const std::vector<int32_t>& incoming) {
    Layer& layer = layers_[i];
    int32_t* staged = staged_maps_ + i * E_;
    std::memcpy(staged, layer.slot_of.data(), E_ * sizeof(int32_t));
    // Mientras suben, para la tarjeta siguen en la RAM. Este mapa entra ya, con la tarjeta parada.
    std::vector<int32_t> meanwhile = layer.slot_of;
    for (int32_t expert : incoming) meanwhile[size_t(expert)] = -1 - expert;
    check(cudaMemcpy(maps_ + i * E_, meanwhile.data(), E_ * sizeof(int32_t), cudaMemcpyHostToDevice),
          "actualizar el mapa de la caché");
    for (int32_t expert : incoming) {
        if (layer.slot_of[size_t(expert)] < 0) continue;
        const uint32_t slot = uint32_t(layer.slot_of[size_t(expert)]);
        for (const Part* p : {&layer.gate_up, &layer.down}) {
            check(cudaMemcpyAsync(p->cache + size_t(slot) * p->stride, p->all + size_t(expert) * p->stride, p->stride,
                                  cudaMemcpyHostToDevice, upload_stream_), "subir un experto a la caché");
        }
    }
    check(cudaEventRecord(upload_done_[i], upload_stream_), "marcar las subidas de la capa");
    pending_[i] = 1;
}

}  // namespace helios
