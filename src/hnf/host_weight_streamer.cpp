#include "host_weight_streamer.hpp"

#include <stdexcept>

namespace helios {
namespace {

constexpr size_t kAlign = 256;

void need(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("pesos por fases, ") + what + ": " + cudaGetErrorString(status));
}

}  // namespace

HostWeightStreamer::HostWeightStreamer(Engine& engine, const std::vector<std::string>& prefixes)
    : engine_(engine), compute_(engine.config().stream) {
    const std::vector<std::string> names = engine.tensors().names();
    for (const std::string& prefix : prefixes) {
        Phase phase;
        for (const std::string& name : names) {
            if (name.compare(0, prefix.size(), prefix) != 0) continue;
            const TensorInfo* info = engine.tensors().get(name);
            if (!info || !info->host_mapped || !info->allocation_ptr) continue;
            Tensor t;
            t.name = name;
            t.host = info->allocation_ptr;
            t.original = info->ptr;
            t.bytes = info->size_bytes;
            t.offset = phase.bytes;
            phase.bytes += (t.bytes + kAlign - 1) / kAlign * kAlign;
            host_bytes_ += t.bytes;
            phase.tensors.push_back(std::move(t));
        }
        if (phase.tensors.empty()) throw std::runtime_error("pesos por fases: nada en RAM con el prefijo " + prefix);
        if (phase.bytes > slot_bytes_) slot_bytes_ = phase.bytes;
        phases_.push_back(std::move(phase));
    }
}

HostWeightStreamer::~HostWeightStreamer() {
    if (copy_) cudaStreamSynchronize(copy_);
    if (compute_) cudaStreamSynchronize(compute_);
    for (Slot& slot : slots_) {
        if (slot.ptr) cudaFree(slot.ptr);
        if (slot.ready) cudaEventDestroy(slot.ready);
        if (slot.released) cudaEventDestroy(slot.released);
    }
    if (copy_) cudaStreamDestroy(copy_);
}

void HostWeightStreamer::reserve() {
    if (slots_[0].ptr) return;
    need(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "stream de copia");
    for (Slot& slot : slots_) {
        need(cudaMalloc(&slot.ptr, slot_bytes_), "ranura en la VRAM");
        need(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming), "evento");
        need(cudaEventCreateWithFlags(&slot.released, cudaEventDisableTiming), "evento");
    }
}

int HostWeightStreamer::load(size_t index, int s) {
    Slot& slot = slots_[s];
    // La ranura se reescribe cuando la tarjeta haya acabado con lo que tenía.
    if (slot.used) need(cudaStreamWaitEvent(copy_, slot.released, 0), "esperar la ranura");
    const Phase& phase = phases_[index];
    char* base = static_cast<char*>(slot.ptr);
    for (const Tensor& t : phase.tensors)
        need(cudaMemcpyAsync(base + t.offset, t.host, t.bytes, cudaMemcpyHostToDevice, copy_), "subir pesos");
    need(cudaEventRecord(slot.ready, copy_), "evento");
    slot.phase = long(index);
    copied_ += phase.bytes;
    return s;
}

void HostWeightStreamer::bind(const Phase& phase, void* base, bool to_slot) {
    for (const Tensor& t : phase.tensors) {
        TensorInfo* info = engine_.tensors().get(t.name);
        if (!info) throw std::runtime_error("pesos por fases: desapareció " + t.name);
        info->ptr = to_slot ? static_cast<char*>(base) + t.offset : t.original;
    }
}

void HostWeightStreamer::run(size_t index, const CommandBuffer& commands) {
    if (index >= phases_.size()) throw std::runtime_error("pesos por fases: fase fuera de rango");
    reserve();
    int s = slots_[0].phase == long(index) ? 0 : slots_[1].phase == long(index) ? 1 : -1;
    if (s < 0) s = load(index, slots_[0].phase < 0 || slots_[1].phase >= 0 ? 0 : 1);
    Slot& slot = slots_[s];
    need(cudaStreamWaitEvent(compute_, slot.ready, 0), "esperar los pesos");
    const Phase& phase = phases_[index];
    bind(phase, slot.ptr, true);
    try {
        engine_.execute(commands);
    } catch (...) {
        bind(phase, nullptr, false);
        throw;
    }
    bind(phase, nullptr, false);
    need(cudaEventRecord(slot.released, compute_), "evento");
    slot.used = true;
    // La siguiente fase, a la otra ranura, mientras la tarjeta calcula esta.
    const size_t next = (index + 1) % phases_.size();
    if (next != index && slots_[1 - s].phase != long(next)) load(next, 1 - s);
}

}  // namespace helios
