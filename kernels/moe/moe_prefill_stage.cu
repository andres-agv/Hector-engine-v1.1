// kernels/moe/moe_prefill_stage.cu
// Los expertos que el prefill no tiene en VRAM, subidos a un búfer de la tarjeta (moe_prefill_stage.hpp).

#include "moe_prefill_stage.hpp"
#include "per_device.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace helios {
namespace kernels {

namespace {

void check(cudaError_t error, const char* where) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("MoE prefill ") + where + ": " + cudaGetErrorString(error));
    }
}

std::mutex& stage_mutex() { static std::mutex m; return m; }
std::unordered_set<const int32_t*>& stage_maps() { static std::unordered_set<const int32_t*> s; return s; }

// El stream de subida y los eventos de cada sitio, una vez por tarjeta: se crean con el primer prefill y
// duran lo que el proceso (los prefill de una tarjeta van de uno en uno).
struct StageDevice {
    cudaStream_t up = nullptr;
    cudaEvent_t arrived[MoePrefillStage::kSlots] = {};
    cudaEvent_t computed[MoePrefillStage::kSlots] = {};
    bool ready = false;
};
PerDevice<StageDevice> stage_devices;

StageDevice& stage_device() {
    StageDevice& d = stage_devices.current();
    if (d.ready) return d;
    check(cudaStreamCreateWithFlags(&d.up, cudaStreamNonBlocking), "crear el stream de subida");
    for (size_t s = 0; s < MoePrefillStage::kSlots; ++s) {
        check(cudaEventCreateWithFlags(&d.arrived[s], cudaEventDisableTiming), "crear un evento");
        check(cudaEventCreateWithFlags(&d.computed[s], cudaEventDisableTiming), "crear un evento");
    }
    d.ready = true;
    return d;
}

bool stage_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("HELIOS_PREFILL_SUBIDA");
        return !(v && *v == '0');
    }();
    return on;
}

size_t round_up(size_t bytes) { return (bytes + 255) & ~size_t(255); }

}  // namespace

void set_moe_prefill_stage(const int32_t* slot_map, bool pinned) {
    std::lock_guard<std::mutex> lock(stage_mutex());
    if (pinned) stage_maps().insert(slot_map);
    else stage_maps().erase(slot_map);
}

bool moe_prefill_stage_registered(const int32_t* slot_map) {
    std::lock_guard<std::mutex> lock(stage_mutex());
    return stage_maps().count(slot_map) != 0;
}

MoePrefillStage::MoePrefillStage(const MoeExpertCache* cache, const std::vector<int32_t>& slot_of,
                                 const std::vector<size_t>& start, const std::vector<uint8_t>* skip, const void* gate_up,
                                 MoeWeights gate_up_format, size_t gate_up_stride, const void* down,
                                 MoeWeights down_format, size_t down_stride, cudaStream_t stream)
    : stream_(stream), gate_up_(static_cast<const uint8_t*>(gate_up)), down_(static_cast<const uint8_t*>(down)),
      gate_up_bytes_(gate_up_stride * (gate_up_format == MoeWeights::FP16 ? sizeof(half) : 1)),
      down_bytes_(down_stride * (down_format == MoeWeights::FP16 ? sizeof(half) : 1)) {
    if (!cache || !stage_enabled() || !moe_prefill_stage_registered(cache->slot_map)) return;
    for (size_t e = 0; e < slot_of.size(); ++e) {
        if (start[e + 1] == start[e] || slot_of[e] >= 0 || (skip && (*skip)[e])) continue;
        experts_.push_back(int32_t(e));
        places_.push_back(size_t(-1 - slot_of[e]));
    }
    if (experts_.empty()) return;
    gate_up_room_ = round_up(gate_up_bytes_);
    slot_bytes_ = gate_up_room_ + round_up(down_bytes_);
    slots_ = experts_.size() < kSlots ? experts_.size() : kSlots;
    // Sin sitio para el búfer (unos 30 MiB con expertos de 2 MiB) se lee de la RAM como antes.
    if (cudaMallocAsync(&buffer_, slots_ * slot_bytes_, stream_) != cudaSuccess) {
        (void)cudaGetLastError();
        buffer_ = nullptr;
        experts_.clear();
        return;
    }
    StageDevice& device = stage_device();
    up_ = device.up;
    arrived_ = device.arrived;
    computed_ = device.computed;
}

MoePrefillStage::~MoePrefillStage() {
    // Devuelto en el orden del stream de cálculo: detrás de todo lo que lo lee, y las subidas ya llegaron
    // (cada cálculo espera a la suya).
    if (!buffer_) return;
    // Si la tanda se cortó por un error, quedan subidas que nadie espera: leen la RAM de los expertos y
    // escriben en el búfer, así que acaban antes de soltarlo.
    if (taken_ < issued_) cudaStreamSynchronize(up_);
    cudaFreeAsync(buffer_, stream_);
}

void MoePrefillStage::issue() {
    const size_t slot = issued_ % slots_;
    // El sitio se reutiliza: la subida espera a que su ocupante anterior haya acabado de calcular.
    if (issued_ >= slots_) check(cudaStreamWaitEvent(up_, computed_[slot], 0), "ordenar una subida");
    uint8_t* to = buffer_ + slot * slot_bytes_;
    const size_t place = places_[issued_];
    check(cudaMemcpyAsync(to, gate_up_ + place * gate_up_bytes_, gate_up_bytes_, cudaMemcpyHostToDevice, up_),
          "subir un experto");
    check(cudaMemcpyAsync(to + gate_up_room_, down_ + place * down_bytes_, down_bytes_, cudaMemcpyHostToDevice, up_),
          "subir un experto");
    check(cudaEventRecord(arrived_[slot], up_), "marcar una subida");
    ++issued_;
}

MoePrefillStage::Source MoePrefillStage::take(int expert, const void* gate_up, const void* down, size_t& place) {
    if (taken_ >= experts_.size() || experts_[taken_] != expert) return {gate_up, down};
    if (pending_) throw std::logic_error("MoE prefill: take() sin done()");
    // Por delante van las subidas de los siguientes: la de cada uno solo depende de un cálculo ya encolado.
    while (issued_ < experts_.size() && issued_ < taken_ + slots_) issue();
    const size_t slot = taken_ % slots_;
    check(cudaStreamWaitEvent(stream_, arrived_[slot], 0), "esperar a una subida");
    pending_ = true;
    place = 0;
    return {buffer_ + slot * slot_bytes_, buffer_ + slot * slot_bytes_ + gate_up_room_};
}

void MoePrefillStage::done() {
    if (!pending_) return;
    check(cudaEventRecord(computed_[taken_ % slots_], stream_), "marcar un cálculo");
    ++taken_;
    pending_ = false;
}

}  // namespace kernels
}  // namespace helios
