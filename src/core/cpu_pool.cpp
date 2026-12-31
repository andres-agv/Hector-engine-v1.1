#include "cpu_pool.hpp"

#include <algorithm>
#include <chrono>
#include <immintrin.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

namespace helios {
namespace {

// Un procesador lógico por núcleo físico de los rápidos (en un Intel híbrido, los P). Vacío si el
// sistema no lo dice: entonces no se ata ningún hilo.
std::vector<int> fast_cores() {
    std::vector<int> cores;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<uint8_t> raw(bytes);
    if (!bytes || !GetLogicalProcessorInformationEx(
                      RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(raw.data()), &bytes))
        return cores;
    BYTE best = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (DWORD at = 0; at < bytes;) {
            const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(raw.data() + at);
            at += info->Size;
            const PROCESSOR_RELATIONSHIP& core = info->Processor;
            if (pass == 0) { best = std::max(best, core.EfficiencyClass); continue; }
            if (core.EfficiencyClass != best || core.GroupMask[0].Group != 0) continue;
            unsigned long first = 0;
            if (_BitScanForward64(&first, core.GroupMask[0].Mask)) cores.push_back(int(first));
        }
    }
    std::sort(cores.begin(), cores.end());
#endif
    return cores;
}

void pin_to(int cpu) {
#ifdef _WIN32
    if (cpu >= 0) SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
#else
    (void)cpu;
#endif
}

}  // namespace

CpuPool::CpuPool(int threads, bool pin, int spin_ms) : spin_ms_(spin_ms) {
    const std::vector<int> cores = fast_cores();
    if (threads <= 0) {
        const int physical = cores.empty() ? std::max(1, int(std::thread::hardware_concurrency()) / 2) : int(cores.size());
        threads = std::min(8, physical);
    }
    // El que llama no se ata: es el hilo de quien usa el motor.
    for (int i = 1; i < threads; ++i) {
        const int cpu = pin && size_t(i) < cores.size() ? cores[size_t(i)] : -1;
        workers_.emplace_back([this, cpu] { loop(cpu); });
    }
}

CpuPool::~CpuPool() {
    stop_ = true;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++round_;
    }
    wake_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void CpuPool::run(int tasks, Job job, void* context) {
    if (tasks <= 0) return;
    if (tasks == 1 || workers_.empty()) {
        for (int i = 0; i < tasks; ++i) job(context, i);
        return;
    }
    job_ = job;
    context_ = context;
    tasks_ = tasks;
    next_.store(0, std::memory_order_relaxed);
    busy_.store(int(workers_.size()), std::memory_order_relaxed);
    ++round_;
    if (sleepers_.load()) {
        { std::lock_guard<std::mutex> lock(mutex_); }
        wake_.notify_all();
    }
    work();
    while (busy_.load(std::memory_order_acquire)) _mm_pause();
}

void CpuPool::work() {
    for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < tasks_;) job_(context_, i);
}

void CpuPool::loop(int cpu) {
    pin_to(cpu);
    const auto spin = std::chrono::milliseconds(spin_ms_);
    for (uint64_t seen = 0;;) {
        const auto since = std::chrono::steady_clock::now();
        for (int turns = 0; round_.load(std::memory_order_acquire) == seen; ++turns) {
            _mm_pause();
            if ((turns & 1023) != 1023 || std::chrono::steady_clock::now() - since < spin) continue;
            std::unique_lock<std::mutex> lock(mutex_);
            ++sleepers_;
            wake_.wait(lock, [&] { return round_.load() != seen; });
            --sleepers_;
            break;
        }
        ++seen;
        if (stop_) return;
        work();
        busy_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace helios
