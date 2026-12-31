// Hilos para repartir trabajos muy cortos (decenas de µs) muchas veces por token.
//
// Entre trabajo y trabajo esperan girando, porque dormirlos y despertarlos costaría más que el
// propio trabajo; tras unos milisegundos sin nada que hacer se duermen y no gastan CPU.
// Los trabajos no pueden lanzar excepciones.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace helios {

class CpuPool {
public:
    using Job = void (*)(void* context, int task);

    // `threads` cuenta al que llama. 0: un hilo por núcleo rápido, hasta 8.
    // `pin`: en Windows, cada hilo atado a su núcleo rápido. Para leer del disco, no: si justo ese
    // núcleo lo tiene el hilo que espera girando a la tarjeta, la lectura se queda parada.
    // `spin_ms`: cuánto esperan girando antes de dormirse.
    explicit CpuPool(int threads = 0, bool pin = true, int spin_ms = 3);
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    int threads() const { return int(workers_.size()) + 1; }

    // job(context, i) para cada i de [0, tasks); vuelve cuando están todos. Un solo hilo a la vez.
    void run(int tasks, Job job, void* context);

    template <typename F>
    void run(int tasks, F&& f) {
        run(tasks, [](void* context, int task) { (*static_cast<std::remove_reference_t<F>*>(context))(task); }, &f);
    }

private:
    void work();
    void loop(int cpu);

    int spin_ms_ = 3;
    std::vector<std::thread> workers_;
    Job job_ = nullptr;
    void* context_ = nullptr;
    int tasks_ = 0;
    std::atomic<int> next_{0}, busy_{0}, sleepers_{0};
    std::atomic<uint64_t> round_{0};
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::condition_variable wake_;
};

}  // namespace helios
