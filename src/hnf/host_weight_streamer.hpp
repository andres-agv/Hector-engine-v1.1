// Pesos que viven en RAM anclada y suben a la VRAM por fases, para un modelo que no cabe entero.
//
// Cada fase es un prefijo de nombres (un bloque de un DiT, una capa de un codificador). Hay dos
// ranuras en la VRAM del tamaño de la fase más grande: mientras la tarjeta calcula con una, una
// copia en otro stream sube la siguiente fase a la otra. Durante el cálculo, los TensorInfo de la
// fase apuntan a la ranura; al acabar vuelven a su sitio en la RAM. El motor resuelve los punteros
// al encolar cada orden, así que basta con cambiarlos entre CommandBuffers.
//
// Los tensores tienen que estar cargados en RAM anclada (HnfLoader::set_host_ram_filter). Si la
// tarjeta calcula más despacio de lo que sube el PCIe (un DiT de imagen: 1,2 s por paso frente a
// 0,2 s de copia en un PCIe 4.0 x8), la copia queda escondida del todo.
#pragma once

#include "engine.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class HostWeightStreamer {
public:
    // Las fases, en el orden en que se ejecutan; tras la última se adelanta la primera.
    HostWeightStreamer(Engine& engine, const std::vector<std::string>& prefixes);
    ~HostWeightStreamer();

    HostWeightStreamer(const HostWeightStreamer&) = delete;
    HostWeightStreamer& operator=(const HostWeightStreamer&) = delete;

    // VRAM que ocupan las dos ranuras.
    uint64_t vram_bytes() const { return 2 * uint64_t(slot_bytes_); }
    // Bytes de pesos de todas las fases (lo que queda en RAM).
    uint64_t host_bytes() const { return host_bytes_; }
    size_t phases() const { return phases_.size(); }

    // Ejecuta `commands` con los pesos de la fase `phase` en la VRAM y adelanta la siguiente.
    void run(size_t phase, const CommandBuffer& commands);
    // Bytes subidos desde que se creó.
    uint64_t copied_bytes() const { return copied_; }

private:
    struct Tensor {
        std::string name;
        const void* host = nullptr;   // de donde se copia
        void* original = nullptr;     // el puntero que tenía en el registro
        size_t bytes = 0, offset = 0;
    };
    struct Phase {
        std::vector<Tensor> tensors;
        size_t bytes = 0;
    };
    struct Slot {
        void* ptr = nullptr;
        cudaEvent_t ready = nullptr, released = nullptr;
        bool used = false;   // `released` se ha grabado alguna vez
        long phase = -1;     // la fase que tiene (o que está subiendo)
    };

    void reserve();
    int load(size_t phase, int slot);
    void bind(const Phase& phase, void* base, bool to_slot);

    Engine& engine_;
    cudaStream_t compute_ = nullptr, copy_ = nullptr;
    std::vector<Phase> phases_;
    size_t slot_bytes_ = 0;
    uint64_t host_bytes_ = 0, copied_ = 0;
    Slot slots_[2];
};

}  // namespace helios
