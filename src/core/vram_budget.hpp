// La VRAM que de verdad queda libre, para los pipelines de imagen que cargan y sueltan piezas.
//
// En Windows cudaMemGetInfo (y el presupuesto de DXGI) solo ven el proceso propio: con 3 GB
// ocupados por otro programa en una tarjeta de 8 siguen diciendo 7 GB libres, cudaMalloc
// reserva de más y WDDM pone lo que no cabe en la RAM del sistema sin dar error. Medido el
// 2026-12-06 en una RTX 5070 Laptop: FLUX.2 pasaba de 10 s a 280 s por imagen y hex-image de 19
// a 600. Aquí se resta la VRAM de los demás procesos (contadores de rendimiento de Windows; en
// Linux cudaMemGetInfo ya la descuenta) y se vigila si algo del proceso cae a la RAM.
#pragma once

#include <cstdint>

namespace helios {

// VRAM libre de la tarjeta actual: la que ve CUDA menos la que ocupan otros procesos.
uint64_t free_vram_bytes();

// VRAM que ocupan otros procesos en la tarjeta actual (0 en Linux o si no se sabe).
uint64_t vram_used_by_other_processes();

// Memoria del sistema que el proceso usa como memoria de la tarjeta (Windows). Lo que crezca
// entre dos lecturas, sin haber anclado RAM a propósito, es lo que WDDM puso fuera de la VRAM.
uint64_t process_shared_gpu_bytes();

// RAM que el proceso aún puede anclar para la tarjeta (en Windows WDDM la limita a la mitad de
// la RAM más o menos; pasado eso cudaHostAlloc falla). 0 si no hay límite o no se sabe.
uint64_t pinned_ram_budget_bytes();

// Vigila un tramo de trabajo: lo que creció la memoria compartida desde que se creó.
class VramSpillWatch {
public:
    VramSpillWatch() : start_(process_shared_gpu_bytes()) {}
    // Lee ahora y guarda el máximo crecimiento visto.
    uint64_t check() {
        const uint64_t now = process_shared_gpu_bytes();
        if (now > start_ && now - start_ > worst_) worst_ = now - start_;
        return worst_;
    }
    uint64_t worst() const { return worst_; }

private:
    uint64_t start_ = 0, worst_ = 0;
};

}  // namespace helios
