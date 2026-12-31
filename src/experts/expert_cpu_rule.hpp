// ¿Compensa calcular en la CPU los expertos que no están en VRAM? (HELIOS_EXPERTOS_CPU=auto)
//
// Lo que se compara es el tiempo por token de cada camino para los fallos de la caché de expertos:
//   - subirlos: megas por token entre la velocidad del enlace con la tarjeta, más un fijo por fallo;
//   - la CPU: un coste fijo por capa (el decode espera a la CPU en cada una y los intercambios pasan
//     a después del token) más los megas entre lo que la CPU calcula.
// Los megas por token salen de cuántos expertos caben en VRAM: con un quinto en VRAM falla en torno
// al 19 % de los usos y con un 40 %, el 6 % (Qwen4 35B y Gemma 26B, 2026-12-20). El enlace y la CPU
// se miden al cargar, así que no hay tabla de tarjetas: un portátil con el enlace estrecho o una
// CPU lenta dan otra cuenta. Las constantes salen de una RTX 4070 Ti con PCIe 3.0 y un Ryzen 7 5700X:
//   Gemma 26B con 25 de 128 huecos   unos 180 MiB por token   la CPU gana un 37 %
//   Qwen4 35B (hq3) con 49 de 256     unos 90                  gana un 27 %
//   Qwen4 35B con 89 de 256           unos 48                  empate (+5 %)
//   Qwen4 35B (hq3) con 104 de 256    unos 33                  la CPU pierde un 5 %
// La cuenta acierta el sentido en los cuatro y se queda a menos de 10 puntos de lo que gana.
#pragma once

#include <cstdint>
#include <string>

namespace helios {

struct ExpertCpuCase {
    uint64_t expert_bytes = 0;   // todos los expertos del modelo
    uint32_t layers = 0;         // capas MoE
    uint32_t experts = 0, slots = 0, top_k = 0;
    double link_gib_s = 0.0;     // subida a la tarjeta desde RAM anclada
    double cpu_gib_s = 0.0;      // pesos de experto que calcula la CPU con sus hilos
};

struct ExpertCpuEstimate {
    double mib_per_token = 0.0;  // expertos que faltan en VRAM, por token
    double upload_ms = 0.0, cpu_ms = 0.0;
    bool pays = false;
};

// La cuenta, sin tocar el sistema.
ExpertCpuEstimate estimate_expert_cpu(const ExpertCpuCase& c);

// Las dos medidas (decenas de milisegundos cada una). 0 si no se pudo medir.
double measure_link_gib_s();
double measure_expert_cpu_gib_s(int threads);

std::string describe(const ExpertCpuCase& c, const ExpertCpuEstimate& e);

}  // namespace helios
