// kernels/moe/moe_prefill_host.hpp
// Prefill corto con los expertos que no están en VRAM calculados en la CPU (kernels/moe/moe_prefill_host.cu).
//
// run_moe_experts_reference (moe.cu) pregunta al plan qué expertos se quedan para la CPU, lanza los demás en
// la GPU sin esperar y al final suma lo de la CPU. Quién sabe dónde está cada experto en la RAM es quien
// lleva la caché: lo registra por mapa de capa (set_moe_prefill_host). Apagado si nadie lo registra.
#pragma once

#include "kernels_moe.hpp"

#include <cstdint>
#include <vector>

namespace helios {
namespace kernels {

struct MoePrefillPick {
    int32_t expert = 0;
    const int32_t* tokens = nullptr;    // filas de la entrada de la capa
    const float* weights = nullptr;
    int count = 0;
};

class MoePrefillHost {
public:
    virtual ~MoePrefillHost() = default;
    // Si es > 0, el prefill más largo que se calcula así (HELIOS_PREFILL_CPU_MAX). Si es 0, lo decide cada capa: la
    // CPU solo mientras a cada experto le toquen de media menos de MOE_GEMM_MIN_ROWS tokens (L·K/E). Desde ahí la GPU
    // pasa del GEMV a descomprimir y GEMM, y cada token más le cuesta muy poco. Medido en la 2080 Ti (2026-12-19): la
    // CPU deja de ganar a ~305 tokens con el Qwen4 35B (256 expertos) y a ~140 con el Gemma 26B (128): ~9,5 y ~8,8
    // tokens por experto.
    virtual int max_tokens() const = 0;
    // ¿Sabe calcular estos formatos? Se pregunta por capa: un modelo puede mezclarlos (el Gemma 26B «d52»
    // lleva el `down` en HQ52 en unas capas y en HQ44 en otras).
    virtual bool accepts(MoeWeights gate_up, MoeWeights down) const = 0;
    // sums[t] += Σ peso · experto(inputs[t]) para los expertos de `picks` (todos fuera de VRAM según el mapa).
    virtual void compute(const int32_t* slot_map, const MoePrefillPick* picks, int count, const uint16_t* inputs,
                         int L, int H, int I, int P, MoeWeights gate_up, MoeWeights down, MoeActivation act, float* sums) = 0;
};
void set_moe_prefill_host(const int32_t* slot_map, MoePrefillHost* host);   // nullptr: lo quita
MoePrefillHost* moe_prefill_host(const int32_t* slot_map);

// Lo que una capa deja para la CPU.
struct MoePrefillHostRun {
    MoePrefillHost* host = nullptr;
    const int32_t* slot_map = nullptr;
    std::vector<uint8_t> on_host;       // [E]: este experto lo calcula la CPU
    std::vector<MoePrefillPick> picks;
    std::vector<uint16_t> input;        // [L, H] en FP16
    std::vector<float> sums;            // [L, H]
    MoeWeights gate_up = MoeWeights::FP16, down = MoeWeights::FP16;
};

// Decide qué expertos van a la CPU y baja la entrada de la capa. false si nada va a la CPU.
bool moe_prefill_host_plan(MoePrefillHostRun& run, const MoeExpertCache& cache, const std::vector<int32_t>& slot_of,
                           const std::vector<size_t>& start, const std::vector<int32_t>& tokens,
                           const std::vector<float>& weights, const half* input, int L, int E, int H,
                           MoeWeights gate_up, MoeWeights down);
// Con la GPU ya trabajando en lo suyo: la CPU calcula y su suma se añade a `device_sums` ([L, H], FP32).
void moe_prefill_host_finish(MoePrefillHostRun& run, float* device_sums, int L, int H, int I, int P, MoeActivation act,
                             cudaStream_t stream);

}  // namespace kernels
}  // namespace helios
