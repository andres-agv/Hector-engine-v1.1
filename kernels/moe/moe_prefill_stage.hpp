// kernels/moe/moe_prefill_stage.hpp
// Prefill con caché de expertos: los que no están en VRAM pasan por un búfer pequeño de la tarjeta en vez de
// leerse de la RAM desde el kernel (kernels/moe/moe_prefill_stage.cu).
//
// Un kernel que lee RAM anclada cruza el PCIe a unos 4 GB/s; una copia (cudaMemcpyAsync) va varias veces más
// rápido, y por otro stream se solapa con el cálculo del experto anterior. run_moe_experts_reference (moe.cu)
// pide cada experto con take(), lanza sus kernels y avisa con done(). El búfer tiene sitio para kSlots
// expertos: el que sube espera, en la GPU, a que el que ocupaba su sitio haya acabado.
//
// Quien lleva la caché dice, por mapa de capa, si la copia de RAM es memoria anclada (set_moe_prefill_stage).
// Si no lo es (fichero mapeado que la GPU lee por HMM), todo sigue como antes. HELIOS_PREFILL_SUBIDA=0 lo apaga.
#pragma once

#include "kernels_moe.hpp"

#include <cstdint>
#include <vector>

namespace helios {
namespace kernels {

void set_moe_prefill_stage(const int32_t* slot_map, bool pinned);   // false: lo quita
bool moe_prefill_stage_registered(const int32_t* slot_map);

class MoePrefillStage {
public:
    static constexpr size_t kSlots = 16;

    // `skip` (o nullptr): expertos que esta tanda no calcula en la GPU. `gate_up` y `down` son la copia de RAM;
    // sus pasos por experto van en las unidades de su formato (elementos en FP16, bytes en los demás).
    MoePrefillStage(const MoeExpertCache* cache, const std::vector<int32_t>& slot_of, const std::vector<size_t>& start,
                    const std::vector<uint8_t>* skip, const void* gate_up, MoeWeights gate_up_format, size_t gate_up_stride,
                    const void* down, MoeWeights down_format, size_t down_stride, cudaStream_t stream);
    ~MoePrefillStage();
    MoePrefillStage(const MoePrefillStage&) = delete;
    MoePrefillStage& operator=(const MoePrefillStage&) = delete;

    // De dónde lee `expert` sus pesos. Si pasa por el búfer: su sitio en VRAM, con `place` a 0, y `stream`
    // espera a que haya llegado. Si no, lo que se le dio. Los expertos se piden en orden creciente.
    struct Source { const void* gate_up; const void* down; };
    Source take(int expert, const void* gate_up, const void* down, size_t& place);
    // Los kernels del último experto de take() ya están en la cola: su sitio queda libre cuando acaben.
    void done();

private:
    void issue();

    cudaStream_t stream_ = nullptr, up_ = nullptr;
    cudaEvent_t* arrived_ = nullptr;     // [kSlots]: la subida a ese sitio ha acabado
    cudaEvent_t* computed_ = nullptr;    // [kSlots]: quien lo ocupaba ha acabado de calcular
    uint8_t* buffer_ = nullptr;
    const uint8_t* gate_up_ = nullptr;
    const uint8_t* down_ = nullptr;
    size_t gate_up_bytes_ = 0, down_bytes_ = 0, slot_bytes_ = 0, gate_up_room_ = 0;
    size_t slots_ = 0, issued_ = 0, taken_ = 0;
    std::vector<int32_t> experts_;       // los que pasan por el búfer, en orden
    std::vector<size_t> places_;         // su sitio en la copia de RAM
    bool pending_ = false;               // hay un take() sin su done()
};

}  // namespace kernels
}  // namespace helios
