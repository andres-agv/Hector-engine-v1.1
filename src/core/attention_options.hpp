// src/core/attention_options.hpp
// Qué kernels de atención usa un motor. Un solo grupo con un solo juego de valores: lo llevan
// EngineConfig y Model::Config, y sirve igual al texto, a los codificadores de imagen y a las
// herramientas. Hasta el 2026-12-30 cada uno tenía los suyos, encendidos en el modelo y apagados en el
// motor, y lo que no pasaba por Model::load iba por la referencia sin querer.
#pragma once

#include <cstdint>

namespace helios {

struct AttentionOptions {
    bool flash_decode = true;            // decode partido en la secuencia
    // Desde qué posición. El umbral se aplica al empezar el turno: con 1024 los turnos cortos se
    // quedaban con la referencia, que se frena con el contexto (informe de 2026-12-07).
    uint32_t flash_decode_min_seq = 0;
    bool split_decode = true;            // decode de Gemma con 16 cabezas, si el flash no va
    bool flash_prefill = true;           // prefill fusionado (HD128, y HD256/512 de Gemma); el primero que se prueba
    bool gemm_prefill = true;            // prefill con GEMMs de cuBLAS, donde el flash no llega
    bool coalesced_prefill = true;       // prefill de las geometrías Gemma medidas, si no va ninguno de los dos

    // Los kernels de referencia: para comparar con ellos en pruebas y mediciones.
    static AttentionOptions reference() {
        AttentionOptions options;
        options.flash_decode = options.split_decode = false;
        options.flash_prefill = options.gemm_prefill = options.coalesced_prefill = false;
        return options;
    }
};

}  // namespace helios
