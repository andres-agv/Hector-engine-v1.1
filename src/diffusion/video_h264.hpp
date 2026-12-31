// H.264 con el codificador de la tarjeta (NVENC) y el MP4 que lo envuelve.
//
// NVENC viene con el driver: aquí solo se usa su cabecera (third_party/nvEncodeAPI.h, licencia MIT)
// y la biblioteca se abre al ejecutar. Lo tienen todas las RTX; las tarjetas de centro de datos sin
// él dan un error claro al crear el codificador.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace helios {

// Una pista H.264 de cuadros a ritmo fijo, sin cuadros B (el orden de codificación es el de imagen).
struct H264Track {
    uint32_t width = 0, height = 0, fps = 0;
    std::vector<uint8_t> sps, pps;                 // sin código de inicio
    std::vector<std::vector<uint8_t>> samples;     // NAL con su longitud delante (4 bytes)
    std::vector<bool> keyframe;
};

class H264Encoder {
public:
    // En la tarjeta del contexto CUDA actual. `quality`: 0-51, menos es mejor (como el CRF de x264).
    H264Encoder(uint32_t width, uint32_t height, uint32_t fps, uint32_t quality = 19);
    ~H264Encoder();
    H264Encoder(const H264Encoder&) = delete;
    H264Encoder& operator=(const H264Encoder&) = delete;

    // Un cuadro RGB de 8 bits, fila a fila.
    void add(const std::vector<uint8_t>& rgb);
    // Cierra la pista. Después no se puede añadir nada.
    H264Track finish();

private:
    struct State;
    std::unique_ptr<State> state_;
};

// RGB → NV12 BT.709 de rango limitado: `luma` con `pitch` bytes por fila y el croma detrás de `rows`
// filas. width y height, pares.
void rgb_to_nv12(const uint8_t* rgb, uint32_t width, uint32_t height, uint8_t* luma, uint32_t pitch, uint32_t rows);

// El MP4 entero, con el índice delante para poder reproducirlo mientras se descarga.
std::vector<uint8_t> mux_mp4(const H264Track& track);

}  // namespace helios
