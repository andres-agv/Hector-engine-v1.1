// Progreso y cancelación de una imagen, común a los pipelines de imagen (FLUX.2, hex-image).
#pragma once

#include <cstdint>
#include <functional>
#include <stdexcept>

namespace helios {

// Se llama al empezar cada fase ("encode", "denoise", "decode") y tras cada paso del DiT, con
// los pasos hechos y los totales (0 y 1 en las fases sin pasos). Devolver false cancela: el
// pipeline lanza ImageCancelled en ese punto, sin terminar la imagen.
using ImageProgress = std::function<bool(const char* phase, uint32_t done, uint32_t total)>;

struct ImageCancelled : std::runtime_error {
    ImageCancelled() : std::runtime_error("imagen cancelada") {}
};

// Avisa y lanza si piden cancelar. Sin callback no hace nada.
inline void report_progress(const ImageProgress& progress, const char* phase, uint32_t done, uint32_t total) {
    if (progress && !progress(phase, done, total)) throw ImageCancelled();
}

}  // namespace helios
