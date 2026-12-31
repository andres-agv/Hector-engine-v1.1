// La torre de visión de Muse Glimmer 1.5 (modeling_muse_glimmer.py de transformers): de una imagen RGB8 a vectores del
// ancho del texto, uno por cada 28×28 píxeles. Su referencia es tools/glimmer/glimmer_vision_ref.py.
//
// - La imagen se lleva a la rejilla de tokens de proporción más parecida, sin pasar de 4.096, con Lanczos.
// - Parches de 14 repetidos en dos cuadros, posición aprendida de 32×32 interpolada, y 50 capas pre-LN. De cada cuatro, tres
//   miran ventanas de 32×32 parches y una lo mira todo. RoPE de dos ejes sobre las cabezas de 96.
// - Los cuatro parches de cada token se juntan y pasan por el adaptador y la proyección. La RMSNorm final la pone quien los
//   mete en el texto.
//
// El residuo va en FP32: la última capa lo lleva a 200.000. Las cabezas se rellenan hasta 128 para usar la atención flash,
// que no guarda las puntuaciones: con 16.384 parches serían 8 GB.
//
// Los pesos (1,66 GB) se leen del fichero capa a capa, y la memoria de trabajo se suelta al acabar cada imagen.
#pragma once

#include "gemma4_vision_preprocess.hpp"
#include "hnf_loader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace helios {

struct GlimmerVisionConfig {
    uint32_t depth = 0, hidden = 0, heads = 0, inner = 0, patch = 0, frames = 0, merge = 0, grid = 0, projection = 0, out_hidden = 0;
    uint32_t max_tokens = 0;   // por imagen; HELIOS_VISION_MAX_PARCHES lo baja
    std::string layer_types;   // 'w' ventanas de grid × grid parches, 'g' todo
    float eps = 0, theta = 0;
    int32_t position_offset = 0;
    int32_t image_token = -1, start_token = -1, end_token = -1;

    // Falso si el HNF no trae esta torre; lanza si la trae y no vale.
    bool read(const ModelConfig& config);
    uint32_t patch_values() const { return frames * 3 * patch * patch; }
    // Lo más que ocupa en la tarjeta mientras mira una imagen.
    uint64_t working_bytes() const;
};

// La imagen lista para la torre, con los parches por filas.
struct GlimmerVisionInput {
    uint32_t rows = 0, columns = 0;   // parches
    std::vector<half> values;         // [parches, patch_values]
};
// Los tokens de alto y ancho a los que se lleva una imagen.
void glimmer_vision_grid(uint32_t width, uint32_t height, const GlimmerVisionConfig& config, uint32_t& rows, uint32_t& columns);
GlimmerVisionInput glimmer_vision_prepare(const Gemma4RgbView& image, const GlimmerVisionConfig& config);

class GlimmerVisionRunner {
public:
    // `loader` tiene que seguir vivo mientras exista.
    GlimmerVisionRunner(const HnfLoader& loader, const GlimmerVisionConfig& config) : loader_(loader), config_(config) {}

    const GlimmerVisionConfig& config() const { return config_; }
    // En la GPU activa. Devuelve [tokens, out_hidden] en la CPU, sin la norma final. Lanza si algo falla.
    std::vector<half> run(const GlimmerVisionInput& input, cudaStream_t stream) const;

    // Para comparar con la referencia: el residuo (-1, el de entrada) con los parches por filas.
    std::function<void(int layer, const std::vector<float>&)> on_layer;

private:
    const HnfLoader& loader_;
    GlimmerVisionConfig config_;
};

}  // namespace helios
