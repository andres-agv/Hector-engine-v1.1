// src/inkling2/inkling2_vision.hpp
// ============================================================================
// La torre de visión de Inkling 2 (models/inkling2/modeling_inkling2.py de transformers)
// ============================================================================
//
// Convierte una imagen RGB8 en vectores del ancho del modelo de texto, uno por cada token de
// 40×40 píxeles (2×2 parches de 20). Su referencia es tools/inkling2/inkling2_vision_ref.py.
//
// - No redimensiona: la imagen se rellena abajo y a la derecha hasta múltiplos de 40 con -1 (en la
//   escala 0-255, antes de normalizar) y se normaliza con media y desviación 0,5. Solo si pasa del
//   tope de parches se reduce, conservando el aspecto: transformers no tiene tope.
// - Secuencia [CLS, parches]: los parches token a token (por filas) y, dentro de cada token, arriba
//   a la izquierda, arriba a la derecha, abajo a la izquierda y abajo a la derecha. Cada parche es
//   (fila, columna, canal), 1200 valores. Lineal sin sesgo; posición aprendida 32×32 interpolada
//   bilineal (align_corners=False); el CLS lleva su propia posición. LayerNorm previa.
// - 23 capas pre-LN con layer scale: atención no causal con RoPE axial por pares intercalados (la
//   primera mitad de los pares gira con la columna + 1, la segunda con la fila + 1; el CLS no gira) y
//   MLP con GELU exacta. Sin norma final.
// - Sin el CLS, cada token junta sus cuatro parches (4·1024) y el proyector (dos lineales sin sesgo
//   con GELU exacta) los lleva al ancho del texto. Sustituyen a los embebidos ya normalizados en los
//   puestos del marcador de imagen.
//
// Como la torre de Qwen3.5, los pesos (0,6 GB en FP16) se leen del fichero capa a capa a una ventana
// de la tarjeta y la memoria de trabajo se suelta al acabar cada imagen.
#pragma once

#include "gemma4_vision_preprocess.hpp"
#include "hnf_loader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

struct Inkling2VisionConfig {
    uint32_t depth = 0, hidden = 0, heads = 0, intermediate = 0, patch = 0, merge = 0, grid = 0;
    uint32_t projection = 0, out_hidden = 0;
    float eps = 1e-5f, theta = 10000.0f;
    int32_t image_token = -1;
    // Tope de parches por imagen (las puntuaciones de la atención son cabezas × parches² en FP16).
    // HELIOS_VISION_MAX_PARCHES lo cambia.
    uint32_t max_patches = 2304;

    // Lee las propiedades `vision_*` que deja el conversor. Falso si el HNF no trae esta torre.
    bool read(const ModelConfig& config);
    uint32_t token_side() const { return patch * merge; }          // 40 píxeles
    uint32_t patch_values() const { return 3 * patch * patch; }    // 1200
};

// Tokens de imagen: filas × columnas de 40×40 píxeles, por filas.
struct Inkling2ImageGrid {
    uint32_t rows = 0, columns = 0;
    uint32_t tokens() const { return rows * columns; }
};

// Lo que entra en la torre, preparado en la CPU: `values` es [1 + parches, 1200] (la fila 0, la del
// CLS, a cero), `positions` la (fila, columna) de la RoPE de cada puesto (el CLS en (0, 0)) y
// `grid` los tokens. Con la imagen reducida si pasaba del tope.
struct Inkling2VisionInput {
    std::vector<half> values;
    std::vector<int32_t> positions;
    Inkling2ImageGrid grid;
    uint32_t width = 0, height = 0;   // la imagen que entró (reducida o no)
};
bool inkling2_vision_prepare(const Gemma4RgbView& image, const Inkling2VisionConfig& config, Inkling2VisionInput& out,
                             std::string* error = nullptr);

class Inkling2VisionRunner {
public:
    // `loader` tiene que seguir vivo mientras exista el runner.
    Inkling2VisionRunner(const HnfLoader& loader, const Inkling2VisionConfig& config);

    const Inkling2VisionConfig& config() const { return config_; }

    // Pasa la imagen por la torre en la GPU activa y deja en `output` (memoria de esa GPU, con sitio
    // para grid.tokens() × out_hidden FP16; max_patches / 4 tokens como mucho) los vectores.
    bool run(const Gemma4RgbView& image, half* output, Inkling2ImageGrid& grid, cudaStream_t stream,
             std::string* error = nullptr);

    // Solo para comparar con la referencia: la salida de la última imagen, en FP32.
    const std::vector<float>& last_output() const { return last_output_; }
    bool keep_output = false;

private:
    const HnfLoader& loader_;
    Inkling2VisionConfig config_;
    std::vector<float> last_output_;
};

}  // namespace helios
