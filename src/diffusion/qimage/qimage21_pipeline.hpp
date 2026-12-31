// Generación de imagen con Qwen-Image-2.1 (hex-image) de principio a fin: prompt → codificador →
// DiT (Euler de flujo con los sigmas fijos del HNF) → VAE → RGB. Es lo que hace QwenImage21Pipeline
// de diffusers para texto a imagen y para editar a partir de fotos de referencia: cada foto pasa
// por la torre de visión (dentro del prompt) y por el codificador del VAE (dentro del prefijo del DiT).
//
// Memoria: los pesos se quedan cargados si caben. Si no, se turnan: el contexto del prompt se copia
// aparte y el codificador se suelta antes de subir el DiT; antes del VAE se sueltan los búferes del
// DiT y, si aún falta, el DiT. Los búferes del DiT se rehacen en cada imagen (su prefijo depende
// del prompt). Si el DiT no cabe ni solo, sus bloques se quedan en RAM anclada y suben a la VRAM
// uno a uno mientras la tarjeta calcula el anterior (HostWeightStreamer).
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "image_progress.hpp"
#include "host_weight_streamer.hpp"
#include "qimage21_dit.hpp"
#include "qimage21_text_encoder.hpp"
#include "qimage21_vae.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace helios {

// Una foto RGB de 8 bits, fila a fila, con su transparencia si la tiene.
struct QImage21Picture {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;
    std::vector<uint8_t> alpha;   // alto × ancho (255 opaco); vacío: la foto es opaca
};

struct QImage21Request {
    std::string prompt;
    // 0: la resolución de salida (1024² de área) con el aspecto de la última referencia, o
    // cuadrada sin referencias; se redondean a múltiplos de 32.
    uint32_t width = 0, height = 0;
    uint64_t seed = 0;
    std::vector<QImage21Picture> references;   // fotos de referencia (editar); vacío: texto a imagen
    ImageProgress progress;                    // opcional: fases, pasos y cancelación
};

struct QImage21Image {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;         // alto × ancho × 3, fila a fila
    std::vector<uint8_t> alpha;       // alto × ancho, 255 opaco: el cuarto canal del VAE
    bool transparent = false;         // el alfa dice algo: más de un píxel de cada mil por debajo de 250
    uint32_t prompt_tokens = 0, steps = 0, reference_tokens = 0;
    double encode_ms = 0, reference_ms = 0, denoise_ms = 0, decode_ms = 0, steps_ms = 0;
    uint32_t loads = 0;
    bool dit_from_ram = false;        // los bloques del DiT subieron desde la RAM en cada paso
    bool encoder_from_ram = false;    // las capas del codificador, igual
    uint64_t spilled_bytes = 0;       // lo que Windows puso en la RAM del sistema por falta de VRAM
    uint32_t vae_tile = 0;            // 0: el VAE de una pasada; si no, trozos de este lado en píxeles
};

class QImage21Pipeline {
public:
    void open(Engine& engine, const std::string& path);
    QImage21Image generate(Engine& engine, const QImage21Request& request);
    // El prompt con la plantilla del HNF: de texto a imagen, o de edición con `images` fotos.
    std::string templated(const std::string& prompt, size_t images = 0) const;
    // El tamaño que da el pipeline a una imagen de este aspecto: el área de la resolución de salida,
    // redondeada a múltiplos de 32 (calculate_dimensions; round de Python, a par).
    static void dimensions(uint32_t resolution, double aspect, uint32_t& width, uint32_t& height);
    // Una referencia al tamaño que le da el pipeline (Lanczos, como Pillow; con alfa, en premultiplicado).
    QImage21Picture prepare_reference(const QImage21Picture& picture) const;
    // Lo que ve la torre de visión: la foto compuesta sobre blanco, como en diffusers (el VAE, en
    // cambio, recibe los cuatro canales).
    static std::vector<uint8_t> over_white(const QImage21Picture& picture);

private:
    void ensure(Engine& engine, BlockID block);
    void drop(Engine& engine, BlockID block);
    void release_dit(Engine& engine);
    void load_dit(Engine& engine, uint64_t work, uint64_t vae_work);
    // Los trozos del VAE (en latentes) más grandes que caben con `droppable` de VRAM propia que
    // se soltaría; el lado entero si cabe de una vez, 0 si ni el trozo más pequeño.
    uint32_t vae_tile(uint32_t height, uint32_t width, uint64_t droppable);
    // Carga `block` con los tensores que empiezan por `prefix` en RAM anclada.
    void load_in_ram(Engine& engine, BlockID block, const std::string& prefix);

    HnfLoader loader_;
    ModelConfig config_;
    QImage21TextEncoder encoder_;
    QImage21Dit dit_;
    QImage21Vae vae_;
    bool vae_ready_ = false;
    uint32_t loads_ = 0;
    bool dit_streamed_ = false;          // el DiT cargado tiene los bloques en RAM
    bool encoder_streamed_ = false;      // el codificador cargado tiene las capas en RAM
    std::unique_ptr<HostWeightStreamer> streamer_, encoder_streamer_;
    std::vector<uint32_t> dit_shape_;   // prefijo, alto y ancho con los que está preparado el DiT
};

}  // namespace helios
