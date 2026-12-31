// Vídeo con Wan 2.2 A14B (4 pasos) de principio a fin, desde texto (T2V) o desde una foto y texto (I2V; la foto
// es el primer cuadro y pasa por el codificador del VAE): prompt → UMT5 → los dos DiT
// (Euler de flujo con los sigmas fijos del HNF; sin CFG ni prompt negativo) → VAE → H.264 en MP4.
//
// Memoria: en la VRAM solo hay una pieza a la vez. El codificador se suelta tras el prompt. Los bloques
// de los DiT están siempre en RAM anclada y suben de uno en uno (HostWeightStreamer): cada bloque
// calcula durante cientos de milisegundos y el siguiente sube mientras tanto, así que tener el modelo
// en la VRAM no lo haría más rápido. Si en la RAM caben los dos modelos, se quedan para el siguiente
// vídeo; si no, se leen del disco cuando les toca.
#pragma once

#include "engine.hpp"
#include "hnf_loader.hpp"
#include "host_weight_streamer.hpp"
#include "image_progress.hpp"
#include "vram_budget.hpp"
#include "wan22_dit.hpp"
#include "wan22_lora.hpp"
#include "wan22_photo.hpp"
#include "wan22_text_encoder.hpp"
#include "wan22_vae.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace helios {

struct Wan22Request {
    std::string prompt;
    // Los modelos I2V la piden y los T2V no la admiten (Wan22Pipeline::from_photo).
    Wan22Photo photo;
    // 0: lo del HNF (832×480, 81 cuadros); con foto, la misma área con la proporción de la foto. El tamaño baja a múltiplos de 16 y los cuadros a 4n + 1.
    uint32_t width = 0, height = 0, frames = 0;
    uint64_t seed = 0;
    uint32_t quality = 19;     // del H.264: 0-51, menos es mejor
    std::vector<Wan22LoraSpec> loras;   // se suman a los pesos de este vídeo; el HNF no cambia
    // Opcional, y para cancelar: "photo" (cuadros latentes), si parte de una; "encode"; "load" si hay que leer un DiT del disco; "denoise" (pasos) y
    // "decode" (cuadros). Lanza ImageCancelled.
    ImageProgress progress;
    // Opcional: tras cada bloque del DiT, con los hechos y los de todo el vídeo. false cancela ahí.
    std::function<bool(uint32_t done, uint32_t total)> on_block;
    Wan22Vae::OnFrame on_frame;   // opcional: cada cuadro RGB, según sale del VAE
};

struct Wan22Video {
    uint32_t width = 0, height = 0, frames = 0, fps = 0, steps = 0, prompt_tokens = 0;
    std::vector<uint8_t> mp4;
    double photo_ms = 0, encode_ms = 0, load_ms = 0, steps_ms = 0, decode_ms = 0;
    bool encoder_from_ram = false;   // el codificador fue por capas desde la RAM
    bool both_in_ram = false;        // los dos DiT se quedan en la RAM
    uint64_t spilled_bytes = 0;      // lo que Windows puso en la RAM del sistema por falta de VRAM
};

class Wan22Pipeline {
public:
    void open(Engine& engine, const std::string& path);
    Wan22Video generate(Engine& engine, const Wan22Request& request);
    const ModelConfig& config() const { return config_; }
    // ¿Parte de una foto (I2V)?
    bool from_photo() const { return Wan22Dit::condition_channels(config_) > 0; }
    // Los cuadros de un vídeo son un múltiplo de esto, más uno.
    uint32_t frames_multiple() const { return vae_.scale_temporal(); }

private:
    void encode(Engine& engine, const std::string& prompt, Wan22Video& out);
    // Los canales fijos del DiT en I2V: la máscara y los latentes de la foto.
    std::vector<float> encode_photo(Engine& engine, const Wan22Request& request, uint32_t t, uint32_t h, uint32_t w);
    std::vector<float> denoise(Engine& engine, const Wan22Request& request, const std::vector<float>& condition, uint32_t t, uint32_t h, uint32_t w, Wan22Video& out);
    void decode(Engine& engine, const Wan22Request& request, const std::vector<float>& latents, uint32_t t, uint32_t h, uint32_t w, Wan22Video& out);
    // Deja en la RAM los bloques del modelo `expert` (los dos si caben) y en la VRAM, lo suelto.
    void load_expert(Engine& engine, uint32_t expert, const ImageProgress& progress, Wan22Video& out);
    void load_in_ram(Engine& engine, BlockID block, const std::vector<std::string>& ram_prefixes, const std::vector<std::string>& only);
    void drop(Engine& engine, BlockID block);
    void release_work(Engine& engine);

    HnfLoader loader_;
    ModelConfig config_;
    Wan22TextEncoder encoder_;
    Wan22Dit dit_;
    Wan22LoraSet loras_;   // se quedan en la RAM, como los DiT, mientras se pidan las mismas
    Wan22Vae vae_;
    std::unique_ptr<HostWeightStreamer> streamer_;
    std::string loaded_;   // el modelo cargado ("dit_high."), "*" si están los dos, "" si ninguno
    VramSpillWatch spill_;
};

}  // namespace helios
