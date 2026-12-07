// Una capa de Gemma 4 en la GPU 0 y la pasada de la calibración por ella.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_fp16.h>

#include "ficheros.hpp"
#include "gemma4_kv_cache.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"

namespace helios::refine {

constexpr uint32_t PREFILL_CHUNK = 512, MAX_SEQ = 4096;
// Como en gemma4_moe_generate: 1024 elige el camino flash y la posición va en el dispositivo.
constexpr uint32_t CACHE_BUILD_POSITION = 1024;
const char* const HIDDEN = "_s.hidden";

void check(cudaError_t error, const std::string& what);
void check(cublasStatus_t status, const std::string& what);
double seconds_since(std::chrono::steady_clock::time_point start);

EngineConfig engine_config();

// Una sola capa de texto en la GPU 0, o la entrada (embedding) si `input`.
struct LayerDevice {
    Engine engine;
    HnfLoader loader;
    GraphBuilder builder;
    Gemma4KVCache cache;

    LayerDevice(const std::string& path, uint32_t layer, bool input, const ArchDescriptor& arch);
};

// Embedding de todos los tokens de calibración: el estado de entrada de la capa 0, [tokens, H].
std::vector<half> embed_calibration(const std::string& model_path, const ArchDescriptor& arch,
                                    const ModelConfig& config, const Gemma4Config& gemma,
                                    const Calibration& calibration,
                                    std::chrono::steady_clock::time_point start);

// La capa `layer` cargada con los búferes para pasar por ella todos los tokens de
// calibración, uno a uno y con KV como en decode. Los búferes de la GPU los suelta
// quien la usa, en el momento en que dejan de hacer falta.
struct LayerPass {
    LayerDevice device;
    const KVCacheParams cache{"_kv", CACHE_BUILD_POSITION, MAX_SEQ};
    const CommandBuffer commands;
    const Calibration& calibration;
    const uint32_t K, H, P;   // ranuras del enrutado, ancho del estado, columnas físicas de down
    const size_t T;           // tokens de calibración
    half* d_hidden = nullptr;
    const half* d_normed = nullptr;
    const int32_t* d_indices = nullptr;
    // Entrada de down de cada ranura, [K, columnas físicas], tal como la lee el kernel.
    const half* d_slot_hidden = nullptr;
    cudaStream_t stream = nullptr;
    half *d_states_in = nullptr, *d_states_out = nullptr, *d_moe_input = nullptr;
    int32_t* d_routes = nullptr;
    half* d_down_input = nullptr;     // solo con `capture_down`
    int32_t* d_positions = nullptr;
    int32_t* d_cache_pos = nullptr;
    int32_t* d_total_seq = nullptr;
    // Lo capturado en la última pasada con `capture`.
    std::vector<half> moe_input;
    std::vector<int32_t> routes;

    LayerPass(const std::string& model_path, uint32_t layer, const ArchDescriptor& arch,
              const ModelConfig& config, const Gemma4Config& gemma, const Calibration& calibration,
              uint32_t down_physical, bool capture_down);
    // Pasa `hidden` por la capa, capturada en un CUDA Graph. Las entradas y salidas se
    // quedan en la GPU hasta el final de la pasada; con `capture`, también la entrada de
    // los expertos.
    void run(const std::vector<half>& hidden, bool capture, std::vector<half>* out);
};

}  // namespace helios::refine
