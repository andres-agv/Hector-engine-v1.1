// kernels/matmul/hqs_tune.hpp
// Autoajuste de los GEMV cuantizados: el cronómetro de las candidatas, la clave
// por forma y GPU, las decisiones ya tomadas y su fichero (tune.cache). Lo
// comparten los despachos de matmul_hq41_hq51.cu, matmul_hq42_hq52.cu y
// matmul_hqs_v3_hq44_hq8.cu; las decisiones de todos van al mismo fichero.

#pragma once

#include "per_device.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace helios {
namespace kernels {

float benchmark_compact_kernel(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output,
    int K, int N, cudaStream_t stream);
// Igual, pero vaciando la L2 antes de cada lanzamiento (ver hqs_tune.cu).
float benchmark_cold_l2(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream);

// En línea: se consulta en cada GEMV de decode.
// Cada GPU elige su layout: la forma sola no basta para reutilizar una decisión.
inline uint64_t tune_key(int K, int N) {
    return (uint64_t(PerDevice<int>::current_device()) << 58) | (uint64_t(K) << 32) | uint64_t(N);
}

// Decisión por clave (índice de la candidata), una tabla por formato.
extern std::unordered_map<uint64_t, int> s_tune_cache_hq41;
extern std::unordered_map<uint64_t, int> s_tune_cache_hq51;
extern std::unordered_map<uint64_t, int> s_tune_cache_hq42;
extern std::unordered_map<uint64_t, int> s_tune_cache_hq52;
extern std::unordered_map<std::string, std::unordered_map<uint64_t,int>> s_tune_cache_v3;
extern std::unordered_map<uint64_t, int> s_tune_cache_hq44;
// Sidecar tag for hq44: bump the suffix whenever the candidate list changes, so
// decisions recorded for another variant set are ignored and re-timed.
static constexpr const char* HQ44_TUNE_TAG = "hq44.v2";
static constexpr int HQ44_TUNE_VARIANTS = 4;
extern std::unordered_map<uint64_t, int> s_tune_cache_hq8;
static constexpr const char* HQ8_TUNE_TAG = "hq8.v1";
static constexpr int HQ8_TUNE_VARIANTS = 4;

// Carga una vez por GPU las decisiones guardadas; append añade una nueva.
void tune_sidecar_load_once();
void tune_sidecar_append(const char* fmt, int K, int N, int best);

} // namespace kernels
} // namespace helios
