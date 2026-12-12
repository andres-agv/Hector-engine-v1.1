// kernels/kernels_moe.hpp
// MoE de Gemma 4 y Qwen: enrutado, expertos y su caché (kernels/moe.cu).

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
namespace kernels {

// Gemma 4 MoE. indices y weights son [L, K]: expertos por probabilidad descendente
// y, si empatan, por id ascendente.
void launch_moe_router_input(const half* hidden, const half* scale, float* output, int L, int H,
                             float eps, float factor, cudaStream_t stream);
void launch_moe_logits(const float* input, const half* weights, float* logits, int L, int E, int H,
                       cudaStream_t stream);
void launch_moe_route(const float* logits, const half* expert_scale, int32_t* indices, float* weights,
                      int L, int E, int K, cudaStream_t stream);
// El enrutador de Gemma 4 y Qwen con un warp por fila (hasta 256 expertos); launch_moe_route lo usa.
void launch_moe_route_softmax(const float* logits, const half* expert_scale, int32_t* indices, float* weights,
                              int rows, int experts, int top_k, cudaStream_t stream);
// Inkling 2 y MiniCPM5: σ(logit) + sesgo (FP32, uno por experto) elige los top_k; los pesos son las σ
// elegidas, normalizadas y por `scale`. indices y weights son [filas, top_k]. Hasta 256 expertos.
void launch_moe_route_sigmoid(const float* logits, const float* bias, int32_t* indices, float* weights, int rows,
                              int experts, int top_k, float scale, cudaStream_t stream);
// Solo para comparar con el oráculo: las probabilidades que moe_route descarta.
void launch_moe_probabilities(const float* logits, float* probabilities, int L, int E, cudaStream_t stream);
// La activación de los expertos: GELU (Gemma), SiLU (Qwen) o la SwiGLU con softcaps de Inkling 2,
// softcap(g, gate_cap) · σ(g) · softcap(u, up_cap). Se construye desde un bool (`silu`) para que
// las llamadas de siempre sigan valiendo.
struct MoeActivation {
    int kind = 0;                        // 0 GELU, 1 SiLU, 2 Inkling
    float gate_cap = 0.0f, up_cap = 0.0f;
    MoeActivation(bool silu = false) : kind(silu ? 1 : 0) {}
    static MoeActivation inkling(float gate_cap, float up_cap) {
        MoeActivation a;
        a.kind = 2;
        a.gate_cap = gate_cap;
        a.up_cap = up_cap;
        return a;
    }
};
// act(gate) * up de una salida [M, 2I] de gate_up. Escribe [M, P]: P >= I son las
// columnas físicas de down, y las que sobran quedan a cero.
void launch_moe_gate_up_mul(const half* gate_up, half* output, int M, int I, int P, cudaStream_t stream,
                            MoeActivation act = {});
// Qwen: la entrada del enrutador es la salida de la norma, solo pasada a FP32.
void launch_moe_widen(const half* input, float* output, size_t count, cudaStream_t stream);
// Qwen3.5 MoE: dense <- experts + sigmoide(gate · input) · dense, token a token.
void launch_moe_add_gated_shared(const half* input, const half* gate, const half* experts, half* dense,
                                 int L, int H, cudaStream_t stream);
// Rellena con ceros cada fila de [M, logical] hasta [M, physical].
void launch_pad_columns_fp16(const half* input, half* output, int M, int logical, int physical,
                             cudaStream_t stream);
// Cómo están guardados gate_up o down, cada uno por su lado (y puede cambiar de una capa
// a otra). HQ44, HQ52 y hq31_g16 van en superbloques de 256 columnas, [E, filas, columnas / 256].
// NVFP4 y MXFP8: los expertos tal como los publica su autor, sin recuantizar (kernels/moe_fp4.cu).
enum class MoeWeights : uint8_t { FP16, HQ44, HQ52, NVFP4, MXFP8, HQ31G16 };
// El factor FP32 de cada experto (NVFP4: amax / denominador del checkpoint), indexado por experto, en
// VRAM; nullptr si el formato no lo lleva.
struct MoeFactors {
    const float* gate_up = nullptr;
    const float* down = nullptr;
};
bool moe_fp4_format(MoeWeights format);
size_t moe_fp4_block_bytes(MoeWeights format);   // bytes por cada 32 pesos de una fila
void launch_gemv_fp4_indexed(const half* input, const int32_t* indices, const void* matrix, MoeWeights format,
                             half* output, size_t expert_stride, int input_stride, int slots, int K, int N,
                             cudaStream_t stream, const int32_t* slot_map, const void* cache, const float* factor);
// [rows, K] a FP16 sin el factor, que es exacto.
void launch_dequant_fp4(const void* matrix, MoeWeights format, half* out, int rows, int K, cudaStream_t stream);
// out[M, N] = input[M, K] · Wᵀ · factor directamente sobre los códigos, para pocos tokens por experto (el
// prefill): lee el experto una vez en vez de descomprimirlo a FP16. M hasta kFp4FewRows.
constexpr int kFp4FewRows = 16;
void launch_matmul_fp4_few(const half* input, const void* matrix, MoeWeights format, half* output, int M, int K, int N,
                           float factor, cudaStream_t stream);
// Caché de expertos, para un MoE cuyos expertos no caben todos en la VRAM. Los tensores de
// expertos de siempre pasan a ser la copia en RAM, lenta de leer desde la tarjeta (la
// completa, o solo la reserva con los que no están en VRAM); `gate_up` y `down` son los
// que hay en VRAM, con los mismos bytes por experto.
// Un experto elegido que no está en la caché se lee de la RAM: sale bien, solo más despacio.
struct MoeExpertCache {
    const int32_t* slot_map = nullptr;   // [E]: hueco de VRAM de cada experto (>= 0) o, si
                                         // no está, su sitio en la copia de RAM (-1 - sitio)
    const void* gate_up = nullptr;       // [huecos, 2I, H]
    const void* down = nullptr;          // [huecos, H, P]
    int32_t* record = nullptr;           // [K], solo decode: el experto de cada puesto, con
                                         // MOE_CACHE_MISS si hubo que leerlo de la RAM
};
constexpr int32_t MOE_CACHE_MISS = 1 << 30;
// Modo mapeo (expert_cache.hpp): los expertos que no están en VRAM no se pueden leer de la
// RAM en cualquier momento, así que, antes de calcular una capa, quien lleva la caché los
// copia a un anillo anclado y apunta el mapa a él. Se registra un enganche por mapa de capa;
// los kernels de expertos lo llaman con el stream ya parado y los índices en la CPU, y al
// volver el mapa ya está en la tarjeta. Mientras haya alguno, el decode no va en CUDA Graph.
using MoeFetchHook = void (*)(void* owner, const int32_t* slot_map, const int32_t* host_indices, size_t count);
void set_moe_fetch_hook(const int32_t* slot_map, MoeFetchHook hook, void* owner);   // hook nullptr: lo quita
bool moe_fetch_registered(const int32_t* slot_map);
bool moe_fetch_any();
// Llama al enganche del mapa, si lo hay; false si no hay.
bool moe_fetch(const int32_t* slot_map, const int32_t* host_indices, size_t count);
// Subidas en segundo plano (expert_cache.hpp, set_async_uploads): antes de calcular los expertos de
// una capa en decode, quien lleva la caché pone en la cola de `stream` lo que falte para que el mapa
// esté al día (esperar a las subidas de esa capa y copiar su mapa nuevo). No para el stream, pero
// tampoco se puede capturar en un CUDA Graph.
using MoeReadyHook = void (*)(void* owner, const int32_t* slot_map, cudaStream_t stream);
void set_moe_ready_hook(const int32_t* slot_map, MoeReadyHook hook, void* owner);   // hook nullptr: lo quita
// Un solo token sin pasar por la CPU, capturable en un CUDA Graph: lee `indices` y
// `weights` al ejecutarse, así que pueden cambiar entre repeticiones del grafo.
void launch_moe_experts_decode(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, MoeWeights gate_up_format,
                               const void* down, MoeWeights down_format,
                               half* gate_up_scratch, half* hidden_scratch, half* rows_scratch, half* output,
                               int K, int H, int I, int P, cudaStream_t stream, MoeActivation act = {},
                               const MoeExpertCache* cache = nullptr, MoeFactors factors = {});
// gate_up es [E, 2I, H] y down [E, H, P]. Sincroniza: no es capturable en un grafo.
void run_moe_experts_reference(const half* input, const int32_t* indices, const float* weights,
                               const void* gate_up, MoeWeights gate_up_format,
                               const void* down, MoeWeights down_format,
                               half* output,
                               int L, int E, int K, int H, int I, int P, cudaStream_t stream, MoeActivation act = {},
                               const MoeExpertCache* cache = nullptr, MoeFactors factors = {});

} // namespace kernels
} // namespace helios
