// hnf_loader_fuse.cpp
// Fusiones opcionales de pesos al cargar: q/k/v y gate/up en un solo tensor
// (HELIOS_FUSE_QKV, HELIOS_FUSE_GATE_UP).

#include "hnf_loader.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace helios {

// Concatena varios tensores por la dimension de salida en uno solo.
//
// Funciona a nivel de bytes porque los formatos compactos son row-major con los
// bloques a lo largo de K: cada fila de salida ocupa K/256 bloques
// consecutivos, asi que pegar las filas de unos detras de otros da exactamente
// el tensor [sum(N), K] que espera el kernel. Devuelve false sin tocar nada si
// las formas no encajan.
bool HnfLoader::concat_tensors(Engine& engine, BlockState& state,
                               const std::vector<std::string>& partes,
                               const std::string& destino) {
    auto& reg = engine.tensors();
    std::vector<const TensorInfo*> t;
    size_t bytes = 0;
    uint32_t filas = 0;
    for (const auto& n : partes) {
        const TensorInfo* p = reg.get(n);
        if (!p || p->shape.size() != 2 || p->host_mapped || p->file_mapped) return false;
        if (!t.empty() && (p->dtype != t[0]->dtype || p->shape[1] != t[0]->shape[1])) return false;
        t.push_back(p);
        bytes += p->size_bytes;
        filas += p->shape[0];
    }
    if (t.empty()) return false;

    void* fused = nullptr;
    if (cudaMalloc(&fused, bytes) != cudaSuccess) {
        std::cerr << "HnfLoader: sin VRAM para fusionar " << destino
                  << "; se sigue sin fusionar" << std::endl;
        return false;
    }
    uint8_t* dst = static_cast<uint8_t*>(fused);
    for (const auto* p : t) {
        if (cudaMemcpy(dst, p->ptr, p->size_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaFree(fused);
            return false;
        }
        dst += p->size_bytes;
    }

    TensorInfo info;
    info.ptr = fused;
    info.shape = {filas, t[0]->shape[1]};
    info.dtype = t[0]->dtype;
    info.size_bytes = bytes;
    info.owns_memory = true;
    info.allocation_ptr = fused;
    reg.register_tensor(destino, info);
    state.tensor_names.push_back(destino);

    // Los originales ya no los mira nadie: el grafo elige la ruta fusionada en
    // cuanto existe el tensor destino.
    for (const auto& n : partes) {
        reg.remove(n);
        auto& v = state.tensor_names;
        v.erase(std::remove(v.begin(), v.end(), n), v.end());
    }
    return true;
}

// Concatena q/k/v y gate/up de cada capa en tensores fusionados.
//
// El grafo YA sabe usarlo (arch.has_fused_qkv -> un matmul + SPLIT_QKV, que en
// decode es zero-copy). Lo unico que faltaba era producir el tensor.
//
// Se puede concatenar a nivel de bytes porque los formatos compactos son
// row-major con bloques a lo largo de K: cada fila de salida ocupa K/256
// bloques consecutivos, asi que pegar las filas de k y v detras de las de q da
// exactamente el tensor [Nq+Nk+Nv, K] que espera el kernel.
//
// Motivo: k y v son matrices pequenas (N=1024) que no llegan a llenar la GPU y
// se quedan limitadas por ocupacion. Medido en aislamiento sobre HQ4.1:
// 3 matmuls 38,63 us frente a 33,04 us fusionados, un -14,5%.
void HnfLoader::fuse_qkv_weights(Engine& engine, BlockState& state) {
    if (has_gemma4_config()) {
        fuse_gemma4_weights(engine, state);
        return;
    }

    const char* qkv_env = getenv("HELIOS_FUSE_QKV");
    const char* gate_up_env = getenv("HELIOS_FUSE_GATE_UP");
    const bool fuse_qkv = qkv_env && qkv_env[0] == '1';
    // Compatibilidad: antes HELIOS_FUSE_QKV fusionaba tambien gate/up. Un
    // HELIOS_FUSE_GATE_UP explicito permite medir y controlar ambas rutas por
    // separado sin cambiar los comandos de benchmark ya documentados.
    const bool fuse_gate_up = gate_up_env
        ? gate_up_env[0] == '1'
        : fuse_qkv;

    // Con el texto repartido en dos GPUs no se fusiona: el recorrido para en la primera capa
    // que falta, así que la segunda tarjeta (que empieza a mitad) quedaría sin fusionar y la
    // principal fusionada, y el grafo de las dos sale de la misma arquitectura.
    if ((fuse_qkv || fuse_gate_up) && tensor_filter_) {
        std::cerr << "  [FUSE] con el modelo repartido no se fusiona q/k/v ni gate/up" << std::endl;
        return;
    }
    uint32_t qkv_fusionadas = 0;
    uint32_t gate_up_fusionadas = 0;
    for (uint32_t layer = 0;; ++layer) {
        const std::string b = "text.layer" + std::to_string(layer) + ".";
        if (!engine.tensors().exists(b + "attn.q_proj.weight") &&
            !engine.tensors().exists(b + "mlp.gate.weight")) break;

        // El orden importa: SPLIT_QKV espera q|k|v y add_split_half gate|up.
        if (fuse_qkv &&
            concat_tensors(engine, state,
                           {b + "attn.q_proj.weight", b + "attn.k_proj.weight",
                            b + "attn.v_proj.weight"}, b + "attn.qkv_proj.weight")) {
            qkv_fusionadas++;
        }
        if (fuse_gate_up &&
            concat_tensors(engine, state,
                           {b + "mlp.gate.weight", b + "mlp.up.weight"},
                           b + "mlp.gate_up.weight")) {
            gate_up_fusionadas++;
        }
    }
    if (qkv_fusionadas || gate_up_fusionadas) {
        std::cout << "  [FUSE] q/k/v=" << qkv_fusionadas
                  << " capas, gate/up=" << gate_up_fusionadas
                  << " capas" << std::endl;
    }
}


// Gemma 4: el grafo mira por capa si existe el tensor fusionado y, si existe, hace
// un solo GEMV y lee q/k/v (o gate/up) como trozos de su salida.
//
// - Las capas con KV compartido solo proyectan q: no se fusionan, o el GEMV
//   calcularia k y v para nada.
// - attention_k_eq_v (sin v_proj): V sale de la misma proyeccion que K, y hoy el
//   grafo ya la calcula dos veces. Se pega q|k|k, que hace lo mismo en un GEMV;
//   k ocupa dos veces, unos MB por capa global.
// - Se recorren todas las capas del modelo y no se para en el primer hueco: con
//   el texto repartido en dos GPU, el cargador de la segunda empieza a mitad.
void HnfLoader::fuse_gemma4_weights(Engine& engine, BlockState& state) {
    const char* qkv_env = getenv("HELIOS_FUSE_QKV");
    const char* gate_up_env = getenv("HELIOS_FUSE_GATE_UP");
    const bool fuse_qkv = qkv_env && qkv_env[0] == '1';
    const bool fuse_gate_up = gate_up_env ? gate_up_env[0] == '1' : fuse_qkv;
    const Gemma4Config& gemma = gemma4_config();
    const uint32_t layers = static_cast<uint32_t>(gemma.layers.size());
    const uint32_t first_shared = layers - std::min(gemma.num_kv_shared_layers, layers);

    uint32_t qkv_fusionadas = 0, gate_up_fusionadas = 0;
    for (uint32_t layer = 0; layer < layers; ++layer) {
        const std::string b = "text.layer" + std::to_string(layer) + ".";
        if (fuse_qkv && layer < first_shared && engine.tensors().exists(b + "attn.q_proj.weight")) {
            const std::string k = b + "attn.k_proj.weight";
            const std::string v = gemma.layers[layer].k_eq_v() ? k : b + "attn.v_proj.weight";
            if (concat_tensors(engine, state, {b + "attn.q_proj.weight", k, v},
                               b + "attn.qkv_proj.weight")) {
                qkv_fusionadas++;
            }
        }
        if (fuse_gate_up && engine.tensors().exists(b + "mlp.gate.weight") &&
            concat_tensors(engine, state, {b + "mlp.gate.weight", b + "mlp.up.weight"},
                           b + "mlp.gate_up.weight")) {
            gate_up_fusionadas++;
        }
    }
    if (qkv_fusionadas || gate_up_fusionadas) {
        std::cout << "  [FUSE] Gemma 4 q/k/v=" << qkv_fusionadas
                  << " capas, gate/up=" << gate_up_fusionadas << " capas" << std::endl;
    }
}

} // namespace helios
