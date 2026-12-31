// src/inference/qsa_state.hpp
// ============================================================================
// Lo que guarda una sesión para el indexador QSA del Qwen4 (kernels/attention/qsa.cu)
// ============================================================================
//
// Por capa de atención, la clave del indexador de cada token tal cual (`qsa_k`, [posición, dim]
// en FP16) y la de cada grupo completo de `ratio` tokens (`qsa_c`, [grupo, dim] en FP32). Para
// todas las capas, las posiciones en tres ejes de cada token (`qsa_pos`: el grupo se rota con la
// de su primer token, que puede ser de un paso anterior), la máscara de grupos elegidos de cada
// fila del paso (`qsa_mask`, la que lee el prefill), la lista de grupos elegidos del decode
// (`qsa_list`, la que lee el flash decode) y las puntuaciones de trabajo de la selección (`qsa_scores`).
//
// Todo va por posición, como la caché K/V: rebobinar es solo mover la posición. Un grupo se
// recalcula cuando se vuelve a escribir su último token, y una fila solo mira grupos que terminan
// en su posición o antes. No hace falta ponerlo a cero.
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

class QsaState {
public:
    // Las filas de la selección que se puntúan a la vez (qsa_scores es [kScoreRows, grupos]).
    static constexpr uint32_t kScoreRows = 64;

    static std::string key_name(const std::string& prefix, uint32_t layer) {
        return prefix + ".layer" + std::to_string(layer) + ".qsa_k";
    }
    static std::string group_name(const std::string& prefix, uint32_t layer) {
        return prefix + ".layer" + std::to_string(layer) + ".qsa_c";
    }
    static std::string positions_name(const std::string& prefix) { return prefix + ".qsa_pos"; }
    static std::string mask_name(const std::string& prefix) { return prefix + ".qsa_mask"; }
    static std::string list_name(const std::string& prefix) { return prefix + ".qsa_list"; }
    static std::string scores_name(const std::string& prefix) { return prefix + ".qsa_scores"; }

    static uint32_t groups(const ArchDescriptor& arch, uint32_t max_seq) { return max_seq / arch.qsa_ratio + 1; }
    // Palabras de una fila de la máscara: los grupos completos y un bit por grupo.
    static uint32_t mask_words(const ArchDescriptor& arch, uint32_t max_seq) {
        return 1 + (groups(arch, max_seq) + 31) / 32;
    }
    // Las claves de una capa por token de contexto: la del token (FP16, `dim` valores) y su parte
    // de la del grupo (FP32, una cada `ratio` tokens), redondeada hacia arriba. Antes era
    // `dim * (2 + 4 / ratio)` con división entera: exacta con ratio 1, 2 o 4, y con 8 contaba
    // cero bytes para las claves de grupo.
    static uint64_t key_bytes_per_token(uint64_t dim, uint64_t ratio) {
        if (ratio == 0) return 0;
        return dim * sizeof(uint16_t) + (dim * sizeof(float) + ratio - 1) / ratio;
    }
    // Lo que añade por token de contexto en las capas de atención de [first, end), para el plan de memoria.
    static uint64_t bytes_per_token(const ArchDescriptor& arch, uint32_t first = 0, uint32_t end = UINT32_MAX) {
        if (!arch.has_qsa()) return 0;
        uint64_t layers = 0;
        for (uint32_t l = first; l < std::min(end, arch.num_layers); ++l) layers += arch.is_linear(l) ? 0 : 1;
        return layers * key_bytes_per_token(arch.qsa_dim, arch.qsa_ratio) + 3 * 4 +
               uint64_t(kScoreRows) * 4 / arch.qsa_ratio;
    }

    // Reserva lo de las capas de atención de [first, end) en el motor activo. `rows`, las filas del
    // paso más largo (las del scratch del grafo).
    void allocate(Engine& engine, const std::string& prefix, const ArchDescriptor& arch, uint32_t max_seq,
                  uint32_t rows, uint32_t first = 0, uint32_t end = UINT32_MAX) {
        release(engine);
        if (!arch.has_qsa()) return;
        end = std::min(end, arch.num_layers);
        bool any = false;
        for (uint32_t l = first; l < end; ++l) {
            if (arch.is_linear(l)) continue;
            add(engine, key_name(prefix, l), {max_seq, arch.qsa_dim}, dtype::FP16());
            add(engine, group_name(prefix, l), {groups(arch, max_seq), arch.qsa_dim}, dtype::FP32());
            any = true;
        }
        if (!any) return;
        add(engine, positions_name(prefix), {max_seq, 3}, dtype::INT32());
        add(engine, mask_name(prefix), {rows, mask_words(arch, max_seq)}, dtype::INT32());
        add(engine, list_name(prefix), {arch.qsa_budget / arch.qsa_ratio + 2}, dtype::INT32());
        add(engine, scores_name(prefix), {kScoreRows, groups(arch, max_seq)}, dtype::FP32());
    }

    void release(Engine& engine) {
        for (const std::string& name : names_) engine.tensors().remove(name);
        names_.clear();
    }

private:
    void add(Engine& engine, const std::string& name, std::vector<uint32_t> shape, DTypeID type) {
        engine.tensors().allocate_and_register(name, shape, type);
        names_.push_back(name);
    }

    std::vector<std::string> names_;
};

}  // namespace helios
