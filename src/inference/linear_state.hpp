// src/inference/linear_state.hpp
// ============================================================================
// El estado de las capas de atención lineal (Gated DeltaNet) de una sesión
// ============================================================================
//
// Las capas lineales de la familia Qwen3.5 no guardan claves y valores: llevan una matriz
// por cabeza y las últimas muestras de la convolución, de tamaño fijo. Aquí vive ese estado
// para una conversación, en un solo bloque de la GPU registrado con los nombres que busca
// el grafo (GraphBuilder::linear_state_name y linear_conv_name).
//
// Una caché se rebobina moviendo la posición; un estado recurrente no se puede deshacer.
// Por eso se guardan copias en RAM. Rebobinar a una posición restaura la copia más cercana
// por debajo, y quien llama vuelve a procesar lo que falte desde ahí. Hay dos clases:
//
//   - anclas: los puntos a los que una sesión vuelve de verdad: el principio de un turno,
//     el final de su prompt, la marca de pensamiento con la que acaba el prompt (ahí se
//     aparta el turno siguiente cuando la plantilla quita el razonamiento ya contestado)
//     y, si la respuesta se corta por longitud, el puesto anterior a su último token (para
//     seguirla volviendo un solo token). Se conservan las de los últimos turnos, más la
//     que se marca con keep(): el final de las instrucciones del principio, que no se
//     desaloja.
//   - de paso: cada tanda de prefill y cada kEvery tokens generados. Acotan cuánto hay que
//     volver a procesar si el turno siguiente se aparta a mitad de una respuesta. Solo se
//     conservan las más recientes, y nunca desalojan a un ancla.
#pragma once

#include "engine.hpp"
#include "graph_builder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace helios {

class LinearState {
public:
    LinearState() = default;
    ~LinearState() { if (data_) cudaFree(data_); }
    LinearState(const LinearState&) = delete;
    LinearState& operator=(const LinearState&) = delete;

    bool active() const { return data_ != nullptr; }
    size_t bytes() const { return bytes_; }
    size_t snapshots() const { return snapshots_.size(); }

    // Reserva y registra el estado de las capas lineales de [first, end), a cero, en la
    // GPU activa. Con el modelo repartido hay uno por motor.
    void allocate(Engine& engine, const std::string& prefix, const ArchDescriptor& arch,
                  uint32_t first = 0, uint32_t end = UINT32_MAX) {
        end = std::min(end, arch.num_layers);
        const size_t state = size_t(arch.lin_value_heads) * arch.lin_key_dim * arch.lin_value_dim;
        const size_t conv = size_t(arch.lin_channels()) * (arch.lin_kernel - 1);
        // Qwen4: la capa con PLE lleva además la convolución dilatada de la PLE y los tokens
        // anteriores para los n-gramas. Rebobinan con el resto.
        const size_t ple_conv = size_t(arch.hc_count) * arch.hc_width * arch.ple_conv_len();
        const size_t ple_history = arch.ple_ngram ? arch.ple_ngram - 1 : 0;
        const bool ple_here = arch.has_ple() && uint32_t(arch.ple_layer) >= first && uint32_t(arch.ple_layer) < end;
        size_t layers = 0;
        for (uint32_t l = first; l < end; ++l) layers += arch.is_linear(l) ? 1 : 0;
        if (layers == 0) return;
        bytes_ = (layers * (state + conv) + (ple_here ? ple_conv + ple_history : 0)) * sizeof(float);
        if (cudaMalloc(&data_, bytes_) != cudaSuccess) {
            data_ = nullptr;
            throw std::runtime_error("no pude reservar el estado de las capas lineales");
        }
        float* at = data_;
        const auto add = [&](const std::string& name, std::vector<uint32_t> shape, size_t count) {
            TensorInfo info;
            info.ptr = at;
            info.shape = std::move(shape);
            info.dtype = dtype::FP32();
            info.size_bytes = count * sizeof(float);
            info.owns_memory = false;
            engine.tensors().register_tensor(name, info);
            names_.push_back(name);
            at += count;
        };
        for (uint32_t l = first; l < end; ++l) {
            if (!arch.is_linear(l)) continue;
            add(GraphBuilder::linear_state_name(prefix, l),
                {arch.lin_value_heads, arch.lin_key_dim, arch.lin_value_dim}, state);
            add(GraphBuilder::linear_conv_name(prefix, l), {arch.lin_channels(), arch.lin_kernel - 1}, conv);
            if (ple_here && int32_t(l) == arch.ple_layer) {
                add(Qwen4GraphBuilder::ple_conv_name(prefix, l), {arch.hc_count * arch.hc_width, arch.ple_conv_len()}, ple_conv);
                add(Qwen4GraphBuilder::ple_history_name(prefix, l), {arch.ple_ngram - 1}, ple_history);
            }
        }
        reset();
    }

    // Un bloque de `bytes` a cero sin vistas propias: quien lo pide registra las suyas (los
    // estados de las convoluciones de Inkling 2). Las copias y el rebobinado, igual que arriba.
    float* allocate_raw(size_t bytes) {
        if (cudaMalloc(&data_, bytes) != cudaSuccess) {
            data_ = nullptr;
            throw std::runtime_error("no pude reservar el estado recurrente");
        }
        bytes_ = bytes;
        reset();
        return data_;
    }

    // Las vistas registradas no deben sobrevivir a la memoria.
    void release(Engine& engine) {
        for (const std::string& name : names_) engine.tensors().remove(name);
        names_.clear();
        snapshots_.clear();
        spare_.clear();
        if (data_) cudaFree(data_);
        data_ = nullptr;
        bytes_ = 0;
    }

    // Sesión vacía: estado a cero y ninguna copia.
    void reset() {
        while (!snapshots_.empty()) drop_back();
        kept_ = 0;
        if (data_ && cudaMemset(data_, 0, bytes_) != cudaSuccess) {
            throw std::runtime_error("no pude poner a cero el estado de las capas lineales");
        }
    }

    // Cada cuántos tokens generados se deja una copia de paso.
    static constexpr uint32_t kEvery = 256;

    // Guarda el estado tal como está, que corresponde a `position` tokens procesados. El
    // llamante ha sincronizado ya el flujo de cómputo.
    void save(uint32_t position, bool anchor) {
        if (!data_) return;
        while (!snapshots_.empty() && snapshots_.back().position >= position) {
            anchor = anchor || (snapshots_.back().position == position && snapshots_.back().anchor);
            drop_back();
        }
        // La más antigua de su clase deja sitio; la que se guarda con keep(), no.
        const auto evictable = [&](const Snapshot& s) {
            return s.anchor == anchor && !(s.anchor && kept_ > 0 && s.position == kept_);
        };
        size_t same = 0;
        for (const Snapshot& s : snapshots_) same += evictable(s) ? 1 : 0;
        if (same >= (anchor ? kMaxAnchors : kMaxPassing)) {
            for (auto it = snapshots_.begin(); it != snapshots_.end(); ++it) {
                if (evictable(*it)) { recycle(std::move(it->bytes)); snapshots_.erase(it); break; }
            }
        }
        Snapshot snapshot{position, anchor, take_buffer()};
        if (cudaMemcpy(snapshot.bytes.get(), data_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error("no pude copiar el estado de las capas lineales");
        }
        snapshots_.push_back(std::move(snapshot));
    }

    // El ancla de `position` no deja sitio a las nuevas: el final de las instrucciones con
    // que empieza la conversación. Hex, cuando el contexto se llena, suelta los turnos más
    // antiguos y deja esas instrucciones; si esta copia se hubiera desalojado, el turno
    // siguiente volvía a leerlo todo desde el principio. Una sola a la vez.
    void keep(uint32_t position) { kept_ = position; }

    // Restaura la copia más reciente con posición <= position y olvida las posteriores.
    // Devuelve la posición restaurada, o nada si no hay ninguna copia que sirva.
    std::optional<uint32_t> restore_at_or_before(uint32_t position) {
        while (!snapshots_.empty() && snapshots_.back().position > position) drop_back();
        if (!data_ || snapshots_.empty()) return std::nullopt;
        const Snapshot& snapshot = snapshots_.back();
        if (cudaMemcpy(data_, snapshot.bytes.get(), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("no pude restaurar el estado de las capas lineales");
        }
        return snapshot.position;
    }

private:
    // Uninitialized on purpose: a zero-filled std::vector<char> cost ~10 ms of CPU per
    // copy of 50 MB (Qwen 3.5 9B), several times per turn, while the GPU waited.
    using Buffer = std::unique_ptr<char[]>;
    struct Snapshot { uint32_t position; bool anchor; Buffer bytes; };

    // Discarded copies keep their memory for the next one: already committed pages.
    Buffer take_buffer() {
        if (spare_.empty()) return Buffer(new char[bytes_]);
        Buffer buffer = std::move(spare_.back());
        spare_.pop_back();
        return buffer;
    }
    void recycle(Buffer buffer) {
        if (buffer && spare_.size() < kMaxSpare) spare_.push_back(std::move(buffer));
    }
    void drop_back() {
        recycle(std::move(snapshots_.back().bytes));
        snapshots_.pop_back();
    }
    // 63 MB cada una en el 35B: 1 GB de RAM como mucho. Más atrás se vuelve a procesar.
    static constexpr size_t kMaxAnchors = 8;
    static constexpr size_t kMaxPassing = 8;
    static constexpr size_t kMaxSpare = 2;

    float* data_ = nullptr;
    size_t bytes_ = 0;
    uint32_t kept_ = 0;   // posición del ancla que no se desaloja; 0, ninguna
    std::vector<std::string> names_;
    std::deque<Snapshot> snapshots_;
    std::vector<Buffer> spare_;
};

}  // namespace helios
