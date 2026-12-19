#include "mlp.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../refine/comprobar.hpp"
#include "../refine/ficheros.hpp"
#include "gptq.hpp"
#include "refinador.hpp"

namespace helios::qwen35_refine {

using refine::check;

namespace {

// La MLP densa (el experto compartido, en un MoE).
void refine_dense(LayerRefiner& r, const RefineTarget& target, uint32_t layer, const Rows& rows,
                  const Matrix& gate, const Matrix& up, const Matrix& down) {
    const uint32_t H = rows.H;
    std::vector<double> gate_q, up_q;
    if (gate.rows || up.rows) r.hessian_of_rows(rows, r.d_hx());
    for (const Matrix* m : {&gate, &up}) {
        if (!m->rows) continue;
        std::vector<uint8_t> bytes = r.load_bytes(*m);
        r.refine(*m, 0, bytes.data(), m == &gate ? &gate_q : &up_q, r.d_hx());
        r.store_bytes(*m, bytes);
    }
    if (!down.rows) return;
    // La entrada de down es silu(gate)·up. De lo refinado si lo está; si gate o up van en otro
    // formato, de sus pesos originales.
    const uint32_t inner = down.cols;
    const auto values = [&](const Matrix& m, const std::vector<double>& refined_values, const char* part) {
        if (m.rows) return refined_values;
        for (const auto& t : target.index.tensors)
            if (t.name == "text.layer" + std::to_string(layer) + ".mlp." + part + ".weight")
                return target.checkpoint.read(t.source, 0, size_t(inner) * H);
        throw std::runtime_error(std::string("falta mlp.") + part);
    };
    r.upload(r.d_wq(), values(gate, gate_q, "gate"));
    r.upload(r.d_w(), values(up, up_q, "up"));
    r.hessian_of_act(rows, r.d_wq(), r.d_w(), inner, false, r.d_h());
    std::vector<uint8_t> bytes = r.load_bytes(down);
    r.refine(down, 0, bytes.data(), nullptr);
    r.store_bytes(down, bytes);
}

// Los expertos, cada uno con sus tokens. Devuelve cuántos no recibieron ninguno.
uint32_t refine_experts(LayerRefiner& r, const RefineTarget& target, const ArchDescriptor& arch, const Rows& all,
                        const std::vector<int32_t>& routes, const Matrix& gate_up, const Matrix& down) {
    // damp de un experto con n tokens para una matriz de `cols` columnas (RefineTarget::expert_damp).
    const auto damp_for = [&](uint32_t cols, size_t n) {
        if (target.expert_damp <= 0) return target.damp;
        return std::clamp(target.expert_damp * double(cols) / double(n), 0.02, target.damp);
    };
    const uint32_t E = arch.moe_experts, K = arch.moe_top_k, EI = gate_up.rows / 2;
    const size_t T = all.count();
    std::vector<std::vector<uint32_t>> rows_of(E);
    for (size_t t = 0; t < T; ++t)
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t e = routes[t * K + k];
            if (e < 0 || uint32_t(e) >= E) throw std::runtime_error("enrutado fuera de rango");
            rows_of[size_t(e)].push_back(uint32_t(t));
        }
    std::vector<uint8_t> gate_up_bytes = r.load_bytes(gate_up);
    std::vector<uint8_t> down_bytes = down.rows ? r.load_bytes(down) : std::vector<uint8_t>();
    uint32_t idle = 0;
    for (uint32_t e = 0; e < E; ++e) {
        if (rows_of[e].empty()) { ++idle; continue; }
        const Rows rows{all.x, all.H, &rows_of[e]};
        r.hessian_of_rows(rows, r.d_h());
        std::vector<double> wq;
        r.refine(gate_up, e, gate_up_bytes.data() + e * gate_up.stride(), down.rows ? &wq : nullptr, nullptr,
                 damp_for(gate_up.cols, rows_of[e].size()));
        if (!down.rows) continue;
        r.upload(r.d_wq(), wq);
        r.hessian_of_act(rows, r.d_wq(), nullptr, EI, true, r.d_h());
        r.refine(down, e, down_bytes.data() + e * down.stride(), nullptr, nullptr, damp_for(down.cols, rows_of[e].size()));
    }
    r.store_bytes(gate_up, gate_up_bytes);
    if (down.rows) r.store_bytes(down, down_bytes);
    return idle;
}

}  // namespace

MlpRefined refine_mlp(Engine& engine, const RefineTarget& target, const ArchDescriptor& arch, uint32_t layer,
                      uint32_t hidden, const Captured& captured) {
    const uint32_t H = hidden;
    const Matrix gate = matrix_named(target.index, layer, "mlp.gate"), up = matrix_named(target.index, layer, "mlp.up");
    const Matrix down = matrix_named(target.index, layer, "mlp.down");
    const Matrix expert_gate_up = matrix_named(target.index, layer, "moe.experts.gate_up");
    const Matrix expert_down = matrix_named(target.index, layer, "moe.experts.down");
    uint32_t max_rows = 1, max_cols = H;
    for (const Matrix* m : {&gate, &up, &down, &expert_gate_up, &expert_down}) {
        max_rows = std::max(max_rows, m->rows); max_cols = std::max(max_cols, m->cols);
    }
    const uint32_t I = std::max({gate.rows, up.rows, down.cols}), EI = expert_gate_up.rows / 2;
    LayerRefiner refiner(engine, target, H, H, std::max({1u, I, 2 * EI}), std::max({1u, I, EI}), max_rows, max_cols);

    const Rows rows{captured.mlp_input, H};
    MlpRefined result;
    if (gate.rows || up.rows || down.rows) refine_dense(refiner, target, layer, rows, gate, up, down);
    if (expert_gate_up.rows)
        result.idle_experts = refine_experts(refiner, target, arch, rows, captured.routes, expert_gate_up, expert_down);
    result.matrices = refiner.refined();
    if (refine::fd_sync(target.fd) != 0) throw std::runtime_error("fsync falló");
    return result;
}

}  // namespace helios::qwen35_refine
