#include "atencion.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "../refine/ficheros.hpp"
#include "refinador.hpp"

namespace helios::qwen35_refine {

uint32_t refine_attention(Engine& engine, const RefineTarget& target, const ArchDescriptor& arch, uint32_t layer,
                          uint32_t hidden, const Captured& captured) {
    if (!captured.attention) throw std::runtime_error("refine_attention pide la captura de la atención");
    const bool linear = arch.is_linear(layer);
    std::vector<Matrix> inputs;
    for (const char* part : linear ? std::vector<const char*>{"lin.qkv", "lin.z"}
                                   : std::vector<const char*>{"attn.q_proj", "attn.k_proj", "attn.v_proj"}) {
        const Matrix m = matrix_named(target.index, layer, part);
        if (m.rows) inputs.push_back(m);
    }
    const Matrix out = matrix_named(target.index, layer, linear ? "lin.out" : "attn.o_proj");

    uint32_t max_rows = 1, max_cols = std::max(hidden, captured.attn_width);
    for (const Matrix& m : inputs) max_rows = std::max(max_rows, m.rows);
    if (out.rows) { max_rows = std::max(max_rows, out.rows); max_cols = std::max(max_cols, out.cols); }
    LayerRefiner refiner(engine, target, hidden, max_cols, 1, 1, max_rows, max_cols);

    if (!inputs.empty()) {
        refiner.hessian_of_rows(Rows{captured.attn_input, hidden}, refiner.d_hx());
        for (const Matrix& m : inputs) refiner.refine_whole(m, refiner.d_hx());
    }
    if (out.rows) {
        if (out.cols != captured.attn_width)
            throw std::runtime_error(out.name + ": no tiene las columnas de lo capturado a su entrada");
        refiner.hessian_of_rows(Rows{captured.attn_output, captured.attn_width}, refiner.d_h());
        refiner.refine_whole(out);
    }
    if (refine::fd_sync(target.fd) != 0) throw std::runtime_error("fsync falló");
    return refiner.refined();
}

}  // namespace helios::qwen35_refine
