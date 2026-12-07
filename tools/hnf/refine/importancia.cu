// --importance: suma de x² por columna de la entrada de cada experto, sin refinar.
#include "capa_trabajo.hpp"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace helios::refine {

void importance_layer(LayerPass& pass, std::vector<half>& hidden, const ExpertTensor& gate_up,
                      const ExpertTensor& down, uint32_t layer,
                      std::chrono::steady_clock::time_point layer_start, const RefineRun& run) {
    const uint32_t E = run.E, K = run.K, H = run.H, I = run.I;
    const uint32_t P = pass.P;
    const size_t T = pass.T;
    const fs::path& output_path = run.output_path;
    const fs::path& work_dir = run.work_dir;
    std::ofstream& log = *run.log;
    std::vector<half> next, down_input(T * K * P);
    pass.run(hidden, true, &next);
    check(cudaMemcpy(down_input.data(), pass.d_down_input, down_input.size() * 2, cudaMemcpyDeviceToHost), "bajar entradas de down");
    cudaFree(pass.d_down_input); cudaFree(pass.d_moe_input); cudaFree(pass.d_routes);
    cudaFree(pass.d_states_in); cudaFree(pass.d_states_out); cudaFree(pass.d_positions);
    // Sumas de x² por experto y columna, en FP64, y tokens de cada experto.
    std::vector<double> sum_gu(size_t(E) * H, 0.0), sum_dn(size_t(E) * I, 0.0);
    std::vector<uint64_t> count(E, 0);
    for (size_t t = 0; t < T; ++t)
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t e = pass.routes[t * K + k];
            if (e < 0 || uint32_t(e) >= E) throw std::runtime_error("enrutado fuera de rango");
            ++count[size_t(e)];
            double* g = sum_gu.data() + size_t(e) * H;
            const half* x = pass.moe_input.data() + t * H;
            for (uint32_t c = 0; c < H; ++c) { const double v = __half2float(x[c]); g[c] += v * v; }
            double* d = sum_dn.data() + size_t(e) * I;
            const half* a = down_input.data() + (t * K + k) * P;
            for (uint32_t c = 0; c < I; ++c) { const double v = __half2float(a[c]); d[c] += v * v; }
        }
    // (S + 64·media de la capa) / (n + 64), rellenado a las columnas físicas.
    constexpr double SMOOTHING = 64.0;
    uint64_t tokens = 0;
    for (uint64_t c : count) tokens += c;
    auto export_kind = [&](const std::vector<double>& sum, uint32_t cols, uint32_t physical, const char* kind) {
        std::vector<double> mean(cols, 0.0);
        for (uint32_t e = 0; e < E; ++e)
            for (uint32_t c = 0; c < cols; ++c) mean[c] += sum[size_t(e) * cols + c];
        for (double& v : mean) v /= double(std::max<uint64_t>(tokens, 1));
        std::vector<float> out(size_t(E) * physical, 0.0f);
        for (uint32_t e = 0; e < E; ++e)
            for (uint32_t c = 0; c < cols; ++c)
                out[size_t(e) * physical + c] = float((sum[size_t(e) * cols + c] + SMOOTHING * mean[c]) / (double(count[e]) + SMOOTHING));
        write_file(output_path / ("layer" + std::to_string(layer) + "." + kind + ".f32"), out);
    };
    export_kind(sum_gu, H, gate_up.physical, "gate_up");
    export_kind(sum_dn, I, down.physical, "down");
    hidden.swap(next);
    write_file(work_dir / ("hidden-after-" + std::to_string(layer) + ".f16"), hidden);
    if (layer > 0) fs::remove(work_dir / ("hidden-after-" + std::to_string(layer - 1) + ".f16"));
    uint32_t sparse = 0;
    for (uint64_t c : count) sparse += c < 64;
    std::ostringstream line;
    line << "capa " << layer << ": importancia de " << E << " expertos, " << sparse << " con menos de 64 tokens, "
         << seconds_since(layer_start) << " s";
    std::cerr << line.str() << std::endl;
    log << line.str() << '\n';
    log.flush();
}

}  // namespace helios::refine
