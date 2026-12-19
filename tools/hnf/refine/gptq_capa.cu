// Refinado GPTQ de los expertos de una capa dentro de la rejilla que ya trae el HNF.
#include "capa_trabajo.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "gptq.hpp"

namespace helios::refine {

namespace {

// La misma gelu de tanh que la referencia de NumPy, con sus constantes FP32.
double gelu(double x) {
    const double c = double(0.79788456f), k = double(0.044715f);
    return 0.5 * x * (1.0 + std::tanh(c * (x + k * x * x * x)));
}

// H = XᵀX en el triángulo superior (orden de columnas) de una X de host [n, cols].
void hessian(cublasHandle_t blas, const std::vector<double>& x, size_t n, int cols, double* d_x, double* d_h) {
    check(cudaMemcpy(d_x, x.data(), n * cols * sizeof(double), cudaMemcpyHostToDevice), "subir X");
    check(cudaMemset(d_h, 0, size_t(cols) * cols * sizeof(double)), "H a cero");
    const double one = 1.0, zero = 0.0;
    // X de host fila a fila es Xᵀ en orden de columnas [cols, n]: H = Xᵀ·X = (Xᵀ)(Xᵀ)ᵀ.
    check(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, cols, int(n), &one, d_x, cols, &zero, d_h, cols), "syrk");
}

}  // namespace

void refine_layer(LayerPass& pass, std::vector<half>& hidden, const ExpertTensor& gate_up,
                  const ExpertTensor& down, uint32_t layer,
                  std::chrono::steady_clock::time_point layer_start, const RefineRun& run) {
    const uint32_t E = run.E, K = run.K, H = run.H, I = run.I;
    const fs::path& work_dir = run.work_dir;
    std::ofstream& log = *run.log;
    // El damp de un experto: con --damp-expertos, proporcional a columnas / tokens y acotado.
    auto damp_for = [&](uint32_t cols, size_t n) {
        if (run.expert_damp <= 0.0 || n == 0) return run.damp;
        return std::clamp(run.expert_damp * double(cols) / double(n), 0.02, run.damp);
    };
    const int fd = run.fd;
    const Calibration& calibration = pass.calibration;
    Engine& engine = pass.device.engine;
    pass.run(hidden, true, nullptr);
    const double capture_seconds = seconds_since(layer_start);

    // Tokens de cada experto.
    std::vector<std::vector<uint32_t>> rows_of(E);
    for (size_t t = 0; t < calibration.tokens; ++t)
        for (uint32_t k = 0; k < K; ++k) {
            const int32_t e = pass.routes[t * K + k];
            if (e < 0 || uint32_t(e) >= E) throw std::runtime_error("enrutado fuera de rango");
            rows_of[size_t(e)].push_back(uint32_t(t));
        }
    size_t max_rows_routed = 0;
    for (const auto& r : rows_of) max_rows_routed = std::max(max_rows_routed, r.size());

    // Bytes actuales de los expertos: la rejilla de la que parte GPTQ.
    std::vector<uint8_t> gate_up_bytes(gate_up.size), down_bytes(down.size);
    pread_all(fd, gate_up_bytes.data(), gate_up.size, gate_up.offset);
    if (!down.frozen) pread_all(fd, down_bytes.data(), down.size, down.offset);
    {
        // El motor guarda los expertos con los mismos bytes que el fichero.
        std::vector<uint8_t> probe(gate_up.stride());
        const std::string name = "text.layer" + std::to_string(layer) + ".moe.experts.gate_up.weight";
        check(cudaMemcpy(probe.data(), engine.tensors().at(name).ptr, probe.size(), cudaMemcpyDeviceToHost), "comprobar layout");
        if (std::memcmp(probe.data(), gate_up_bytes.data(), probe.size()) != 0)
            throw std::runtime_error("el layout de los expertos en el motor no es el del fichero");
    }

    gptq::Quantizer quantizer(int(std::max(gate_up.rows, down.rows)), int(H));
    double *d_x = nullptr, *d_h = nullptr, *d_w = nullptr, *d_g = nullptr, *d_wq = nullptr;
    float *d_a = nullptr, *d_m = nullptr;
    uint8_t* d_codes = nullptr;
    const size_t matrix = size_t(gate_up.rows) * gate_up.logical;
    check(cudaMalloc(&d_x, std::max<size_t>(max_rows_routed, 1) * H * sizeof(double)), "X");
    check(cudaMalloc(&d_h, size_t(H) * H * sizeof(double)), "H");
    check(cudaMalloc(&d_w, matrix * sizeof(double)), "W");
    check(cudaMalloc(&d_wq, matrix * sizeof(double)), "Wq");
    check(cudaMalloc(&d_g, std::max<size_t>(max_rows_routed, 1) * gate_up.rows * sizeof(double)), "G");
    check(cudaMalloc(&d_a, matrix * sizeof(float)), "a");
    check(cudaMalloc(&d_m, matrix * sizeof(float)), "m");
    check(cudaMalloc(&d_codes, matrix), "códigos");

    // Lo que cada experto necesita del host: sus tokens en FP64, los pesos originales y
    // las dos rejillas. Se prepara en hilos varios expertos por delante de la GPU. Solo
    // lee cabeceras de bloques, que GPTQ no toca, mientras la GPU escribe códigos de otro.
    const size_t down_matrix = size_t(down.rows) * down.logical;
    struct Prepared {
        std::vector<double> x, w, wd;
        std::vector<float> a, m, da, dm;
    };
    auto prepare = [&](uint32_t e) {
        Prepared p;
        const auto& rows = rows_of[e];
        p.x.resize(rows.size() * H);
        for (size_t r = 0; r < rows.size(); ++r)
            for (uint32_t c = 0; c < H; ++c) p.x[r * H + c] = __half2float(pass.moe_input[size_t(rows[r]) * H + c]);
        p.a.resize(matrix); p.m.resize(matrix);
        gptq::hq44_grid(gate_up_bytes.data() + e * gate_up.stride(), int(gate_up.rows), int(gate_up.physical), p.a.data(), p.m.data());
        p.w = read_original(gate_up, e);
        if (down.frozen) return p;
        std::vector<float> pa(size_t(down.rows) * down.physical), pm(pa.size());
        gptq::hq44_grid(down_bytes.data() + e * down.stride(), int(down.rows), int(down.physical), pa.data(), pm.data());
        p.da.resize(down_matrix); p.dm.resize(down_matrix);
        for (uint32_t r = 0; r < down.rows; ++r)
            for (uint32_t c = 0; c < down.logical; ++c) {
                p.da[size_t(r) * down.logical + c] = pa[size_t(r) * down.physical + c];
                p.dm[size_t(r) * down.logical + c] = pm[size_t(r) * down.physical + c];
            }
        p.wd = read_original(down, e);
        return p;
    };
    std::vector<uint32_t> busy;
    for (uint32_t e = 0; e < E; ++e) if (!rows_of[e].empty()) busy.push_back(e);
    constexpr size_t AHEAD = 4;
    std::deque<std::future<Prepared>> ready;
    size_t launched = 0;
    auto launch = [&]() { if (launched < busy.size()) { const uint32_t e = busy[launched++]; ready.push_back(std::async(std::launch::async, prepare, e)); } };
    for (size_t i = 0; i < AHEAD; ++i) launch();
    const unsigned workers = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    auto parallel_rows = [&](size_t count, auto body) {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < workers; ++t)
            pool.emplace_back([&, t] { for (size_t r = t; r < count; r += workers) body(r); });
        for (auto& thread : pool) thread.join();
    };

    uint64_t refined = 0;
    const uint64_t untouched = E - busy.size();
    for (const uint32_t e : busy) {
        Prepared p = ready.front().get();
        ready.pop_front();
        launch();
        const size_t n = rows_of[e].size();
        std::vector<double>& x = p.x;
        std::vector<float>& a = p.a;
        std::vector<float>& m = p.m;

        // gate/up.
        uint8_t* blocks = gate_up_bytes.data() + e * gate_up.stride();
        const std::vector<double>& w = p.w;
        hessian(quantizer.cublas(), x, n, int(H), d_x, d_h);
        check(cudaMemcpy(d_w, w.data(), matrix * 8, cudaMemcpyHostToDevice), "subir W");
        check(cudaMemcpy(d_a, a.data(), matrix * 4, cudaMemcpyHostToDevice), "subir a");
        check(cudaMemcpy(d_m, m.data(), matrix * 4, cudaMemcpyHostToDevice), "subir m");
        quantizer.run_device(d_w, d_h, d_a, d_m, int(gate_up.rows), int(H), damp_for(H, n), d_codes, 15, nullptr, run.act_order);
        std::vector<uint8_t> codes(matrix);
        check(cudaMemcpy(codes.data(), d_codes, matrix, cudaMemcpyDeviceToHost), "bajar códigos");
        gptq::hq44_set_codes(blocks, codes.data(), int(gate_up.rows), int(gate_up.physical), int(gate_up.logical));
        if (down.frozen) { ++refined; continue; }

        // Activaciones de down con el gate/up refinado, como la referencia: valores FP32.
        std::vector<double> wq(matrix);
        parallel_rows(gate_up.rows, [&](size_t r) {
            for (size_t i = r * H; i < (r + 1) * H; ++i) wq[i] = double(a[i] * float(codes[i]) - m[i]);
        });
        check(cudaMemcpy(d_wq, wq.data(), matrix * 8, cudaMemcpyHostToDevice), "subir Wq");
        {
            // G[n, rows] = X · Wqᵀ; en orden de columnas, Gᵀ[rows, n] = Wq'·X' con Wq' = Wq en columnas.
            const double one = 1.0, zero = 0.0;
            check(cublasDgemm(quantizer.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, int(gate_up.rows), int(n), int(H), &one,
                              d_wq, int(H), d_x, int(H), &zero, d_g, int(gate_up.rows)), "G");
        }
        std::vector<double> g(n * gate_up.rows), act(n * I);
        check(cudaMemcpy(g.data(), d_g, g.size() * 8, cudaMemcpyDeviceToHost), "bajar G");
        parallel_rows(n, [&](size_t r) {
            for (uint32_t j = 0; j < I; ++j)
                act[r * I + j] = gelu(g[r * gate_up.rows + j]) * g[r * gate_up.rows + I + j];
        });

        // down.
        uint8_t* down_blocks = down_bytes.data() + e * down.stride();
        const std::vector<float>& da = p.da;
        const std::vector<float>& dm = p.dm;
        const std::vector<double>& wd = p.wd;
        hessian(quantizer.cublas(), act, n, int(I), d_x, d_h);
        check(cudaMemcpy(d_w, wd.data(), down_matrix * 8, cudaMemcpyHostToDevice), "subir W down");
        check(cudaMemcpy(d_a, da.data(), down_matrix * 4, cudaMemcpyHostToDevice), "subir a down");
        check(cudaMemcpy(d_m, dm.data(), down_matrix * 4, cudaMemcpyHostToDevice), "subir m down");
        quantizer.run_device(d_w, d_h, d_a, d_m, int(down.rows), int(I), damp_for(I, n), d_codes, 15, nullptr, run.act_order);
        std::vector<uint8_t> down_codes(down_matrix);
        check(cudaMemcpy(down_codes.data(), d_codes, down_matrix, cudaMemcpyDeviceToHost), "bajar códigos down");
        gptq::hq44_set_codes(down_blocks, down_codes.data(), int(down.rows), int(down.physical), int(down.logical));
        ++refined;
    }
    cudaFree(d_x); cudaFree(d_h); cudaFree(d_w); cudaFree(d_wq); cudaFree(d_g);
    cudaFree(d_a); cudaFree(d_m); cudaFree(d_codes);
    cudaFree(pass.d_moe_input); cudaFree(pass.d_routes);
    const double gptq_seconds = seconds_since(layer_start) - capture_seconds;

    // Al fichero y al motor, y la capa vuelve a pasar con los expertos nuevos.
    pwrite_all(fd, gate_up_bytes.data(), gate_up.size, gate_up.offset);
    if (!down.frozen) pwrite_all(fd, down_bytes.data(), down.size, down.offset);
    if (fd_sync(fd) != 0) throw std::runtime_error("fsync falló");
    const std::string prefix = "text.layer" + std::to_string(layer) + ".moe.experts.";
    check(cudaMemcpy(engine.tensors().at(prefix + "gate_up.weight").ptr, gate_up_bytes.data(), gate_up.size, cudaMemcpyHostToDevice), "expertos gate/up");
    if (!down.frozen)
        check(cudaMemcpy(engine.tensors().at(prefix + "down.weight").ptr, down_bytes.data(), down.size, cudaMemcpyHostToDevice), "expertos down");
    std::vector<half> next;
    pass.run(hidden, false, &next);
    cudaFree(pass.d_states_in); cudaFree(pass.d_states_out); cudaFree(pass.d_positions);
    hidden.swap(next);
    write_file(work_dir / ("hidden-after-" + std::to_string(layer) + ".f16"), hidden);
    if (layer > 0) fs::remove(work_dir / ("hidden-after-" + std::to_string(layer - 1) + ".f16"));

    std::ostringstream line;
    line << "capa " << layer << ": " << refined << " expertos refinados" << (down.frozen ? " (solo gate/up: down en HQ52)" : "")
         << ", " << untouched << " sin tokens; captura "
         << capture_seconds << " s, GPTQ " << gptq_seconds << " s, total " << seconds_since(layer_start) << " s";
    std::cerr << line.str() << std::endl;
    log << line.str() << '\n';
    log.flush();
}

}  // namespace helios::refine
