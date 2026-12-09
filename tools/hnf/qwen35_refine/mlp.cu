#include "mlp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../refine/comprobar.hpp"
#include "../refine/ficheros.hpp"
#include "gptq.hpp"

namespace helios::qwen35_refine {

using refine::check;

namespace {

// H = XᵀX en el triángulo superior (orden de columnas) de una X [n, cols] ya en la GPU.
void hessian(cublasHandle_t blas, const double* d_x, size_t n, int cols, double* d_h) {
    check(cudaMemset(d_h, 0, size_t(cols) * cols * sizeof(double)), "H a cero");
    const double one = 1.0, zero = 0.0;
    // X fila a fila es Xᵀ en orden de columnas [cols, n]: H = (Xᵀ)(Xᵀ)ᵀ.
    check(cublasDsyrk(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, cols, int(n), &one, d_x, cols, &zero, d_h, cols), "syrk");
}

double silu_of(double v) { return v / (1.0 + std::exp(-v)); }

// Los búferes de la GPU de una capa, del tamaño de su matriz más grande.
struct DeviceBuffers {
    double *x = nullptr, *act = nullptr, *h = nullptr, *w = nullptr, *wq = nullptr;
    float *a = nullptr, *m = nullptr;
    uint8_t* codes = nullptr;

    DeviceBuffers(size_t tokens, uint32_t hidden, uint32_t widest_act, uint32_t max_rows, uint32_t max_cols) {
        const size_t matrix_max = size_t(max_rows) * max_cols;
        check(cudaMalloc(&x, tokens * hidden * sizeof(double)), "X");
        check(cudaMalloc(&act, tokens * size_t(widest_act) * sizeof(double)), "activaciones");
        check(cudaMalloc(&h, size_t(max_cols) * max_cols * sizeof(double)), "H");
        check(cudaMalloc(&w, matrix_max * sizeof(double)), "W");
        check(cudaMalloc(&wq, matrix_max * sizeof(double)), "Wq");
        check(cudaMalloc(&a, matrix_max * sizeof(float)), "a");
        check(cudaMalloc(&m, matrix_max * sizeof(float)), "m");
        check(cudaMalloc(&codes, matrix_max), "códigos");
    }
    ~DeviceBuffers() {
        cudaFree(x); cudaFree(act); cudaFree(h); cudaFree(w); cudaFree(wq);
        cudaFree(a); cudaFree(m); cudaFree(codes);
    }
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
};

// Lo que hace falta para refinar las matrices de una capa, una a una.
class LayerRefiner {
public:
    LayerRefiner(Engine& engine, const RefineTarget& target, size_t tokens, uint32_t hidden, uint32_t widest_act,
                 uint32_t max_rows, uint32_t max_cols)
        : engine_(engine), target_(target), quantizer_{int(max_rows), int(max_cols)},
          d_(tokens, hidden, widest_act, max_rows, max_cols) {}

    cublasHandle_t blas() { return quantizer_.cublas(); }
    double* d_x() { return d_.x; }
    double* d_act() { return d_.act; }
    double* d_h() { return d_.h; }

    void upload_rows(const std::vector<double>& x) {
        check(cudaMemcpy(d_.x, x.data(), x.size() * 8, cudaMemcpyHostToDevice), "subir X");
    }
    void upload_act(const std::vector<double>& act) {
        check(cudaMemcpy(d_.act, act.data(), act.size() * 8, cudaMemcpyHostToDevice), "subir activaciones");
    }

    // Refina una matriz [rows, cols] con la H que hay en d_h y deja en `wq` sus valores
    // nuevos. `blocks` son sus bytes HQ44, que salen con los códigos cambiados.
    void refine(const Matrix& m, uint32_t expert, uint8_t* blocks, std::vector<double>* wq) {
        const size_t count = size_t(m.rows) * m.cols;
        std::vector<float> a(count), mins(count);
        gptq::hq44_grid(blocks, int(m.rows), int(m.cols), a.data(), mins.data());
        const std::vector<double> w = target_.checkpoint.read(m.source, uint64_t(expert) * count, count);
        check(cudaMemcpy(d_.w, w.data(), count * 8, cudaMemcpyHostToDevice), "subir W");
        check(cudaMemcpy(d_.a, a.data(), count * 4, cudaMemcpyHostToDevice), "subir a");
        check(cudaMemcpy(d_.m, mins.data(), count * 4, cudaMemcpyHostToDevice), "subir m");
        quantizer_.run_device(d_.w, d_.h, d_.a, d_.m, int(m.rows), int(m.cols), target_.damp, d_.codes);
        std::vector<uint8_t> codes(count);
        check(cudaMemcpy(codes.data(), d_.codes, count, cudaMemcpyDeviceToHost), "bajar códigos");
        gptq::hq44_set_codes(blocks, codes.data(), int(m.rows), int(m.cols), int(m.cols));
        if (wq) {
            wq->resize(count);
            for (size_t i = 0; i < count; ++i) (*wq)[i] = double(a[i] * float(codes[i]) - mins[i]);
        }
        ++refined_;
    }

    // G[n, rows] = X · Wqᵀ, de la X [n, cols] que hay en d_x.
    std::vector<double> project(const std::vector<double>& wq, size_t n, uint32_t rows, uint32_t cols) {
        check(cudaMemcpy(d_.wq, wq.data(), wq.size() * 8, cudaMemcpyHostToDevice), "subir Wq");
        const double one = 1.0, zero = 0.0;
        check(cublasDgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(n), int(cols), &one,
                          d_.wq, int(cols), d_.x, int(cols), &zero, d_.act, int(rows)), "proyectar");
        std::vector<double> g(n * rows);
        check(cudaMemcpy(g.data(), d_.act, g.size() * 8, cudaMemcpyDeviceToHost), "bajar proyección");
        return g;
    }

    // Los bytes de un tensor del fichero (comprobando que el motor tiene los mismos), y de
    // vuelta al fichero y al motor.
    std::vector<uint8_t> load_bytes(const Matrix& m) {
        std::vector<uint8_t> bytes(m.size);
        refine::pread_all(target_.fd, bytes.data(), m.size, m.offset);
        std::vector<uint8_t> probe(std::min<size_t>(m.size, 4096));
        check(cudaMemcpy(probe.data(), engine_.tensors().at(m.name).ptr, probe.size(), cudaMemcpyDeviceToHost), "comprobar layout");
        if (std::memcmp(probe.data(), bytes.data(), probe.size()) != 0)
            throw std::runtime_error(m.name + ": el motor no guarda los mismos bytes que el fichero");
        return bytes;
    }
    void store_bytes(const Matrix& m, const std::vector<uint8_t>& bytes) {
        refine::pwrite_all(target_.fd, bytes.data(), m.size, m.offset);
        check(cudaMemcpy(engine_.tensors().at(m.name).ptr, bytes.data(), m.size, cudaMemcpyHostToDevice), "pesos nuevos al motor");
    }

    uint32_t refined() const { return refined_; }

private:
    Engine& engine_;
    const RefineTarget& target_;
    gptq::Quantizer quantizer_;
    DeviceBuffers d_;
    uint32_t refined_ = 0;
};

// La MLP densa (el experto compartido, en un MoE).
void refine_dense(LayerRefiner& r, const RefineTarget& target, uint32_t layer, uint32_t H, const std::vector<double>& x,
                  const Matrix& gate, const Matrix& up, const Matrix& down) {
    const size_t T = x.size() / H;
    std::vector<double> gate_q, up_q;
    r.upload_rows(x);
    for (const Matrix* m : {&gate, &up}) {
        if (!m->rows) continue;
        std::vector<uint8_t> bytes = r.load_bytes(*m);
        hessian(r.blas(), r.d_x(), T, int(H), r.d_h());
        r.refine(*m, 0, bytes.data(), m == &gate ? &gate_q : &up_q);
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
    const std::vector<double> g = r.project(values(gate, gate_q, "gate"), T, inner, H);
    const std::vector<double> u = r.project(values(up, up_q, "up"), T, inner, H);
    std::vector<double> act(T * inner);
    for (size_t i = 0; i < act.size(); ++i) act[i] = silu_of(g[i]) * u[i];
    r.upload_act(act);
    std::vector<uint8_t> bytes = r.load_bytes(down);
    hessian(r.blas(), r.d_act(), T, int(inner), r.d_h());
    r.refine(down, 0, bytes.data(), nullptr);
    r.store_bytes(down, bytes);
}

// Los expertos, cada uno con sus tokens. Devuelve cuántos no recibieron ninguno.
uint32_t refine_experts(LayerRefiner& r, const ArchDescriptor& arch, uint32_t H, const std::vector<double>& x,
                        const std::vector<int32_t>& routes, const Matrix& gate_up, const Matrix& down) {
    const uint32_t E = arch.moe_experts, K = arch.moe_top_k, EI = gate_up.rows / 2;
    const size_t T = x.size() / H;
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
        const size_t n = rows_of[e].size();
        if (n == 0) { ++idle; continue; }
        std::vector<double> xe(n * H);
        for (size_t row = 0; row < n; ++row)
            std::copy_n(x.begin() + long(size_t(rows_of[e][row]) * H), H, xe.begin() + long(row * H));
        r.upload_rows(xe);
        hessian(r.blas(), r.d_x(), n, int(H), r.d_h());
        std::vector<double> wq;
        r.refine(gate_up, e, gate_up_bytes.data() + e * gate_up.stride(), down.rows ? &wq : nullptr);
        if (!down.rows) continue;
        const std::vector<double> g = r.project(wq, n, 2 * EI, H);
        std::vector<double> act(n * EI);
        for (size_t row = 0; row < n; ++row)
            for (uint32_t j = 0; j < EI; ++j) act[row * EI + j] = silu_of(g[row * 2 * EI + j]) * g[row * 2 * EI + EI + j];
        r.upload_act(act);
        hessian(r.blas(), r.d_act(), n, int(EI), r.d_h());
        r.refine(down, e, down_bytes.data() + e * down.stride(), nullptr);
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
    const uint32_t I = std::max(gate.rows, up.rows), EI = expert_gate_up.rows / 2;
    const size_t T = captured.mlp_input.size() / H;
    LayerRefiner refiner(engine, target, T, H, std::max({H, I, 2 * EI}), max_rows, max_cols);

    std::vector<double> x(T * H);
    for (size_t i = 0; i < x.size(); ++i) x[i] = __half2float(captured.mlp_input[i]);
    MlpRefined result;
    if (gate.rows || up.rows || down.rows) refine_dense(refiner, target, layer, H, x, gate, up, down);
    if (expert_gate_up.rows)
        result.idle_experts = refine_experts(refiner, arch, H, x, captured.routes, expert_gate_up, expert_down);
    result.matrices = refiner.refined();
    if (refine::fd_sync(target.fd) != 0) throw std::runtime_error("fsync falló");
    return result;
}

}  // namespace helios::qwen35_refine
