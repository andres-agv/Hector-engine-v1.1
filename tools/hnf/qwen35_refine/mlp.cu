#include "mlp.hpp"

#include <algorithm>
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

// Las H se acumulan por lotes de filas: así la calibración no tiene que caber entera en la GPU
// (con 100.000 tokens, la X del down del 9B serían 10 GB en FP64).
constexpr size_t CHUNK = 4096;

// out[fila, j] = silu(g[fila, j]) · u[fila, j], con el paso entre filas de cada uno. Puede
// escribir encima de g si tienen el mismo paso.
__global__ void silu_mul_kernel(const double* g, size_t g_stride, const double* u, size_t u_stride, double* out,
                                size_t n, uint32_t width) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= n * width) return;
    const size_t row = i / width, j = i % width;
    const double v = g[row * g_stride + j];
    out[i] = v / (1.0 + exp(-v)) * u[row * u_stride + j];
}

// Las filas de la entrada de la MLP: todas, o las que el enrutador manda a un experto.
struct Rows {
    const std::vector<half>& x;
    uint32_t H;
    const std::vector<uint32_t>* pick = nullptr;

    size_t count() const { return pick ? pick->size() : x.size() / H; }
    void fill(size_t first, size_t n, std::vector<double>& out) const {
        out.resize(n * H);
        for (size_t row = 0; row < n; ++row) {
            const size_t src = pick ? (*pick)[first + row] : first + row;
            const half* in = x.data() + src * H;
            for (uint32_t c = 0; c < H; ++c) out[row * H + c] = __half2float(in[c]);
        }
    }
};

// Los búferes de la GPU de una capa, del tamaño de su matriz más grande.
struct DeviceBuffers {
    double *x = nullptr, *g = nullptr, *u = nullptr, *h = nullptr, *hx = nullptr, *w = nullptr, *wq = nullptr;
    float *a = nullptr, *m = nullptr, *block = nullptr;
    uint8_t *codes = nullptr, *nibbles = nullptr;

    DeviceBuffers(uint32_t hidden, uint32_t g_width, uint32_t u_width, uint32_t max_rows, uint32_t max_cols) {
        const size_t matrix_max = size_t(max_rows) * max_cols;
        check(cudaMalloc(&x, CHUNK * hidden * sizeof(double)), "X");
        check(cudaMalloc(&g, CHUNK * size_t(g_width) * sizeof(double)), "proyección gate");
        check(cudaMalloc(&u, CHUNK * size_t(u_width) * sizeof(double)), "proyección up");
        check(cudaMalloc(&h, size_t(max_cols) * max_cols * sizeof(double)), "H");
        check(cudaMalloc(&hx, size_t(hidden) * hidden * sizeof(double)), "H de la entrada");
        check(cudaMalloc(&w, matrix_max * sizeof(double)), "W");
        check(cudaMalloc(&wq, matrix_max * sizeof(double)), "Wq");
        check(cudaMalloc(&a, matrix_max * sizeof(float)), "a");
        check(cudaMalloc(&m, matrix_max * sizeof(float)), "m");
        check(cudaMalloc(&codes, matrix_max), "códigos");
        check(cudaMalloc(&block, matrix_max / 256 * 3 * sizeof(float)), "bloques");
        check(cudaMalloc(&nibbles, matrix_max / 16), "nibbles");
    }
    ~DeviceBuffers() {
        cudaFree(x); cudaFree(g); cudaFree(u); cudaFree(h); cudaFree(hx); cudaFree(w); cudaFree(wq);
        cudaFree(a); cudaFree(m); cudaFree(codes); cudaFree(block); cudaFree(nibbles);
    }
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
};

// Lo que hace falta para refinar las matrices de una capa, una a una.
class LayerRefiner {
public:
    LayerRefiner(Engine& engine, const RefineTarget& target, uint32_t hidden, uint32_t g_width, uint32_t u_width,
                 uint32_t max_rows, uint32_t max_cols)
        : engine_(engine), target_(target), quantizer_{int(max_rows), int(max_cols)},
          d_(hidden, g_width, u_width, max_rows, max_cols), hidden_(hidden) {}

    double* d_h() { return d_.h; }
    double* d_hx() { return d_.hx; }
    double* d_w() { return d_.w; }
    double* d_wq() { return d_.wq; }

    void upload(double* dst, const std::vector<double>& values) {
        check(cudaMemcpy(dst, values.data(), values.size() * 8, cudaMemcpyHostToDevice), "subir pesos");
    }

    // dst = XᵀX en el triángulo superior, con X las filas de `rows`.
    void hessian_of_rows(const Rows& rows, double* dst) {
        const size_t total = rows.count();
        zero(dst, hidden_);
        for (size_t first = 0; first < total; first += CHUNK) {
            const size_t n = std::min(CHUNK, total - first);
            upload_chunk(rows, first, n);
            accumulate(d_.x, n, hidden_, dst);
        }
    }

    // dst = AᵀA con A = silu(X·gateᵀ)·(X·upᵀ), [filas, inner]. Con `fused`, d_gate es el gate_up
    // de un experto ([2·inner, H], el gate en las primeras filas) y d_up no se usa.
    void hessian_of_act(const Rows& rows, const double* d_gate, const double* d_up, uint32_t inner, bool fused,
                        double* dst) {
        const size_t total = rows.count();
        zero(dst, inner);
        for (size_t first = 0; first < total; first += CHUNK) {
            const size_t n = std::min(CHUNK, total - first);
            upload_chunk(rows, first, n);
            double* act;
            if (fused) {
                project(d_gate, n, 2 * inner, d_.g);
                silu_mul(d_.g, 2 * inner, d_.g + inner, 2 * inner, d_.u, n, inner);
                act = d_.u;
            } else {
                project(d_gate, n, inner, d_.g);
                project(d_up, n, inner, d_.u);
                silu_mul(d_.g, inner, d_.u, inner, d_.g, n, inner);
                act = d_.g;
            }
            accumulate(act, n, inner, dst);
        }
    }

    // Refina una matriz [rows, cols] con la H que hay en d_h (o una copia de `h_from`) y deja en
    // `wq` sus valores nuevos. `blocks` son sus bytes (HQ44 o hq31_g16), que salen con los
    // códigos cambiados.
    void refine(const Matrix& m, uint32_t expert, uint8_t* blocks, std::vector<double>* wq,
                const double* h_from = nullptr) {
        const size_t count = size_t(m.rows) * m.cols;
        if (h_from)
            check(cudaMemcpy(d_.h, h_from, size_t(m.cols) * m.cols * 8, cudaMemcpyDeviceToDevice), "copiar H");
        std::vector<float> a(count), mins(count);
        if (m.hq3) gptq::hq31g16_grid(blocks, int(m.rows), int(m.cols), a.data(), mins.data());
        else gptq::hq44_grid(blocks, int(m.rows), int(m.cols), a.data(), mins.data());
        const std::vector<double> w = target_.checkpoint.read(m.source, uint64_t(expert) * count, count);
        check(cudaMemcpy(d_.w, w.data(), count * 8, cudaMemcpyHostToDevice), "subir W");
        check(cudaMemcpy(d_.a, a.data(), count * 4, cudaMemcpyHostToDevice), "subir a");
        check(cudaMemcpy(d_.m, mins.data(), count * 4, cudaMemcpyHostToDevice), "subir m");
        const bool dynamic = m.hq3 && target_.dynamic_grid;
        gptq::DynamicGrid grid{d_.block, d_.nibbles};
        if (dynamic) {
            std::vector<float> params(count / 256 * 3);
            gptq::hq31g16_block_params(blocks, int(m.rows), int(m.cols), params.data());
            check(cudaMemcpy(d_.block, params.data(), params.size() * 4, cudaMemcpyHostToDevice), "subir bloques");
        }
        quantizer_.run_device(d_.w, d_.h, d_.a, d_.m, int(m.rows), int(m.cols), target_.damp, d_.codes, m.levels(),
                              dynamic ? &grid : nullptr, target_.act_order);
        std::vector<uint8_t> codes(count);
        check(cudaMemcpy(codes.data(), d_.codes, count, cudaMemcpyDeviceToHost), "bajar códigos");
        if (dynamic) {
            std::vector<uint8_t> nibbles(count / 16);
            check(cudaMemcpy(nibbles.data(), d_.nibbles, nibbles.size(), cudaMemcpyDeviceToHost), "bajar nibbles");
            gptq::hq31g16_set_nibbles(blocks, nibbles.data(), int(m.rows), int(m.cols));
            check(cudaMemcpy(a.data(), d_.a, count * 4, cudaMemcpyDeviceToHost), "bajar a");
            check(cudaMemcpy(mins.data(), d_.m, count * 4, cudaMemcpyDeviceToHost), "bajar m");
        }
        if (m.hq3) gptq::hq31g16_set_codes(blocks, codes.data(), int(m.rows), int(m.cols), int(m.cols));
        else gptq::hq44_set_codes(blocks, codes.data(), int(m.rows), int(m.cols), int(m.cols));
        if (wq) {
            wq->resize(count);
            for (size_t i = 0; i < count; ++i) (*wq)[i] = double(a[i] * float(codes[i]) - mins[i]);
        }
        ++refined_;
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
    cublasHandle_t blas() { return quantizer_.cublas(); }

    void zero(double* dst, uint32_t cols) {
        check(cudaMemset(dst, 0, size_t(cols) * cols * sizeof(double)), "H a cero");
    }
    void upload_chunk(const Rows& rows, size_t first, size_t n) {
        rows.fill(first, n, chunk_);
        check(cudaMemcpy(d_.x, chunk_.data(), chunk_.size() * 8, cudaMemcpyHostToDevice), "subir X");
    }
    // dst += AᵀA, con A [n, cols] fila a fila (Aᵀ en orden de columnas).
    void accumulate(const double* d_a, size_t n, uint32_t cols, double* dst) {
        const double one = 1.0;
        check(cublasDsyrk(blas(), CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, int(cols), int(n), &one, d_a, int(cols), &one,
                          dst, int(cols)), "syrk");
    }
    // out[n, rows] = X · Wᵀ, con W [rows, H] y la X del lote en d_x.
    void project(const double* d_weights, size_t n, uint32_t rows, double* out) {
        const double one = 1.0, zero = 0.0;
        check(cublasDgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(n), int(hidden_), &one,
                          d_weights, int(hidden_), d_.x, int(hidden_), &zero, out, int(rows)), "proyectar");
    }
    void silu_mul(const double* g, size_t g_stride, const double* u, size_t u_stride, double* out, size_t n,
                  uint32_t width) {
        const size_t total = n * width;
        silu_mul_kernel<<<unsigned((total + 255) / 256), 256, 0, quantizer_.stream()>>>(g, g_stride, u, u_stride, out, n, width);
        check(cudaGetLastError(), "silu_mul");
    }

    Engine& engine_;
    const RefineTarget& target_;
    gptq::Quantizer quantizer_;
    DeviceBuffers d_;
    uint32_t hidden_;
    std::vector<double> chunk_;
    uint32_t refined_ = 0;
};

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
uint32_t refine_experts(LayerRefiner& r, const ArchDescriptor& arch, const Rows& all,
                        const std::vector<int32_t>& routes, const Matrix& gate_up, const Matrix& down) {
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
        r.refine(gate_up, e, gate_up_bytes.data() + e * gate_up.stride(), down.rows ? &wq : nullptr);
        if (!down.rows) continue;
        r.upload(r.d_wq(), wq);
        r.hessian_of_act(rows, r.d_wq(), nullptr, EI, true, r.d_h());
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
    const uint32_t I = std::max({gate.rows, up.rows, down.cols}), EI = expert_gate_up.rows / 2;
    LayerRefiner refiner(engine, target, H, std::max({1u, I, 2 * EI}), std::max({1u, I, EI}), max_rows, max_cols);

    const Rows rows{captured.mlp_input, H};
    MlpRefined result;
    if (gate.rows || up.rows || down.rows) refine_dense(refiner, target, layer, rows, gate, up, down);
    if (expert_gate_up.rows)
        result.idle_experts = refine_experts(refiner, arch, rows, captured.routes, expert_gate_up, expert_down);
    result.matrices = refiner.refined();
    if (refine::fd_sync(target.fd) != 0) throw std::runtime_error("fsync falló");
    return result;
}

}  // namespace helios::qwen35_refine
