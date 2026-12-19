#include "refinador.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "../refine/comprobar.hpp"
#include "../refine/ficheros.hpp"

namespace helios::qwen35_refine {

using refine::check;

namespace {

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

}  // namespace

void Rows::fill(size_t first, size_t n, std::vector<double>& out) const {
    out.resize(n * H);
    for (size_t row = 0; row < n; ++row) {
        const size_t src = pick ? (*pick)[first + row] : first + row;
        const half* in = x.data() + src * H;
        for (uint32_t c = 0; c < H; ++c) out[row * H + c] = __half2float(in[c]);
    }
}

DeviceBuffers::DeviceBuffers(uint32_t x_width, uint32_t g_width, uint32_t u_width, uint32_t max_rows,
                             uint32_t max_cols) {
    const size_t matrix_max = size_t(max_rows) * max_cols;
    check(cudaMalloc(&x, CHUNK * x_width * sizeof(double)), "X");
    check(cudaMalloc(&g, CHUNK * size_t(g_width) * sizeof(double)), "proyección gate");
    check(cudaMalloc(&u, CHUNK * size_t(u_width) * sizeof(double)), "proyección up");
    check(cudaMalloc(&h, size_t(max_cols) * max_cols * sizeof(double)), "H");
    check(cudaMalloc(&hx, size_t(x_width) * x_width * sizeof(double)), "H de la entrada");
    check(cudaMalloc(&w, matrix_max * sizeof(double)), "W");
    check(cudaMalloc(&wq, matrix_max * sizeof(double)), "Wq");
    check(cudaMalloc(&a, matrix_max * sizeof(float)), "a");
    check(cudaMalloc(&m, matrix_max * sizeof(float)), "m");
    check(cudaMalloc(&codes, matrix_max), "códigos");
    check(cudaMalloc(&block, matrix_max / 256 * 3 * sizeof(float)), "bloques");
    check(cudaMalloc(&nibbles, matrix_max / 16), "nibbles");
}

DeviceBuffers::~DeviceBuffers() {
    cudaFree(x); cudaFree(g); cudaFree(u); cudaFree(h); cudaFree(hx); cudaFree(w); cudaFree(wq);
    cudaFree(a); cudaFree(m); cudaFree(codes); cudaFree(block); cudaFree(nibbles);
}

LayerRefiner::LayerRefiner(Engine& engine, const RefineTarget& target, uint32_t hidden, uint32_t x_width,
                           uint32_t g_width, uint32_t u_width, uint32_t max_rows, uint32_t max_cols)
    : engine_(engine), target_(target), quantizer_{int(max_rows), int(max_cols)},
      d_(std::max(hidden, x_width), g_width, u_width, max_rows, max_cols), hidden_(hidden) {}

void LayerRefiner::upload(double* dst, const std::vector<double>& values) {
    check(cudaMemcpy(dst, values.data(), values.size() * 8, cudaMemcpyHostToDevice), "subir pesos");
}

void LayerRefiner::hessian_of_rows(const Rows& rows, double* dst) {
    const size_t total = rows.count();
    zero(dst, rows.H);
    for (size_t first = 0; first < total; first += CHUNK) {
        const size_t n = std::min(CHUNK, total - first);
        upload_chunk(rows, first, n);
        accumulate(d_.x, n, rows.H, dst);
    }
}

void LayerRefiner::hessian_of_act(const Rows& rows, const double* d_gate, const double* d_up, uint32_t inner,
                                  bool fused, double* dst) {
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

void LayerRefiner::refine(const Matrix& m, uint32_t expert, uint8_t* blocks, std::vector<double>* wq,
                          const double* h_from, double damp) {
    if (damp < 0) damp = target_.damp;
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
    quantizer_.run_device(d_.w, d_.h, d_.a, d_.m, int(m.rows), int(m.cols), damp, d_.codes, m.levels(),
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

std::vector<uint8_t> LayerRefiner::load_bytes(const Matrix& m) {
    std::vector<uint8_t> bytes(m.size);
    refine::pread_all(target_.fd, bytes.data(), m.size, m.offset);
    std::vector<uint8_t> probe(std::min<size_t>(m.size, 4096));
    check(cudaMemcpy(probe.data(), engine_.tensors().at(m.name).ptr, probe.size(), cudaMemcpyDeviceToHost), "comprobar layout");
    if (std::memcmp(probe.data(), bytes.data(), probe.size()) != 0)
        throw std::runtime_error(m.name + ": el motor no guarda los mismos bytes que el fichero");
    return bytes;
}

void LayerRefiner::store_bytes(const Matrix& m, const std::vector<uint8_t>& bytes) {
    refine::pwrite_all(target_.fd, bytes.data(), m.size, m.offset);
    check(cudaMemcpy(engine_.tensors().at(m.name).ptr, bytes.data(), m.size, cudaMemcpyHostToDevice), "pesos nuevos al motor");
}

void LayerRefiner::refine_whole(const Matrix& m, const double* h_from) {
    std::vector<uint8_t> bytes = load_bytes(m);
    refine(m, 0, bytes.data(), nullptr, h_from);
    store_bytes(m, bytes);
}

void LayerRefiner::zero(double* dst, uint32_t cols) {
    check(cudaMemset(dst, 0, size_t(cols) * cols * sizeof(double)), "H a cero");
}

void LayerRefiner::upload_chunk(const Rows& rows, size_t first, size_t n) {
    rows.fill(first, n, chunk_);
    check(cudaMemcpy(d_.x, chunk_.data(), chunk_.size() * 8, cudaMemcpyHostToDevice), "subir X");
}

// dst += AᵀA, con A [n, cols] fila a fila (Aᵀ en orden de columnas).
void LayerRefiner::accumulate(const double* d_a, size_t n, uint32_t cols, double* dst) {
    const double one = 1.0;
    check(cublasDsyrk(blas(), CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, int(cols), int(n), &one, d_a, int(cols), &one,
                      dst, int(cols)), "syrk");
}

// out[n, rows] = X · Wᵀ, con W [rows, H] y la X del lote en d_x.
void LayerRefiner::project(const double* d_weights, size_t n, uint32_t rows, double* out) {
    const double one = 1.0, zero = 0.0;
    check(cublasDgemm(blas(), CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(n), int(hidden_), &one,
                      d_weights, int(hidden_), d_.x, int(hidden_), &zero, out, int(rows)), "proyectar");
}

void LayerRefiner::silu_mul(const double* g, size_t g_stride, const double* u, size_t u_stride, double* out,
                            size_t n, uint32_t width) {
    const size_t total = n * width;
    silu_mul_kernel<<<unsigned((total + 255) / 256), 256, 0, quantizer_.stream()>>>(g, g_stride, u, u_stride, out, n, width);
    check(cudaGetLastError(), "silu_mul");
}

}  // namespace helios::qwen35_refine
