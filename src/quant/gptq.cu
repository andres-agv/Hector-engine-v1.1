// GPTQ en FP64 con cuSOLVER y cuBLAS. Ver gptq.hpp.
#include "gptq.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace helios { namespace gptq {
namespace {

constexpr int BLOCK = 128;

void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gptq ") + where + ": " + cudaGetErrorString(e));
}
void check(cublasStatus_t s, const char* where) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("gptq ") + where + ": cuBLAS " + std::to_string(int(s)));
}
void check(cusolverStatus_t s, const char* where) {
    if (s != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error(std::string("gptq ") + where + ": cuSOLVER " + std::to_string(int(s)));
}

// Un hilo por fila. u es el factor superior de H⁻¹ en orden de columnas:
// U(i, j) = u[i + j·n], que es hinv[i, j] de la referencia.
// Con `block`, al empezar cada grupo de 16 elige sus nibbles (búsqueda completa de 16 × 16) con
// los valores corregidos que tiene en ese momento, y reescribe a y m del grupo. La aritmética de
// la rejilla es la de hq31g16_grid (float), para que los valores coincidan con los del motor.
__device__ void choose_group(const double* x, const float* p, float* a, float* m, uint8_t* nib) {
    const float ds = p[0], dm = p[1], base = p[2];
    float best = INFINITY; int best_s = 0, best_m = 0;
    for (int mi = 0; mi < 16; ++mi) {
        const float low = base + dm * (float(mi) / 15.0f);
        for (int s = 0; s < 16; ++s) {
            const float step = ds * (float(s) / 15.0f) / 7.0f;
            float e = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const float v = float(x[j]);
                const float q = step > 0.0f ? fminf(fmaxf(rintf((v - low) / step), 0.0f), 7.0f) : 0.0f;
                const float d = v - (q * step + low);
                e += d * d;
            }
            if (e < best) { best = e; best_s = s; best_m = mi; }
        }
    }
    const float step = ds * (float(best_s) / 15.0f) / 7.0f, low = base + dm * (float(best_m) / 15.0f);
    for (int j = 0; j < 16; ++j) { a[j] = step; m[j] = -low; }
    *nib = uint8_t(best_s | (best_m << 4));
}

__global__ void gptq_block(double* __restrict__ w, const double* __restrict__ u, float* __restrict__ a,
                           float* __restrict__ m, uint8_t* __restrict__ codes, double* __restrict__ err,
                           int rows, int cols, int first, int width, int levels,
                           const float* __restrict__ block, uint8_t* __restrict__ nibbles) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double local[BLOCK];
    double* row_w = w + size_t(row) * cols + first;
    for (int j = 0; j < width; ++j) local[j] = row_w[j];
    float* row_a = a + size_t(row) * cols + first;
    float* row_m = m + size_t(row) * cols + first;
    for (int i = 0; i < width; ++i) {
        const int at = first + i;
        if (block && at % 16 == 0)
            choose_group(local + i, block + (size_t(row) * (cols / 256) + at / 256) * 3, row_a + i, row_m + i,
                         nibbles + size_t(row) * (cols / 16) + at / 16);
        const double aa = row_a[i], mm = row_m[i];
        double q = 0.0;
        if (aa > 0.0) q = fmin(fmax(rint((local[i] + mm) / aa), 0.0), double(levels));
        codes[size_t(row) * cols + first + i] = uint8_t(q);
        const int col = first + i;
        const double e = (local[i] - (aa * q - mm)) / u[size_t(col) + size_t(col) * cols];
        for (int j = i; j < width; ++j) local[j] -= e * u[size_t(col) + size_t(first + j) * cols];
        err[size_t(row) * BLOCK + i] = e;
    }
}

// Reordena en el dispositivo (pasando por el host) las columnas de una matriz [rows, cols]:
// columna j nueva = columna order[j] vieja, o al revés con `inverse`.
template <typename T>
void permute_columns(T* data, int rows, int cols, const std::vector<int>& order, bool inverse, cudaStream_t stream) {
    const size_t n = size_t(rows) * cols;
    std::vector<T> src(n), dst(n);
    check(cudaMemcpyAsync(src.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost, stream), "bajar para ordenar");
    check(cudaStreamSynchronize(stream), "ordenar");
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < cols; ++j) {
            const size_t row = size_t(r) * cols;
            if (inverse) dst[row + order[j]] = src[row + j];
            else dst[row + j] = src[row + order[j]];
        }
    check(cudaMemcpyAsync(data, dst.data(), n * sizeof(T), cudaMemcpyHostToDevice, stream), "subir ordenado");
    check(cudaStreamSynchronize(stream), "ordenar");
}

// H' = P H Pᵀ en el triángulo superior (orden de columnas), leyendo de H solo su triángulo superior.
void permute_hessian(double* h, int n, const std::vector<int>& order, cudaStream_t stream) {
    const size_t count = size_t(n) * n;
    std::vector<double> src(count), dst(count, 0.0);
    check(cudaMemcpyAsync(src.data(), h, count * sizeof(double), cudaMemcpyDeviceToHost, stream), "bajar H");
    check(cudaStreamSynchronize(stream), "ordenar H");
    for (int c = 0; c < n; ++c)
        for (int r = 0; r <= c; ++r) {
            const int i = order[r], j = order[c];
            dst[size_t(r) + size_t(c) * n] = i <= j ? src[size_t(i) + size_t(j) * n] : src[size_t(j) + size_t(i) * n];
        }
    check(cudaMemcpyAsync(h, dst.data(), count * sizeof(double), cudaMemcpyHostToDevice, stream), "subir H");
    check(cudaStreamSynchronize(stream), "ordenar H");
}

}  // namespace

Quantizer::Quantizer(int max_rows, int max_cols, cudaStream_t stream)
    : max_rows_(max_rows), max_cols_(max_cols), stream_(stream) {
    check(cublasCreate(&cublas_), "cublasCreate");
    check(cublasSetStream(cublas_, stream_), "cublasSetStream");
    // Reproducible: sin atomics en cuBLAS.
    check(cublasSetAtomicsMode(cublas_, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
    check(cusolverDnCreate(&solver_), "cusolverDnCreate");
    check(cusolverDnSetStream(solver_, stream_), "cusolverDnSetStream");
    check(cudaMalloc(&err_, sizeof(double) * size_t(max_rows) * BLOCK), "err");
    check(cudaMalloc(&info_, sizeof(int)), "info");
    int potrf = 0, potri = 0;
    check(cusolverDnDpotrf_bufferSize(solver_, CUBLAS_FILL_MODE_UPPER, max_cols, nullptr, max_cols, &potrf), "potrf size");
    check(cusolverDnDpotri_bufferSize(solver_, CUBLAS_FILL_MODE_UPPER, max_cols, nullptr, max_cols, &potri), "potri size");
    work_size_ = potrf > potri ? potrf : potri;
    check(cudaMalloc(&work_, sizeof(double) * size_t(work_size_)), "work");
}

Quantizer::~Quantizer() {
    cudaFree(err_);
    cudaFree(work_);
    cudaFree(info_);
    if (solver_) cusolverDnDestroy(solver_);
    if (cublas_) cublasDestroy(cublas_);
}

void Quantizer::run_device(double* w, double* h, float* a, float* m, int rows, int cols, double damp,
                           uint8_t* codes, int levels, const DynamicGrid* dynamic, bool act_order) {
    if (rows <= 0 || cols <= 0 || rows > max_rows_ || cols > max_cols_) throw std::invalid_argument("gptq: dimensiones");
    if (dynamic && (cols % 256 != 0 || levels != 7)) throw std::invalid_argument("gptq: la rejilla dinámica es de hq31_g16");
    if (dynamic && act_order) throw std::invalid_argument("gptq: act_order no va con la rejilla dinámica");
    const float* block = dynamic ? dynamic->block : nullptr;
    uint8_t* nibbles = dynamic ? dynamic->nibbles : nullptr;
    // Diagonal en el host: columnas muertas a 1 y amortiguación con la media resultante.
    std::vector<double> diag(cols);
    check(cudaMemcpy2DAsync(diag.data(), sizeof(double), h, sizeof(double) * (cols + 1), sizeof(double), cols,
                            cudaMemcpyDeviceToHost, stream_), "leer diagonal");
    check(cudaStreamSynchronize(stream_), "diagonal");
    double mean = 0.0;
    for (double& v : diag) { if (v == 0.0) v = 1.0; mean += v; }
    mean /= cols;
    for (double& v : diag) v += damp * mean;
    check(cudaMemcpy2DAsync(h, sizeof(double) * (cols + 1), diag.data(), sizeof(double), sizeof(double), cols,
                            cudaMemcpyHostToDevice, stream_), "escribir diagonal");
    std::vector<int> order;
    if (act_order) {
        order.resize(cols);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return diag[x] > diag[y]; });
        permute_hessian(h, cols, order, stream_);
        permute_columns(w, rows, cols, order, false, stream_);
        permute_columns(a, rows, cols, order, false, stream_);
        permute_columns(m, rows, cols, order, false, stream_);
    }

    // U superior con U'U = H⁻¹: Cholesky de H, inversa y Cholesky de la inversa.
    int info = 0;
    for (int step = 0; step < 3; ++step) {
        if (step == 1) check(cusolverDnDpotri(solver_, CUBLAS_FILL_MODE_UPPER, cols, h, cols, work_, work_size_, info_), "potri");
        else check(cusolverDnDpotrf(solver_, CUBLAS_FILL_MODE_UPPER, cols, h, cols, work_, work_size_, info_), "potrf");
        check(cudaMemcpyAsync(&info, info_, sizeof(int), cudaMemcpyDeviceToHost, stream_), "info");
        check(cudaStreamSynchronize(stream_), "factorización");
        if (info != 0) throw std::runtime_error("gptq: H no es definida positiva (paso " + std::to_string(step) + ", info " + std::to_string(info) + ")");
    }

    const int threads = 128, grid = (rows + threads - 1) / threads;
    for (int first = 0; first < cols; first += BLOCK) {
        const int width = cols - first < BLOCK ? cols - first : BLOCK;
        gptq_block<<<grid, threads, 0, stream_>>>(w, h, a, m, codes, err_, rows, cols, first, width, levels,
                                                  block, nibbles);
        check(cudaGetLastError(), "gptq_block");
        const int rest = cols - first - width;
        if (rest > 0) {
            // W[:, first+width:] -= err · U[first:first+width, first+width:], en orden de columnas:
            // (W')[rest, rows] -= (U_blk)'[rest, width] · (err')[width, rows].
            const double alpha = -1.0, beta = 1.0;
            check(cublasDgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, rest, rows, width, &alpha,
                              h + first + size_t(first + width) * cols, cols, err_, BLOCK, &beta,
                              w + first + width, cols), "dgemm");
        }
    }
    check(cudaStreamSynchronize(stream_), "gptq");
    if (act_order) {
        permute_columns(codes, rows, cols, order, true, stream_);
        permute_columns(a, rows, cols, order, true, stream_);
        permute_columns(m, rows, cols, order, true, stream_);
    }
}

std::vector<uint8_t> Quantizer::run_host(const std::vector<double>& w, const std::vector<double>& h,
                                         const std::vector<float>& a, const std::vector<float>& m,
                                         int rows, int cols, double damp, int levels, bool act_order) {
    double *dw, *dh; float *da, *dm; uint8_t* dc;
    const size_t n = size_t(rows) * cols;
    check(cudaMalloc(&dw, n * 8), "w"); check(cudaMalloc(&dh, size_t(cols) * cols * 8), "h");
    check(cudaMalloc(&da, n * 4), "a"); check(cudaMalloc(&dm, n * 4), "m"); check(cudaMalloc(&dc, n), "codes");
    check(cudaMemcpy(dw, w.data(), n * 8, cudaMemcpyHostToDevice), "w");
    check(cudaMemcpy(dh, h.data(), size_t(cols) * cols * 8, cudaMemcpyHostToDevice), "h");
    check(cudaMemcpy(da, a.data(), n * 4, cudaMemcpyHostToDevice), "a");
    check(cudaMemcpy(dm, m.data(), n * 4, cudaMemcpyHostToDevice), "m");
    run_device(dw, dh, da, dm, rows, cols, damp, dc, levels, nullptr, act_order);
    std::vector<uint8_t> codes(n);
    check(cudaMemcpy(codes.data(), dc, n, cudaMemcpyDeviceToHost), "codes");
    cudaFree(dw); cudaFree(dh); cudaFree(da); cudaFree(dm); cudaFree(dc);
    return codes;
}

std::vector<uint8_t> Quantizer::run_host_dynamic(const std::vector<double>& w, const std::vector<double>& h,
                                                 const std::vector<float>& block, int rows, int cols, double damp,
                                                 std::vector<uint8_t>& nibbles) {
    double *dw, *dh; float *da, *dm, *db; uint8_t *dc, *dn;
    const size_t n = size_t(rows) * cols;
    check(cudaMalloc(&dw, n * 8), "w"); check(cudaMalloc(&dh, size_t(cols) * cols * 8), "h");
    check(cudaMalloc(&da, n * 4), "a"); check(cudaMalloc(&dm, n * 4), "m"); check(cudaMalloc(&dc, n), "codes");
    check(cudaMalloc(&db, block.size() * 4), "bloque"); check(cudaMalloc(&dn, n / 16), "nibbles");
    check(cudaMemcpy(dw, w.data(), n * 8, cudaMemcpyHostToDevice), "w");
    check(cudaMemcpy(dh, h.data(), size_t(cols) * cols * 8, cudaMemcpyHostToDevice), "h");
    check(cudaMemcpy(db, block.data(), block.size() * 4, cudaMemcpyHostToDevice), "bloque");
    const DynamicGrid dynamic{db, dn};
    run_device(dw, dh, da, dm, rows, cols, damp, dc, 7, &dynamic);
    std::vector<uint8_t> codes(n);
    nibbles.resize(n / 16);
    check(cudaMemcpy(codes.data(), dc, n, cudaMemcpyDeviceToHost), "codes");
    check(cudaMemcpy(nibbles.data(), dn, n / 16, cudaMemcpyDeviceToHost), "nibbles");
    cudaFree(dw); cudaFree(dh); cudaFree(da); cudaFree(dm); cudaFree(dc); cudaFree(db); cudaFree(dn);
    return codes;
}

namespace {
float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(uint16_t(p[0] | (p[1] << 8)))); }
uint32_t field(const uint8_t* block, int bit) {
    const uint32_t word = uint32_t(block[4 + bit / 8]) | (uint32_t(block[5 + bit / 8]) << 8);
    return (word >> (bit % 8)) & 31u;
}
}  // namespace

void hq44_grid(const uint8_t* blocks, int rows, int physical, float* a, float* m) {
    const int per_row = physical / 256;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < per_row; ++b) {
            const uint8_t* block = blocks + (size_t(r) * per_row + b) * HQ44_BLOCK_BYTES;
            const float d = half_at(block), dm = half_at(block + 2);
            for (int g = 0; g < 16; ++g) {
                const float ag = d * float(field(block, 5 * g)), mg = dm * float(field(block, 80 + 5 * g));
                for (int i = 0; i < 16; ++i) {
                    const size_t at = size_t(r) * physical + b * 256 + g * 16 + i;
                    a[at] = ag; m[at] = mg;
                }
            }
        }
}

void hq44_codes(const uint8_t* blocks, int rows, int physical, uint8_t* codes) {
    const size_t count = size_t(rows) * physical;
    for (size_t k = 0; k < count; ++k) {
        const uint8_t byte = blocks[(k / 256) * HQ44_BLOCK_BYTES + 24 + (k % 256) / 2];
        codes[k] = (k % 2 == 0) ? (byte & 15) : (byte >> 4);
    }
}

void hq44_set_codes(uint8_t* blocks, const uint8_t* codes, int rows, int physical, int logical) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < logical; ++c) {
            const size_t k = size_t(r) * physical + c;
            uint8_t& byte = blocks[(k / 256) * HQ44_BLOCK_BYTES + 24 + (k % 256) / 2];
            const uint8_t code = codes[size_t(r) * logical + c] & 15;
            byte = (k % 2 == 0) ? uint8_t((byte & 0xF0) | code) : uint8_t((byte & 0x0F) | (code << 4));
        }
}

// hq31_g16: d_scale, d_min y min_base en FP16 (bytes 0-5); escala y mínimo de cada grupo en
// nibbles (8-15 y 16-23, el grupo par en el alto) y los códigos de 3 bits desde el 24, 3 bytes
// por cada 8 pesos con el primero en los bits bajos. Lo mismo que g16.rs del conversor.
void hq31g16_grid(const uint8_t* blocks, int rows, int physical, float* a, float* m) {
    const int per_row = physical / 256;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < per_row; ++b) {
            const uint8_t* block = blocks + (size_t(r) * per_row + b) * HQ31G16_BLOCK_BYTES;
            const float ds = half_at(block), dm = half_at(block + 2), base = half_at(block + 4);
            for (int g = 0; g < 16; ++g) {
                const int shift = g % 2 == 0 ? 4 : 0;
                const float s = float((block[8 + g / 2] >> shift) & 15), mi = float((block[16 + g / 2] >> shift) & 15);
                const float step = ds * (s / 15.0f) / 7.0f, low = base + dm * (mi / 15.0f);
                for (int i = 0; i < 16; ++i) {
                    const size_t at = size_t(r) * physical + b * 256 + g * 16 + i;
                    a[at] = step; m[at] = -low;
                }
            }
        }
}

void hq31g16_block_params(const uint8_t* blocks, int rows, int physical, float* out) {
    const size_t count = size_t(rows) * (physical / 256);
    for (size_t k = 0; k < count; ++k) {
        const uint8_t* block = blocks + k * HQ31G16_BLOCK_BYTES;
        out[3 * k] = half_at(block); out[3 * k + 1] = half_at(block + 2); out[3 * k + 2] = half_at(block + 4);
    }
}

void hq31g16_set_nibbles(uint8_t* blocks, const uint8_t* nibbles, int rows, int physical) {
    const size_t count = size_t(rows) * (physical / 16);
    for (size_t k = 0; k < count; ++k) {
        uint8_t* block = blocks + (k / 16) * HQ31G16_BLOCK_BYTES;
        const int g = int(k % 16), shift = g % 2 == 0 ? 4 : 0;
        const uint8_t keep = uint8_t(shift ? 0x0F : 0xF0);
        block[8 + g / 2] = uint8_t((block[8 + g / 2] & keep) | ((nibbles[k] & 15) << shift));
        block[16 + g / 2] = uint8_t((block[16 + g / 2] & keep) | ((nibbles[k] >> 4) << shift));
    }
}

namespace {
uint32_t hq31g16_word(const uint8_t* at) { return uint32_t(at[0]) | uint32_t(at[1]) << 8 | uint32_t(at[2]) << 16; }
}  // namespace

void hq31g16_codes(const uint8_t* blocks, int rows, int physical, uint8_t* codes) {
    const size_t count = size_t(rows) * physical;
    for (size_t k = 0; k < count; ++k) {
        const uint8_t* at = blocks + (k / 256) * HQ31G16_BLOCK_BYTES + 24 + ((k % 256) / 8) * 3;
        codes[k] = uint8_t((hq31g16_word(at) >> ((k % 8) * 3)) & 7);
    }
}

void hq31g16_set_codes(uint8_t* blocks, const uint8_t* codes, int rows, int physical, int logical) {
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < logical; ++c) {
            const size_t k = size_t(r) * physical + c;
            uint8_t* at = blocks + (k / 256) * HQ31G16_BLOCK_BYTES + 24 + ((k % 256) / 8) * 3;
            const uint32_t shift = uint32_t(k % 8) * 3;
            const uint32_t word = (hq31g16_word(at) & ~(7u << shift)) | (uint32_t(codes[size_t(r) * logical + c] & 7) << shift);
            at[0] = uint8_t(word); at[1] = uint8_t(word >> 8); at[2] = uint8_t(word >> 16);
        }
}

} } // helios::gptq
