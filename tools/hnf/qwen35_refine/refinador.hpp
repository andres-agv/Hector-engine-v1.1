// Lo común para refinar con GPTQ las matrices de una capa (MLP, atención y capa lineal): la H de
// lo que les entra, acumulada por lotes en la GPU, y el refinado de cada matriz.
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_fp16.h>

#include "capa.hpp"
#include "gptq.hpp"
#include "mlp.hpp"
#include "pesos.hpp"

namespace helios::qwen35_refine {

// Las H se acumulan por lotes de filas: así la calibración no tiene que caber entera en la GPU
// (con 100.000 tokens, la X del down del 9B serían 10 GB en FP64).
constexpr size_t CHUNK = 4096;

// Filas de entrada [n, H]: todas, o las que el enrutador manda a un experto.
struct Rows {
    const std::vector<half>& x;
    uint32_t H;
    const std::vector<uint32_t>* pick = nullptr;

    size_t count() const { return pick ? pick->size() : x.size() / H; }
    void fill(size_t first, size_t n, std::vector<double>& out) const;
};

// Los búferes de la GPU de una capa, del tamaño de su matriz más grande. `x_width` es la entrada
// más ancha (la MLP proyecta además a g_width y u_width).
struct DeviceBuffers {
    double *x = nullptr, *g = nullptr, *u = nullptr, *h = nullptr, *hx = nullptr, *w = nullptr, *wq = nullptr;
    float *a = nullptr, *m = nullptr, *block = nullptr;
    uint8_t *codes = nullptr, *nibbles = nullptr;

    DeviceBuffers(uint32_t x_width, uint32_t g_width, uint32_t u_width, uint32_t max_rows, uint32_t max_cols);
    ~DeviceBuffers();
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
};

// Lo que hace falta para refinar las matrices de una capa, una a una. `hidden` es el ancho de la
// entrada de la MLP (el de project); `x_width`, el de la entrada más ancha que se acumule.
class LayerRefiner {
public:
    LayerRefiner(Engine& engine, const RefineTarget& target, uint32_t hidden, uint32_t x_width, uint32_t g_width,
                 uint32_t u_width, uint32_t max_rows, uint32_t max_cols);

    double* d_h() { return d_.h; }
    double* d_hx() { return d_.hx; }
    double* d_w() { return d_.w; }
    double* d_wq() { return d_.wq; }
    void upload(double* dst, const std::vector<double>& values);

    // dst = XᵀX en el triángulo superior, con X las filas de `rows` ([n, rows.H]).
    void hessian_of_rows(const Rows& rows, double* dst);
    // dst = AᵀA con A = silu(X·gateᵀ)·(X·upᵀ), [filas, inner]. Con `fused`, d_gate es el gate_up
    // de un experto ([2·inner, H], el gate en las primeras filas) y d_up no se usa.
    void hessian_of_act(const Rows& rows, const double* d_gate, const double* d_up, uint32_t inner, bool fused,
                        double* dst);
    // Refina una matriz [rows, cols] con la H que hay en d_h (o una copia de `h_from`) y deja en
    // `wq` sus valores nuevos. `blocks` son sus bytes (HQ44 o hq31_g16), que salen con los
    // códigos cambiados.
    void refine(const Matrix& m, uint32_t expert, uint8_t* blocks, std::vector<double>* wq,
                const double* h_from = nullptr, double damp = -1.0);   // damp < 0: el de target
    // Los bytes de un tensor del fichero (comprobando que el motor tiene los mismos), y de
    // vuelta al fichero y al motor.
    std::vector<uint8_t> load_bytes(const Matrix& m);
    void store_bytes(const Matrix& m, const std::vector<uint8_t>& bytes);
    // Refina una matriz entera con la H de d_h o de `h_from`, del fichero al fichero.
    void refine_whole(const Matrix& m, const double* h_from = nullptr);

    uint32_t refined() const { return refined_; }

private:
    cublasHandle_t blas() { return quantizer_.cublas(); }
    void zero(double* dst, uint32_t cols);
    void upload_chunk(const Rows& rows, size_t first, size_t n);
    void accumulate(const double* d_a, size_t n, uint32_t cols, double* dst);
    void project(const double* d_weights, size_t n, uint32_t rows, double* out);
    void silu_mul(const double* g, size_t g_stride, const double* u, size_t u_stride, double* out, size_t n,
                  uint32_t width);

    Engine& engine_;
    const RefineTarget& target_;
    gptq::Quantizer quantizer_;
    DeviceBuffers d_;
    uint32_t hidden_;
    std::vector<double> chunk_;
    uint32_t refined_ = 0;
};

}  // namespace helios::qwen35_refine
