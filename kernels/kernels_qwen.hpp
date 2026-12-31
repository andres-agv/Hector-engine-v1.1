// kernels/kernels_qwen.hpp
// Qwen3.5 (DeltaNet, atención con puerta) y Qwen4 (hyper-connections, PLE).

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace helios {
class FileRows;
namespace kernels {

// Gated DeltaNet (Qwen3.5): convolución causal con memoria y regla delta con estado.
// `x` y `out` son [L, C]; `weight`, [C, K]; `state`, [C, dilation·(K-1)] en FP32 con la
// muestra más antigua primero, y se actualiza. `out` no puede ser `x`. Con `dilation` D, la
// muestra j del núcleo es la de D·(K-1-j) tokens antes (la PLE del Qwen4).
void launch_causal_conv_silu(const half* x, const half* weight, float* state, half* out,
                             int L, int C, int K, cudaStream_t stream, int dilation = 1);
// `mixed` es [L, 2·nk·dk + nv·dv] (consulta, clave y valor ya convolucionados); `z`,
// [L, nv·dv]; `a` y `b`, [L, nv]. `state` es [nv, dk, dv] en FP32 y se actualiza. Los tokens se
// recorren en orden, así que L de golpe da lo mismo que de uno en uno.
void launch_gated_delta_rule(const half* mixed, const half* z, const half* a, const half* b,
                             const half* a_log, const half* dt_bias, const half* norm_w,
                             float* state, half* out,
                             int L, int nk, int nv, int dk, int dv, float eps, cudaStream_t stream,
                             bool gate_sigmoid = false);   // la puerta de salida: SiLU o sigmoide (Qwen4)
// Atención con puerta (Qwen3.5): `doubled` es [rows, heads, 2·head_dim]; la primera mitad de
// cada cabeza es la consulta y la segunda la puerta. Y x <- x · sigmoide(gate).
void launch_split_query_gate(const half* doubled, half* query, half* gate,
                             int rows, int num_heads, int head_dim, cudaStream_t stream);
void launch_sigmoid_mul(half* x, const half* gate, size_t count, cudaStream_t stream);

// Qwen4 MoE (kernels/models/hyper_conn.cu): hyper-connections de n corrientes de D y la PLE de n-gramas.
// Norma RMS por grupos de `group` canales con un peso por canal de toda la fila (groups·group).
void launch_hc_rmsnorm(const half* x, const half* w, half* out, size_t rows, int group, int groups, float eps,
                       cudaStream_t stream);
// out [rows, n, D] <- x [rows, D] repetida en las n corrientes.
void launch_hc_expand(const half* x, half* out, size_t rows, int n, int D, cudaStream_t stream);
// En su sitio: mode 0, x <- silu(x·scale); mode 1, x <- 2·sigmoide(x·scale).
void launch_hc_act(half* x, size_t count, float scale, int mode, cudaStream_t stream);
// out [rows, D] <- media sobre las n corrientes de sigmoide(u) ⊙ hn, con u y hn [rows, n, D].
void launch_hc_mix(const half* hn, const half* u, half* out, size_t rows, int n, int D, cudaStream_t stream);
// H [rows, n, D] += w [rows, n] ⊗ y [rows, D].
void launch_hc_inject(half* H, const half* w, const half* y, size_t rows, int n, int D, cudaStream_t stream);

// Los enteros de la PLE, en un tensor INT32 en la GPU: ngram, cabezas por orden, eos, el token
// de imagen, los ngram multiplicadores de 64 bits (parte baja y alta), y por cabeza
// ((ngram-1)·cabezas por orden) su tamaño y después su desplazamiento en la tabla.
struct PleParams {
    static constexpr int kMaxNgram = 4;
    static size_t count(int ngram, int heads) { return 4 + 2 * size_t(ngram) + 2 * size_t(heads); }
};
// ids [L, heads] de las filas de la tabla para los L tokens; `hist` [ngram-1] en FP32 lleva la
// historia entre llamadas (id + 1, 0 si no hay) y se actualiza. Un eos la vacía.
void launch_ple_ngram(const int32_t* tokens, float* hist, const int32_t* params, int32_t* ids, int L,
                      cudaStream_t stream);
// out [count/row, row] <- las filas ids de `table` (puede estar en RAM o en un fichero
// mapeado), en FP16 o por bloques de 32: Q8_0 (q8_b32) o IQ4_NL (iq4nl_b32).
enum class PleTableFormat { FP16 = 0, Q8 = 1, IQ4NL = 2 };
// Con `ids` nulo, la fila i/row de `table` (las filas ya vienen en orden).
void launch_ple_lookup(const void* table, PleTableFormat format, const int32_t* ids, half* out, size_t count,
                       int row, cudaStream_t stream);
// Bytes de una fila de `row` pesos en ese formato.
size_t ple_row_bytes(PleTableFormat format, int row);
// La tabla en un fichero mapeado que la GPU no puede leer (Windows: ni HMM ni anclarla
// entera, que son 11 GB en el Qwen4 35B). Se esperan los ids, la CPU copia sus filas en
// orden a un búfer anclado pequeño y el kernel las lee de ahí. Sincroniza el stream: no
// cabe en un CUDA Graph.
class PleStaging {
public:
    PleStaging() = default;
    PleStaging(const PleStaging&) = delete;
    PleStaging& operator=(const PleStaging&) = delete;
    ~PleStaging();
    // Con `source`, las filas se leen con él en vez de copiarse de `table` (que puede ser nulo).
    void lookup(const void* table, FileRows* source, size_t table_rows, PleTableFormat format, const int32_t* ids, half* out,
                size_t count, int row, cudaStream_t stream);
    size_t calls() const { return calls_; }
    size_t rows() const { return rows_; }
    double seconds() const { return seconds_; }
private:
    void copy_mapped(const uint8_t* from, size_t table_rows, size_t n, size_t bytes);
    int32_t* ids_ = nullptr;
    uint8_t* rows_buffer_ = nullptr;
    size_t ids_capacity_ = 0, rows_capacity_ = 0;
    size_t calls_ = 0, rows_ = 0;
    double seconds_ = 0;
};
// out [rows, n, D] <- sigmoide(g) · v por corriente, con g = raíz con signo de (kn · qn) / √D.
void launch_ple_gate(const half* kn, const half* qn, const half* v, half* out, size_t rows, int n, int D,
                     cudaStream_t stream);

// QSA del Qwen4 (kernels/attention/qsa.cu). `qk` [filas, (heads + 1) · dim]: las consultas del indexador y su
// clave. qsa_index deja la consulta normalizada y rotada en q_out [filas, heads · dim] (FP32), la clave
// de cada fila en k_raw [posición, dim] y sus posiciones en tres ejes en pos_table [posición, 3].
// `rot` valores rotados (los de la atención del modelo); posiciones desde pos0 o *d_pos.
void launch_qsa_index(const half* qk, const half* q_norm, float* q_out, half* k_raw, int* pos_table, int rows,
                      int heads, int dim, int rot, int pos0, const int32_t* d_pos, const int32_t* positions3,
                      int axes3_limit, float theta, float scaling, float eps, cudaStream_t stream);
// Los grupos de `ratio` que se completan con las `rows` filas desde pos0: media, norma y rotación
// con la posición de su primer token, a c_out [grupo, dim] (FP32).
void launch_qsa_compress(const half* k_raw, const int* pos_table, const half* k_norm, float* c_out, int dim, int rot,
                         int ratio, int pos0, const int32_t* d_pos, int rows, int axes3_limit, float theta,
                         float scaling, float eps, cudaStream_t stream);
// Por fila, los `keep` grupos completos mejores: mask [filas, words] con [G, bits], G = 0 si se
// eligen todos. `scores` [score_rows, score_ld] de trabajo; las filas van de score_rows en score_rows.
// En el decode (una fila), `list` [keep + 2] recibe además [G, n, grupos elegidos en orden], o
// [0, 0] si se eligen todos: es lo que lee el flash decode. nullptr en el prefill.
void launch_qsa_select(const float* q, const float* c, float* scores, int score_rows, int score_ld, uint32_t* mask,
                       int* list, int rows, int heads, int dim, int ratio, int keep, int words, int pos0,
                       const int32_t* d_pos, cudaStream_t stream);

} // namespace kernels
} // namespace helios
