// kernels/models/glimmer_vision.cu
// La torre de visión de Muse Glimmer 1.5 (src/glimmer/glimmer_vision.hpp). Las matrices van por cuBLAS y la atención, por
// el kernel flash sin máscara de cabezas de 128; aquí va lo demás: descomprimir los pesos, las normas sobre el residuo
// FP32, el reparto en cabezas con la RoPE de dos ejes y los cambios de orden.

#include "kernels_glimmer.hpp"

namespace helios {
namespace kernels {
namespace {

constexpr int THREADS = 256;
constexpr int GROUP = 32;    // pesos por bloque
constexpr int PADDED = 128;  // ancho de cabeza del kernel de atención

unsigned blocks_for(size_t count) { return unsigned((count + THREADS - 1) / THREADS); }

// Como el fabricante, que redondea cada peso a BF16 (al par).
__device__ __forceinline__ float bf16(float v) {
    const uint32_t bits = __float_as_uint(v);
    return __uint_as_float((bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u);
}

// q4a_b32: {escala, mínimo} FP16 y 16 B de códigos. q8_b32: escala FP16 y 32 códigos i8.
__global__ void dequant_kernel(const uint8_t* __restrict__ w, half* __restrict__ out, size_t count, bool four) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const int c = int(i % GROUP);
    const uint8_t* block = w + i / GROUP * (four ? 20 : 34);
    const float scale = __half2float(*reinterpret_cast<const half*>(block));
    float v;
    if (four) {
        const uint8_t pair = block[4 + c / 2];
        v = float(c & 1 ? pair >> 4 : pair & 15) * scale + __half2float(*reinterpret_cast<const half*>(block + 2));
    } else {
        v = float(reinterpret_cast<const int8_t*>(block)[2 + c]) * scale;
    }
    out[i] = __float2half(bf16(v));
}

__global__ void bias_gelu_kernel(half* x, const half* __restrict__ bias, size_t count, int width) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const float v = __half2float(x[i]) + (bias ? __half2float(bias[i % width]) : 0.0f);
    x[i] = __float2half(0.5f * v * (1.0f + erff(v * 0.7071067812f)));
}

__global__ void residual_kernel(float* __restrict__ residual, const half* __restrict__ y, const half* __restrict__ bias, size_t count,
                                int width, float scale) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    residual[i] += __half2float(y[i]) * scale + __half2float(bias[i % width]);
}

// LayerNorm de cada fila, con un bloque por fila.
__global__ void norm_kernel(const float* __restrict__ x, const half* __restrict__ weight, const half* __restrict__ bias, half* __restrict__ out,
                            int width, float eps) {
    __shared__ float shared[THREADS / 32];
    const size_t at = size_t(blockIdx.x) * width;
    const auto total = [&](float sum) {
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = sum;
        __syncthreads();
        sum = 0.0f;
        for (int w = 0; w < THREADS / 32; w++) sum += shared[w];
        return sum;
    };
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += THREADS) sum += x[at + c];
    const float mean = total(sum) / width;
    sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += THREADS) { const float d = x[at + c] - mean; sum += d * d; }
    const float inv = rsqrtf(total(sum) / width + eps);
    for (int c = threadIdx.x; c < width; c += THREADS)
        out[at + c] = __float2half((x[at + c] - mean) * inv * __half2float(weight[c]) + __half2float(bias[c]));
}

// [filas, cabezas · dim] + sesgo → [filas, cabezas, 128], con ceros detrás de dim. Con `positions` (columna y fila de cada
// puesto) gira los pares (j, j + dim/2): la primera mitad de los ángulos con la columna y la otra con la fila.
__global__ void heads_kernel(const half* __restrict__ x, const half* __restrict__ bias, const int32_t* __restrict__ positions,
                             half* __restrict__ out, size_t count, int heads, int dim, float theta) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const int c = int(i % PADDED), head = int(i / PADDED % heads), half_dim = dim / 2;
    const size_t row = i / (size_t(PADDED) * heads);
    if (c >= dim) { out[i] = __float2half(0.0f); return; }
    const auto at = [&](int column) { return __half2float(x[row * heads * dim + head * dim + column]) + __half2float(bias[head * dim + column]); };
    if (!positions) { out[i] = __float2half(at(c)); return; }
    const int j = c % half_dim, quarter = half_dim / 2;
    const float angle = float(positions[2 * row + (j >= quarter)]) * powf(theta, -float(j % quarter) / float(quarter));
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    out[i] = __float2half(c < half_dim ? at(c) * cosine - at(c + half_dim) * sine : at(c) * cosine + at(c - half_dim) * sine);
}

__global__ void unpad_kernel(const half* __restrict__ x, half* __restrict__ out, size_t count, int dim) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i < count) out[i] = x[i / dim * PADDED + i % dim];
}

// out[t, c·tomas + s] = x[orden[t·tomas + s], c]: con una toma, cambia el orden de las filas; con cuatro, junta los cuatro
// parches de cada token, intercalados.
template <typename T>
__global__ void gather_kernel(const T* __restrict__ x, const int32_t* __restrict__ order, T* __restrict__ out, size_t count, int width, int taps) {
    const size_t i = size_t(blockIdx.x) * THREADS + threadIdx.x;
    if (i >= count) return;
    const size_t row = i / (size_t(width) * taps);
    const int c = int(i % (size_t(width) * taps));
    out[i] = x[size_t(order[row * taps + c % taps]) * width + c / taps];
}

}  // namespace

void launch_glimmer_vision_dequant(const uint8_t* weights, bool four_bits, half* out, int rows, int columns, cudaStream_t stream) {
    const size_t count = size_t(rows) * columns;
    dequant_kernel<<<blocks_for(count), THREADS, 0, stream>>>(weights, out, count, four_bits);
}

void launch_glimmer_vision_bias_gelu(half* x, const half* bias, int rows, int width, cudaStream_t stream) {
    const size_t count = size_t(rows) * width;
    bias_gelu_kernel<<<blocks_for(count), THREADS, 0, stream>>>(x, bias, count, width);
}

void launch_glimmer_vision_residual(float* residual, const half* y, const half* bias, int rows, int width, float scale, cudaStream_t stream) {
    const size_t count = size_t(rows) * width;
    residual_kernel<<<blocks_for(count), THREADS, 0, stream>>>(residual, y, bias, count, width, scale);
}

void launch_glimmer_vision_norm(const float* x, const half* weight, const half* bias, half* out, int rows, int width, float eps,
                                cudaStream_t stream) {
    norm_kernel<<<rows, THREADS, 0, stream>>>(x, weight, bias, out, width, eps);
}

void launch_glimmer_vision_heads(const half* x, const half* bias, const int32_t* positions, half* out, int rows, int heads, int dim,
                                 float theta, cudaStream_t stream) {
    const size_t count = size_t(rows) * heads * PADDED;
    heads_kernel<<<blocks_for(count), THREADS, 0, stream>>>(x, bias, positions, out, count, heads, dim, theta);
}

void launch_glimmer_vision_unpad(const half* x, half* out, int rows, int heads, int dim, cudaStream_t stream) {
    const size_t count = size_t(rows) * heads * dim;
    unpad_kernel<<<blocks_for(count), THREADS, 0, stream>>>(x, out, count, dim);
}

void launch_glimmer_vision_gather(const half* x, const int32_t* order, half* out, int rows, int width, int taps, cudaStream_t stream) {
    const size_t count = size_t(rows) * width * taps;
    gather_kernel<<<blocks_for(count), THREADS, 0, stream>>>(x, order, out, count, width, taps);
}

}  // namespace kernels
}  // namespace helios
