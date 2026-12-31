// Kernels de Wan 2.2: el transformer de difusión (src/diffusion/wan22/wan22_dit.cpp) y su codificador de texto, un
// UMT5-XXL (src/diffusion/wan22/wan22_text_encoder.cpp). El residuo de los dos va en FP32: el del UMT5 llega a 4e5.
#include "kernels_wan22.hpp"

#include <algorithm>
#include <stdexcept>

namespace helios {
namespace kernels {
namespace {

constexpr int kThreads = 256;
constexpr float kFp16Room = 16384.0f;   // un cuarto del máximo de FP16

int grid_for(size_t count) { return int(std::min<size_t>((count + kThreads - 1) / kThreads, 4096)); }

template <bool MAX>
__device__ __forceinline__ float reduce(float v, float* shared) {
    const auto join = [](float a, float b) { return MAX ? fmaxf(a, b) : a + b; };
    for (int o = 16; o > 0; o >>= 1) v = join(v, __shfl_xor_sync(0xffffffff, v, o));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? shared[threadIdx.x] : (MAX ? -INFINITY : 0.0f);
    if (warp == 0) for (int o = 16; o > 0; o >>= 1) v = join(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    const float total = shared[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// Una fila por bloque en todos los que normalizan.
__global__ void rmsnorm_f32_kernel(const float* __restrict__ x, const half* __restrict__ weight, half* __restrict__ out, int width,
                                   float eps) {
    __shared__ float shared[32];
    const float* row = x + size_t(blockIdx.x) * width;
    half* o = out + size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) sum += row[c] * row[c];
    const float inv = rsqrtf(reduce<false>(sum, shared) / width + eps);
    for (int c = threadIdx.x; c < width; c += blockDim.x) o[c] = __float2half(row[c] * inv * __half2float(weight[c]));
}

__global__ void qk_norm_kernel(half* __restrict__ x, const half* __restrict__ bias, const half* __restrict__ weight,
                               const float* __restrict__ cos_table, const float* __restrict__ sin_table, int width, int head_dim,
                               float eps) {
    __shared__ float shared[32];
    half* row = x + size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const float v = __half2float(row[c]) + __half2float(bias[c]);
        sum += v * v;
    }
    const float inv = rsqrtf(reduce<false>(sum, shared) / width + eps);
    const float* co = cos_table ? cos_table + size_t(blockIdx.x) * head_dim : nullptr;
    const float* si = cos_table ? sin_table + size_t(blockIdx.x) * head_dim : nullptr;
    for (int c = 2 * threadIdx.x; c < width; c += 2 * blockDim.x) {
        float a = (__half2float(row[c]) + __half2float(bias[c])) * inv * __half2float(weight[c]);
        float b = (__half2float(row[c + 1]) + __half2float(bias[c + 1])) * inv * __half2float(weight[c + 1]);
        if (co) {
            const int d = c % head_dim;
            const float ra = a * co[d] - b * si[d];
            b = b * co[d] + a * si[d];
            a = ra;
        }
        row[c] = __float2half(a);
        row[c + 1] = __float2half(b);
    }
}

__global__ void ln_affine_kernel(const float* __restrict__ x, const half* __restrict__ weight, const half* __restrict__ bias,
                                 half* __restrict__ out, int width, float eps) {
    __shared__ float shared[32];
    const float* row = x + size_t(blockIdx.x) * width;
    half* o = out + size_t(blockIdx.x) * width;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) sum += row[c];
    const float mean = reduce<false>(sum, shared) / width;
    float var = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) { const float d = row[c] - mean; var += d * d; }
    const float inv = rsqrtf(reduce<false>(var, shared) / width + eps);
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        o[c] = __float2half((row[c] - mean) * inv * __half2float(weight[c]) + __half2float(bias[c]));
}

__global__ void gelu_bias_kernel(half* __restrict__ x, const half* __restrict__ bias, size_t count, int width) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x)
        x[i] = __float2half(gelu_tanh(__half2float(x[i]) + __half2float(bias[i % width])));
}

__global__ void add_kernel(float* __restrict__ h, const half* __restrict__ y16, const float* __restrict__ y32,
                           const float* __restrict__ row_scale, const half* __restrict__ bias, size_t count, int width) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        float y = y16 ? __half2float(y16[i]) : y32[i];
        if (row_scale) y *= row_scale[i / width];
        if (bias) y += __half2float(bias[i % width]);
        h[i] += y;
    }
}

__global__ void geglu_scale_kernel(const float* __restrict__ gate, const float* __restrict__ up, half* __restrict__ out,
                                   float* __restrict__ row_scale, int width) {
    __shared__ float shared[32];
    const size_t at = size_t(blockIdx.x) * width;
    float peak = 0.0f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) peak = fmaxf(peak, fabsf(gelu_tanh(gate[at + c]) * up[at + c]));
    peak = reduce<true>(peak, shared);
    const float scale = peak > kFp16Room ? exp2f(ceilf(log2f(peak / kFp16Room))) : 1.0f;
    const float inv = 1.0f / scale;
    for (int c = threadIdx.x; c < width; c += blockDim.x) out[at + c] = __float2half(gelu_tanh(gate[at + c]) * up[at + c] * inv);
    if (threadIdx.x == 0) row_scale[blockIdx.x] = scale;
}

// Una consulta de una cabeza por bloque.
__global__ void text_attention_kernel(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                                      const uint8_t* __restrict__ buckets, const half* __restrict__ rel_bias, half* __restrict__ out,
                                      int n, int heads, int head_dim) {
    __shared__ float shared[32];
    __shared__ float p[kWanTextMax];
    const int row = blockIdx.x, h = blockIdx.y;
    const size_t width = size_t(heads) * head_dim;
    const half* query = q + row * width + h * head_dim;
    float peak = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const half* key = k + j * width + h * head_dim;
        float s = __half2float(rel_bias[buckets[size_t(row) * n + j] * heads + h]);
        for (int d = 0; d < head_dim; ++d) s += __half2float(query[d]) * __half2float(key[d]);
        p[j] = s;
        peak = fmaxf(peak, s);
    }
    peak = reduce<true>(peak, shared);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += p[j] = expf(p[j] - peak);
    const float inv = 1.0f / reduce<false>(sum, shared);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float o = 0.0f;
        for (int j = 0; j < n; ++j) o += p[j] * __half2float(v[j * width + h * head_dim + d]);
        out[row * width + h * head_dim + d] = __float2half(o * inv);
    }
}

__global__ void euler_kernel(float* __restrict__ latents, half* __restrict__ latents16, const half* __restrict__ velocity, float dt,
                             size_t count, int channels, int patch) {
    const int width = channels * patch;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        const int at = int(i % width), c = at / patch, p = at % patch;
        const float x = latents[i] + dt * __half2float(velocity[i - at + p * channels + c]);
        latents[i] = x;
        latents16[i] = __float2half(x);
    }
}

}  // namespace

void launch_wan_rmsnorm_f32(const float* x, const half* weight, half* out, int rows, int width, float eps, cudaStream_t stream) {
    if (rows > 0) rmsnorm_f32_kernel<<<rows, kThreads, 0, stream>>>(x, weight, out, width, eps);
}

void launch_wan_qk_norm(half* x, const half* bias, const half* weight, const float* cos_table, const float* sin_table, int rows,
                        int width, int head_dim, float eps, cudaStream_t stream) {
    if (rows > 0) qk_norm_kernel<<<rows, kThreads, 0, stream>>>(x, bias, weight, cos_table, sin_table, width, head_dim, eps);
}

void launch_wan_ln_affine(const float* x, const half* weight, const half* bias, half* out, int rows, int width, float eps,
                          cudaStream_t stream) {
    if (rows > 0) ln_affine_kernel<<<rows, kThreads, 0, stream>>>(x, weight, bias, out, width, eps);
}

void launch_wan_gelu_bias(half* x, const half* bias, size_t count, int width, cudaStream_t stream) {
    if (count) gelu_bias_kernel<<<grid_for(count), kThreads, 0, stream>>>(x, bias, count, width);
}

void launch_wan_add(float* h, const half* y16, const float* y32, const float* row_scale, const half* bias, size_t count, int width,
                    cudaStream_t stream) {
    if (count) add_kernel<<<grid_for(count), kThreads, 0, stream>>>(h, y16, y32, row_scale, bias, count, width);
}

void launch_wan_geglu_scale(const float* gate, const float* up, half* out, float* row_scale, int rows, int width,
                            cudaStream_t stream) {
    if (rows > 0) geglu_scale_kernel<<<rows, kThreads, 0, stream>>>(gate, up, out, row_scale, width);
}

void launch_wan_text_attention(const half* q, const half* k, const half* v, const uint8_t* buckets, const half* rel_bias, half* out,
                               int n, int heads, int head_dim, cudaStream_t stream) {
    if (n > kWanTextMax) throw std::runtime_error("UMT5: más tokens de los que admite la atención");
    if (n > 0) text_attention_kernel<<<dim3(n, heads), 64, 0, stream>>>(q, k, v, buckets, rel_bias, out, n, heads, head_dim);
}

void launch_wan_euler(float* latents, half* latents16, const half* velocity, float dt, size_t count, int channels, int patch,
                      cudaStream_t stream) {
    if (count) euler_kernel<<<grid_for(count), kThreads, 0, stream>>>(latents, latents16, velocity, dt, count, channels, patch);
}

}  // namespace kernels
}  // namespace helios
