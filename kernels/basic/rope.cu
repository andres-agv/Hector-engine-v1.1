// kernels/basic/rope.cu
// ============================================================================
// ROPE — Rotary Position Embedding
// ============================================================================
//
// RoPE simple y proporcional (Gemma 4), con su variante de posición en la
// GPU para los CUDA Graphs, y el QK-norm + RoPE fusionado de Qwen3.
//

#include "kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace helios {
namespace kernels {

// ============================================================================
// ROPE — Rotary Position Embedding (unchanged)
// ============================================================================

__global__ void rope_kernel(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    int position_offset,
    float theta_base,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rotary = rotary_dim / 2;
    int total = batch_size * seq_len * num_heads * half_rotary;
    
    if (idx >= total) return;
    
    int pair = idx % half_rotary;
    int h = (idx / half_rotary) % num_heads;
    int s = (idx / (half_rotary * num_heads)) % seq_len;
    int b = idx / (half_rotary * num_heads * seq_len);
    
    float pos = (float)(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(rotary_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);
    
    int base_idx = b * seq_len * num_heads * head_dim + 
                   s * num_heads * head_dim + 
                   h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + half_rotary;
    
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    
    float y0 = x0 * cos_val - x1 * sin_val;
    float y1 = x0 * sin_val + x1 * cos_val;
    
    qk[i0] = __float2half(y0);
    qk[i1] = __float2half(y1);
}

// Device-pointer version: reads position_offset from device memory
// Used by CUDA Graphs (capture-once, replay-many)
__global__ void rope_kernel_dp(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rotary_dim,
    const int32_t* __restrict__ d_position_offset,
    float theta_base,
    float scaling_factor
) {
    int position_offset = *d_position_offset;
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_rotary = rotary_dim / 2;
    int total = batch_size * seq_len * num_heads * half_rotary;
    
    if (idx >= total) return;
    
    int pair = idx % half_rotary;
    int h = (idx / half_rotary) % num_heads;
    int s = (idx / (half_rotary * num_heads)) % seq_len;
    int b = idx / (half_rotary * num_heads * seq_len);
    
    float pos = (float)(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(rotary_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);
    
    int base_idx = b * seq_len * num_heads * head_dim + 
                   s * num_heads * head_dim + 
                   h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + half_rotary;
    
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    
    float y0 = x0 * cos_val - x1 * sin_val;
    float y1 = x0 * sin_val + x1 * cos_val;
    
    qk[i0] = __float2half(y0);
    qk[i1] = __float2half(y1);
}

// Gemma 4 proportional RoPE keeps a head_dim-sized frequency vector. Only the
// first `proportion * head_dim / 2` angles are non-zero, but rotation pairs are
// still formed across the two halves of the full head.
template <bool DEVICE_POSITION>
__global__ void rope_proportional_kernel(
    half* __restrict__ qk,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    int rope_angles,
    int position_offset,
    const int32_t* __restrict__ d_position_offset,
    float theta_base,
    float scaling_factor
) {
    if constexpr (DEVICE_POSITION) position_offset = *d_position_offset;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len * num_heads * rope_angles;
    if (idx >= total) return;

    int pair = idx % rope_angles;
    int h = (idx / rope_angles) % num_heads;
    int s = (idx / (rope_angles * num_heads)) % seq_len;
    int b = idx / (rope_angles * num_heads * seq_len);

    float pos = float(s + position_offset) / scaling_factor;
    float freq = 1.0f / powf(theta_base, float(2 * pair) / float(head_dim));
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    int base_idx = b * seq_len * num_heads * head_dim +
                   s * num_heads * head_dim + h * head_dim;
    int i0 = base_idx + pair;
    int i1 = base_idx + pair + head_dim / 2;
    float x0 = __half2float(qk[i0]);
    float x1 = __half2float(qk[i1]);
    qk[i0] = __float2half(x0 * cos_val - x1 * sin_val);
    qk[i1] = __float2half(x0 * sin_val + x1 * cos_val);
}

// ============================================================================
// QK-NORM + ROPE FUSED (Qwen3)
// ============================================================================
// Fusiona 4 kernels por capa (rmsnorm(q), rmsnorm(k), rope(q), rope(k)) en 1.
// Grid: batch*seq*(H+KVH) bloques; cada bloque procesa un head completo:
// RMSNorm por-head sobre HD elementos → shared → RoPE → writeback.

// Con WRITE_CACHE la K normalizada+rotada se escribe DIRECTAMENTE en el cache
// y la V se copia de paso, ahorrando el lanzamiento de kv_cache_update. Los
// bloques pasan de H+KVH a H+2*KVH: los ultimos KVH solo copian V.
template<bool DEVICE_POS, bool WRITE_CACHE>
__global__ void qk_norm_rope_kernel(
    half* __restrict__ q,               // [B, S, H*HD]
    half* __restrict__ k,               // [B, S, KVH*HD]
    const half* __restrict__ q_norm_w,  // [HD]
    const half* __restrict__ k_norm_w,  // [HD]
    int batch_size,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int position_offset,
    const int32_t* __restrict__ d_position_offset,
    float eps,
    float theta_base,
    float scaling_factor,
    const half* __restrict__ v_in,      // solo si WRITE_CACHE
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int max_seq_len,
    // Qwen3.5 con imágenes: posición de cada fila en tres ejes (tiempo, fila, columna),
    // [seq_len, 3]. Cada frecuencia usa un eje por turnos. Sin esto, la posición es el
    // puesto en la caché, que deja de valer en cuanto hay una imagen en el contexto.
    const int32_t* __restrict__ positions3,
    // Frecuencias de este índice en adelante van al eje del tiempo (Qwen3-VL: 3 · la sección de
    // alto, 60 de 64); por debajo, el eje i % 3. Qwen3.5 lo reparte todo por turnos.
    int axes3_limit
) {
    const int total_heads = num_heads + (WRITE_CACHE ? 2 * num_kv_heads : num_kv_heads);
    const int blk = blockIdx.x;
    const int head = blk % total_heads;
    const int s = (blk / total_heads) % seq_len;
    const int b = blk / (total_heads * seq_len);
    if (b >= batch_size) return;

    const int offset_now = DEVICE_POS ? *d_position_offset : position_offset;

    // Bloques de cola: copiar V al cache y salir. No lleva norma ni rope.
    if (WRITE_CACHE && head >= num_heads + num_kv_heads) {
        const int kvh = head - num_heads - num_kv_heads;
        const int pos = offset_now + s;
        if (pos >= max_seq_len) return;
        const half* src = v_in + ((size_t)(b * seq_len + s) * num_kv_heads + kvh) * head_dim;
        half* dst = v_cache + ((size_t)(b * max_seq_len + pos) * num_kv_heads + kvh) * head_dim;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) dst[i] = src[i];
        return;
    }

    // OJO: origen y destino son distintos cuando la K va al cache. El paso 1
    // lee de src; el paso 3 escribe en dst.
    const bool is_q = head < num_heads;
    const half* src = is_q
        ? q + ((size_t)(b * seq_len + s) * num_heads + head) * head_dim
        : k + ((size_t)(b * seq_len + s) * num_kv_heads + (head - num_heads)) * head_dim;
    half* base;
    if (is_q || !WRITE_CACHE) {
        base = const_cast<half*>(src);
    } else {
        const int pos = offset_now + s;
        if (pos >= max_seq_len) return;
        base = k_cache + ((size_t)(b * max_seq_len + pos) * num_kv_heads + (head - num_heads)) * head_dim;
    }
    const half* w = is_q ? q_norm_w : k_norm_w;

    extern __shared__ float s_v[];  // [head_dim] valores normalizados
    __shared__ float s_red[32];

    // Paso 1: suma de cuadrados (valores crudos quedan en shared)
    float ssq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __half2float(src[i]);
        s_v[i] = v;
        ssq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_down_sync(0xFFFFFFFF, ssq, o);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ssq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int wi = 0; wi < (int)(blockDim.x >> 5); wi++) t += s_red[wi];
        s_red[0] = t;
    }
    __syncthreads();
    const float rms_inv = rsqrtf(s_red[0] / float(head_dim) + eps);

    // Paso 2: normalizar con peso
    __syncthreads();  // s_v estable antes de reescribir
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        s_v[i] = s_v[i] * rms_inv * __half2float(w[i]);
    }
    __syncthreads();

    // Paso 3: RoPE + writeback
    const int offset = offset_now;
    const int half_rot = rotary_dim / 2;
    const float pos = (float)(s + offset) / scaling_factor;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i < half_rot) {
            float freq = 1.0f / powf(theta_base, float(2 * i) / float(rotary_dim));
            const float at = positions3 ? float(positions3[s * 3 + (i < axes3_limit ? i % 3 : 0)]) / scaling_factor : pos;
            float angle = at * freq;
            float c = cosf(angle);
            float sn = sinf(angle);
            float x0 = s_v[i];
            float x1 = s_v[i + half_rot];
            base[i] = __float2half(x0 * c - x1 * sn);
            base[i + half_rot] = __float2half(x0 * sn + x1 * c);
        } else if (i >= rotary_dim) {
            base[i] = __float2half(s_v[i]);
        }
        // i ∈ [half_rot, rotary_dim): lo escribe su pareja (i - half_rot)
    }
}

void launch_qk_norm_rope_fp16(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    qk_norm_rope_kernel<false, false><<<num_blocks, block_size, smem, stream>>>(
        q, k, q_norm_w, k_norm_w, batch_size, seq_len,
        num_heads, num_kv_heads, head_dim, rotary_dim,
        position_offset, nullptr, eps, theta, scaling_factor,
        nullptr, nullptr, nullptr, 0, positions3, axes3_limit);
}

void launch_qk_norm_rope_fp16_dp(
    half* q, half* k, const half* q_norm_w, const half* k_norm_w,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, const int32_t* d_position_offset, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    qk_norm_rope_kernel<true, false><<<num_blocks, block_size, smem, stream>>>(
        q, k, q_norm_w, k_norm_w, batch_size, seq_len,
        num_heads, num_kv_heads, head_dim, rotary_dim,
        0, d_position_offset, eps, theta, scaling_factor,
        nullptr, nullptr, nullptr, 0, positions3, axes3_limit);
}

// Variante fusionada: ademas de normar y rotar, escribe K y V en el cache.
// Ahorra un lanzamiento de kv_cache_update por capa (medido en 151 us/token
// sobre Qwen3-4B, un 1,5% del decode).
void launch_qk_norm_rope_kv_fp16(
    half* q, half* k, const half* v, const half* q_norm_w, const half* k_norm_w,
    half* k_cache, half* v_cache,
    int batch_size, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, int position_offset,
    const int32_t* d_position_offset, int max_seq_len, float eps,
    float theta, float scaling_factor, cudaStream_t stream, const int32_t* positions3, int axes3_limit
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int num_blocks = batch_size * seq_len * (num_heads + 2 * num_kv_heads);
    int block_size = 128;
    size_t smem = head_dim * sizeof(float);
    if (d_position_offset) {
        qk_norm_rope_kernel<true, true><<<num_blocks, block_size, smem, stream>>>(
            q, k, q_norm_w, k_norm_w, batch_size, seq_len,
            num_heads, num_kv_heads, head_dim, rotary_dim,
            0, d_position_offset, eps, theta, scaling_factor,
            v, k_cache, v_cache, max_seq_len, positions3, axes3_limit);
    } else {
        qk_norm_rope_kernel<false, true><<<num_blocks, block_size, smem, stream>>>(
            q, k, q_norm_w, k_norm_w, batch_size, seq_len,
            num_heads, num_kv_heads, head_dim, rotary_dim,
            position_offset, nullptr, eps, theta, scaling_factor,
            v, k_cache, v_cache, max_seq_len, positions3, axes3_limit);
    }
    launch_kv_round(k_cache, v_cache, seq_len, num_kv_heads, head_dim, max_seq_len, position_offset, d_position_offset, stream);
}


void launch_rope_inplace_fp16(
    half* qk,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int rotary_dim, int position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int half_rotary = rotary_dim / 2;
    int block_size = 256;
    
    int total = batch_size * seq_len * num_heads * half_rotary;
    int num_blocks = (total + block_size - 1) / block_size;
    
    rope_kernel<<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rotary_dim,
        position_offset, theta, scaling_factor
    );
}

// Device-pointer version for CUDA Graphs
void launch_rope_inplace_fp16_dp(
    half* qk,
    int batch_size, int seq_len, int num_heads,
    int head_dim, int rotary_dim, const int32_t* d_position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (rotary_dim <= 0) rotary_dim = head_dim;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int half_rotary = rotary_dim / 2;
    int block_size = 256;
    
    int total = batch_size * seq_len * num_heads * half_rotary;
    int num_blocks = (total + block_size - 1) / block_size;
    
    rope_kernel_dp<<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rotary_dim,
        d_position_offset, theta, scaling_factor
    );
}

void launch_rope_proportional_inplace_fp16(
    half* qk,
    int batch_size, int seq_len, int num_heads, int head_dim,
    float rotary_proportion, int position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (head_dim <= 0 || (head_dim & 1) != 0) return;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int rope_angles = int(rotary_proportion * float(head_dim) / 2.0f);
    rope_angles = max(0, min(rope_angles, head_dim / 2));
    if (rope_angles == 0) return;
    int total = batch_size * seq_len * num_heads * rope_angles;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    rope_proportional_kernel<false><<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rope_angles,
        position_offset, nullptr, theta, scaling_factor
    );
}

void launch_rope_proportional_inplace_fp16_dp(
    half* qk,
    int batch_size, int seq_len, int num_heads, int head_dim,
    float rotary_proportion, const int32_t* d_position_offset,
    float theta, float scaling_factor, cudaStream_t stream
) {
    if (head_dim <= 0 || (head_dim & 1) != 0 || d_position_offset == nullptr) return;
    if (scaling_factor <= 0.0f) scaling_factor = 1.0f;
    int rope_angles = int(rotary_proportion * float(head_dim) / 2.0f);
    rope_angles = max(0, min(rope_angles, head_dim / 2));
    if (rope_angles == 0) return;
    int total = batch_size * seq_len * num_heads * rope_angles;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;
    rope_proportional_kernel<true><<<num_blocks, block_size, 0, stream>>>(
        qk, batch_size, seq_len, num_heads, head_dim, rope_angles,
        0, d_position_offset, theta, scaling_factor
    );
}

} // namespace kernels
} // namespace helios
