// Filas de expertos en NVFP4 y MXFP8 (los de Inkling 2) en la CPU. El formato está en kernels/moe/moe_fp4.cu:
// los códigos de toda la fila y detrás sus escalas, en tramos de 32 pesos.

#include "moe_cpu_avx2.hpp"

#include <array>
#include <cmath>

namespace helios {
namespace moe_cpu {
namespace {

// Las 256 escalas E4M3, por dos: los códigos E2M1 van como enteros, también doblados.
const std::array<float, 256>& half_e4m3() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            const int e = b >> 3 & 15, m = b & 7;
            const float v = e == 0 ? float(m) * 0.001953125f : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
            t[size_t(b)] = 0.5f * (b & 0x80 ? -v : v);
        }
        return t;
    }();
    return table;
}

}  // namespace

HELIOS_AVX2 float row_nvfp4(const uint8_t* row, const Input& in) {
    const __m256i e2m1 = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                          0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i low = _mm_set1_epi8(15);
    const float* scale = half_e4m3().data();
    const uint8_t* scales = row + in.columns / 2;
    __m256 acc = _mm256_setzero_ps();
    for (int chunk = 0; chunk < in.columns / 32; ++chunk) {
        if (chunk % 8 == 0) prefetch_ahead(row + chunk * 16);
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + chunk * 16));
        const __m128i even = _mm_and_si128(packed, low), odd = _mm_and_si128(_mm_srli_epi16(packed, 4), low);
        const __m256i codes = _mm256_shuffle_epi8(
            e2m1, _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(even, odd)), _mm_unpackhi_epi8(even, odd), 1));
        const int16_t* x = in.q.data() + size_t(chunk) * 32;
        // 12 · 32767 · 2 por pareja: cabe de sobra en 32 bits.
        const __m256i a = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(codes)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x)));
        const __m256i b = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(codes, 1)),
                                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 16)));
        const float step = in.step[size_t(chunk / 8)];
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(scale[scales[chunk * 2]] * step), acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b), _mm256_set1_ps(scale[scales[chunk * 2 + 1]] * step), acc);
    }
    return hsum(acc);
}

HELIOS_AVX2 float row_mxfp8(const uint8_t* row, const Input& in) {
    const uint8_t* scales = row + in.columns;
    const __m128i sign = _mm_set1_epi16(0x80), magnitude = _mm_set1_epi16(0x7F);
    __m256 acc = _mm256_setzero_ps();
    for (int chunk = 0; chunk < in.columns / 32; ++chunk) {
        if (chunk % 4 == 0) prefetch_ahead(row + chunk * 32);
        const float* x = in.x.data() + size_t(chunk) * 32;
        __m256 part = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            // Un E4M3 colocado en un FP16 vale lo mismo entre 2^8, subnormales incluidos.
            const __m128i c = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + chunk * 32 + i)));
            const __m128i half = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(c, sign), 8), _mm_slli_epi16(_mm_and_si128(c, magnitude), 7));
            part = _mm256_fmadd_ps(_mm256_cvtph_ps(half), _mm256_loadu_ps(x + i), part);
        }
        // E8M0: 2^(b - 127), y 0 es cero, como en la tarjeta.
        const int b = scales[chunk];
        const __m128 power = _mm_castsi128_ps(_mm_cvtsi32_si128(b << 23));
        acc = _mm256_fmadd_ps(part, _mm256_mul_ps(_mm256_set1_ps(256.0f), _mm256_broadcastss_ps(power)), acc);
    }
    return hsum(acc);
}

}  // namespace moe_cpu
}  // namespace helios
