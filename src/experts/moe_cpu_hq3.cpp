// Expertos hq31_g16 en la CPU: una fila · entrada, como el GEMV de la GPU (kernels/matmul/matmul_hq31.cu).
//
// Superbloque de 256 pesos en 120 bytes (convertidor, src/hqs/g16.rs): `d_scale`, `d_min` y
// `min_base` en FP16 (bytes 0-5), relleno (6-7), escala y mínimo de cada grupo de 16 en 4 bits
// (8-15 y 16-23; el grupo par en el nibble alto) y los 256 códigos de 3 bits (24-119, 3 bytes por
// cada 8, el primero en los bits bajos). Peso = q · d_scale · s / 105 + min_base + d_min · m / 15.
//
// Fila · x = Σ_g [d_scale · s_g / 105 · Σ q·x + (min_base + d_min · m_g / 15) · Σ x]. La primera
// parte va en enteros con la entrada en 16 bits: q · s llega a 105 y por 32.767 y 256 pesos son
// 8,8·10⁸, dentro de 32 bits. La segunda usa las sumas por grupo de la entrada en FP32.
#include "moe_cpu_avx2.hpp"

#include <cstring>

namespace helios {
namespace moe_cpu {

namespace {

constexpr int HQ31G16_BYTES = 120;

HELIOS_AVX2 inline float half_bits(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// Los 16 códigos de un grupo (6 bytes) a 16 enteros de 16 bits.
HELIOS_AVX2 inline __m256i unpack3_group(const uint8_t* p) {
    // 8 bytes bastan (lee 8); el código k está en los bits 3k a 3k+2.
    uint64_t bits;
    std::memcpy(&bits, p, 8);
    const __m256i lanes = _mm256_set1_epi64x(static_cast<long long>(bits));
    // Cada carril de 16 bits toma la pareja de bytes donde empieza su código.
    const __m256i pick = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3,
                                          3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6);
    const __m256i up = _mm256_setr_epi16(1 << 13, 1 << 10, 1 << 7, 1 << 12, 1 << 9, 1 << 6, 1 << 11, 1 << 8,
                                         1 << 13, 1 << 10, 1 << 7, 1 << 12, 1 << 9, 1 << 6, 1 << 11, 1 << 8);
    return _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(lanes, pick), up), 13);
}

}  // namespace

HELIOS_AVX2 float row_hq31g16(const uint8_t* block, const Input& in) {
    float total = 0.0f;
    for (int sb = 0; sb < in.columns / 256; ++sb, block += HQ31G16_BYTES) {
        prefetch_ahead(block);
        const int16_t* x = in.q.data() + size_t(sb) * 256;
        const float* gs = in.group_sum.data() + size_t(sb) * 16;
        alignas(32) float mins[16];
        __m256i sum = _mm256_setzero_si256();
        // Los dos últimos grupos se leen de una copia: unpack3_group lee 8 bytes y al final del bloque quedan 6.
        uint8_t tail[16] = {};
        std::memcpy(tail, block + 24 + 14 * 6, 12);
        for (int g = 0; g < 16; ++g) {
            const int shift = g % 2 == 0 ? 4 : 0;
            const int16_t s = int16_t((block[8 + g / 2] >> shift) & 15);
            mins[g] = float((block[16 + g / 2] >> shift) & 15);
            const uint8_t* codes = g >= 14 ? tail + (g - 14) * 6 : block + 24 + g * 6;
            const __m256i w = _mm256_mullo_epi16(unpack3_group(codes), _mm256_set1_epi16(s));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + g * 16))));
        }
        const __m256 g0 = _mm256_loadu_ps(gs), g1 = _mm256_loadu_ps(gs + 8);
        const float min_part = hsum(_mm256_fmadd_ps(_mm256_load_ps(mins), g0, _mm256_mul_ps(_mm256_load_ps(mins + 8), g1)));
        const float all = hsum(_mm256_add_ps(g0, g1));
        total += hsum(_mm256_cvtepi32_ps(sum)) * (half_bits(block) * (1.0f / 105.0f) * in.step[size_t(sb)]) +
                 half_bits(block + 4) * all + half_bits(block + 2) * (1.0f / 15.0f) * min_part;
    }
    return total;
}

}  // namespace moe_cpu
}  // namespace helios
