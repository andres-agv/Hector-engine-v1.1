// Lo que comparten los ficheros de expertos en la CPU (moe_cpu.cpp y moe_cpu_fp4.cpp).
#pragma once

#include "moe_cpu.hpp"

#include <immintrin.h>

#ifdef _MSC_VER
#define HELIOS_AVX2
#else
// Solo estas funciones usan AVX2; el resto sigue valiendo en cualquier x86-64-v2.
#define HELIOS_AVX2 __attribute__((target("avx2,fma,f16c")))
#endif

namespace helios {
namespace moe_cpu {

HELIOS_AVX2 inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

HELIOS_AVX2 inline void prefetch_ahead(const uint8_t* block) {
    for (int line = 0; line < 3; ++line) _mm_prefetch(reinterpret_cast<const char*>(block + 1024 + line * 64), _MM_HINT_T0);
}

// Una fila de nvfp4 o mxfp8 · entrada, sin el factor del experto.
HELIOS_AVX2 float row_nvfp4(const uint8_t* row, const Input& in);
HELIOS_AVX2 float row_mxfp8(const uint8_t* row, const Input& in);
// Una fila de hq31_g16 · entrada.
HELIOS_AVX2 float row_hq31g16(const uint8_t* block, const Input& in);

}  // namespace moe_cpu
}  // namespace helios
