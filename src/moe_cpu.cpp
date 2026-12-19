#include "moe_cpu.hpp"

#include "cpu_pool.hpp"
#include "moe_cpu_avx2.hpp"

#include <algorithm>
#include <cstring>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace helios {
namespace moe_cpu {
namespace {

constexpr int HQ44_BYTES = 152, HQ52_BYTES = 184;
constexpr int ROWS_PER_TASK = 64;

HELIOS_AVX2 inline float half_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// 16 campos de 5 bits seguidos (10 bytes, pero lee 16) a 16 enteros de 16 bits.
HELIOS_AVX2 inline __m256i unpack5(const uint8_t* p) {
    const __m256i raw = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    const __m256i pick = _mm256_setr_epi8(0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5,
                                          5, 6, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 8, 9, 9, 10);
    // El campo k empieza en el bit (5k mod 8) de su pareja de bytes: sube hasta arriba y baja 11.
    const __m256i up = _mm256_setr_epi16(1 << 11, 1 << 6, 1 << 9, 1 << 4, 1 << 7, 1 << 10, 1 << 5, 1 << 8,
                                         1 << 11, 1 << 6, 1 << 9, 1 << 4, 1 << 7, 1 << 10, 1 << 5, 1 << 8);
    return _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, pick), up), 11);
}

HELIOS_AVX2 float row_hq44(const uint8_t* block, const Input& in) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i low = _mm256_set1_epi8(15);
    for (int sb = 0; sb < in.columns / 256; ++sb, block += HQ44_BYTES) {
        prefetch_ahead(block);
        alignas(32) int16_t scale[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(scale), unpack5(block + 4));
        const __m256i mins = unpack5(block + 14);
        const int16_t* x = in.q.data() + size_t(sb) * 256;
        __m256i sum = _mm256_setzero_si256();
        for (int g = 0; g < 16; g += 2) {
            const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 24 + g * 8));
            const __m256i both = _mm256_and_si256(
                _mm256_inserti128_si256(_mm256_castsi128_si256(packed), _mm_srli_epi16(packed, 4), 1), low);
            const __m128i lo = _mm256_castsi256_si128(both), hi = _mm256_extracti128_si256(both, 1);
            const __m256i w0 = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi)), _mm256_set1_epi16(scale[g]));
            const __m256i w1 = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_unpackhi_epi8(lo, hi)), _mm256_set1_epi16(scale[g + 1]));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + g * 16))));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + g * 16 + 16))));
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(half_at(block) * in.step[size_t(sb)]), acc);
        const float* gs = in.group_sum.data() + size_t(sb) * 16;
        __m256 offset = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(mins))), _mm256_loadu_ps(gs));
        offset = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(mins, 1))),
                                 _mm256_loadu_ps(gs + 8), offset);
        acc = _mm256_fnmadd_ps(offset, _mm256_set1_ps(half_at(block + 2)), acc);
    }
    return hsum(acc);
}

HELIOS_AVX2 float row_hq52(const uint8_t* block, const Input& in) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i center = _mm256_set1_epi16(16);
    for (int sb = 0; sb < in.columns / 256; ++sb, block += HQ52_BYTES) {
        prefetch_ahead(block);
        alignas(32) int16_t scale[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(scale), unpack5(block + 4));
        _mm256_store_si256(reinterpret_cast<__m256i*>(scale + 16), unpack5(block + 14));
        // unpack5 lee 16 bytes y los últimos códigos solo tienen 10: se leen de una copia.
        uint8_t tail[16] = {};
        std::memcpy(tail, block + 24 + 150, 10);
        const int16_t* x = in.q.data() + size_t(sb) * 256;
        __m256i sum = _mm256_setzero_si256();
        for (int g = 0; g < 32; g += 2) {
            const __m256i codes = _mm256_sub_epi16(unpack5(g == 30 ? tail : block + 24 + g * 5), center);
            const __m256i s = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(scale[g])), _mm_set1_epi16(scale[g + 1]), 1);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(codes, s),
                                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + g * 8))));
        }
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(half_at(block) * (1.0f / 31.0f) * in.step[size_t(sb)]), acc);
    }
    return hsum(acc);
}

HELIOS_AVX2 void prepare_avx2(const float* x, int columns, Input& out) {
    for (int sb = 0; sb * 256 < columns; ++sb) {
        const float* from = x + sb * 256;
        const int count = std::min(256, columns - sb * 256);
        __m256 top = _mm256_setzero_ps();
        const __m256 sign = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < count; i += 8) top = _mm256_max_ps(top, _mm256_andnot_ps(sign, _mm256_loadu_ps(from + i)));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, top);
        const float peak = *std::max_element(lanes, lanes + 8);
        out.step[size_t(sb)] = peak / 32767.0f;
        const __m256 inverse = _mm256_set1_ps(peak > 0.0f ? 32767.0f / peak : 0.0f);
        for (int i = 0; i < count; i += 16) {
            const __m256 a = _mm256_loadu_ps(from + i), b = _mm256_loadu_ps(from + i + 8);
            const __m256i packed = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, inverse)),
                                                      _mm256_cvtps_epi32(_mm256_mul_ps(b, inverse)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.q.data() + sb * 256 + i), _mm256_permute4x64_epi64(packed, 0xD8));
            out.group_sum[size_t(sb * 16 + i / 16)] = hsum(_mm256_add_ps(a, b));
        }
    }
}

HELIOS_AVX2 void widen_avx2(const uint16_t* half, int count, float* out) {
    int i = 0;
    for (; i + 8 <= count; i += 8) _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(half + i))));
    for (; i < count; ++i) out[i] = half_at(reinterpret_cast<const uint8_t*>(half + i));
}

HELIOS_AVX2 void add_scaled(const float* x, float scale, int count, float* sums) {
    int i = 0;
    for (; i + 8 <= count; i += 8)
        _mm256_storeu_ps(sums + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(scale), _mm256_loadu_ps(sums + i)));
    for (; i < count; ++i) sums[i] += x[i] * scale;
}

HELIOS_AVX2 void rows_avx2(Format format, const uint8_t* weights, int rows, const Input& input, float* out) {
    const size_t stride = row_bytes(format, input.columns);
    const auto row = format == Format::HQ44 ? row_hq44 : format == Format::HQ52 ? row_hq52
                   : format == Format::HQ31G16 ? row_hq31g16 : format == Format::NVFP4 ? row_nvfp4 : row_mxfp8;
    for (int r = 0; r < rows; ++r) out[r] = row(weights + size_t(r) * stride, input);
}

// 1 / (1 + e^-x). e^y = 2^n · e^r con |r| <= ln2/2 y un polinomio de grado 6: error relativo de 1e-7.
HELIOS_AVX2 inline __m256 sigmoid(__m256 x) {
    const __m256 y = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), y);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    for (const float k : {1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(k));
    const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(p, _mm256_castsi256_ps(power), _mm256_set1_ps(1.0f)));
}

// cap · tanh(x / cap), con tanh(u) = 2 · sigmoide(2u) - 1.
HELIOS_AVX2 inline __m256 soft_cap(__m256 x, float cap) {
    const __m256 s = sigmoid(_mm256_mul_ps(x, _mm256_set1_ps(2.0f / cap)));
    return _mm256_mul_ps(_mm256_fmsub_ps(_mm256_set1_ps(2.0f), s, _mm256_set1_ps(1.0f)), _mm256_set1_ps(cap));
}

HELIOS_AVX2 inline __m256 gate_8(Activation act, __m256 x, __m256 up, float gate_cap, float up_cap) {
    if (act == Activation::Silu) return _mm256_mul_ps(_mm256_mul_ps(x, sigmoid(x)), up);
    if (act == Activation::Inkling) return _mm256_mul_ps(_mm256_mul_ps(soft_cap(x, gate_cap), sigmoid(x)), soft_cap(up, up_cap));
    // GELU con tanh: x/2 · (1 + tanh(u)) = x · sigmoide(2u).
    const __m256 cube = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
    const __m256 u = _mm256_mul_ps(_mm256_set1_ps(2.0f * 0.79788456f), _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), cube, x));
    return _mm256_mul_ps(_mm256_mul_ps(x, sigmoid(u)), up);
}

HELIOS_AVX2 void gate_avx2(Activation act, const float* gate, const float* up, int I, float* out, float gate_cap, float up_cap) {
    int i = 0;
    for (; i + 8 <= I; i += 8) _mm256_storeu_ps(out + i, gate_8(act, _mm256_loadu_ps(gate + i), _mm256_loadu_ps(up + i), gate_cap, up_cap));
    if (i == I) return;
    alignas(32) float a[8] = {}, b[8] = {}, c[8];
    std::copy(gate + i, gate + I, a);
    std::copy(up + i, up + I, b);
    _mm256_store_ps(c, gate_8(act, _mm256_load_ps(a), _mm256_load_ps(b), gate_cap, up_cap));
    std::copy(c, c + (I - i), out + i);
}

}  // namespace

bool supported() {
#ifdef _MSC_VER
    static const bool yes = [] {
        int r[4];
        __cpuid(r, 1);
        const bool os = (r[2] >> 27 & 1) && (_xgetbv(0) & 6) == 6;
        const bool fma = r[2] >> 12 & 1, f16c = r[2] >> 29 & 1;
        __cpuidex(r, 7, 0);
        return os && fma && f16c && (r[1] >> 5 & 1);
    }();
    return yes;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif
}

Format format_named(const std::string& dtype) {
    return dtype == "hq44" ? Format::HQ44 : dtype == "hq52" ? Format::HQ52 : dtype == "hq31_g16" ? Format::HQ31G16
         : dtype == "nvfp4" ? Format::NVFP4 : dtype == "mxfp8" ? Format::MXFP8 : Format::None;
}

size_t block_bytes(Format format) {
    switch (format) {
        case Format::HQ44: return size_t(HQ44_BYTES);
        case Format::HQ52: return size_t(HQ52_BYTES);
        case Format::HQ31G16: return 120;
        case Format::NVFP4: return 8 * 18;
        case Format::MXFP8: return 8 * 33;
        case Format::None: break;
    }
    return 0;
}

bool fits(Format format, int columns) {
    if (format == Format::None || columns <= 0) return false;
    return columns % (format == Format::NVFP4 || format == Format::MXFP8 ? 32 : 256) == 0;
}

void prepare(const float* x, int columns, Input& out) {
    out.columns = columns;
    out.x.assign(x, x + columns);
    out.q.resize(size_t(columns));
    out.step.resize(size_t((columns + 255) / 256));
    out.group_sum.resize(size_t(columns / 16));
    prepare_avx2(x, columns, out);
}

void widen(const uint16_t* half, int count, float* out) { widen_avx2(half, count, out); }

void accumulate(const float* x, float scale, int count, float* sums) { add_scaled(x, scale, count, sums); }

void rows_dot(Format format, const uint8_t* weights, int rows, const Input& input, float* out) {
    rows_avx2(format, weights, rows, input, out);
}

void gate(Activation act, const float* gate_up, int I, int P, float* out, float gate_cap, float up_cap) {
    gate_avx2(act, gate_up, gate_up + I, I, out, gate_cap, up_cap);
    std::fill(out + I, out + P, 0.0f);
}

void Runner::run(const Shape& s, const uint16_t* input, const Expert* experts, int count, float* sums) {
    std::fill(sums, sums + s.H, 0.0f);
    if (count <= 0) return;
    const size_t n = size_t(count);
    wide_.resize(size_t(s.H));
    gate_up_.resize(n * 2 * s.I);
    hidden_.resize(n * s.P);
    rows_.resize(n * s.H);
    if (down_input_.size() < n) down_input_.resize(n);
    widen(input, s.H, wide_.data());
    prepare(wide_.data(), s.H, input_);

    const size_t gate_row = row_bytes(s.gate_up, s.H), down_row = row_bytes(s.down, s.P);
    const int gate_tasks = (2 * s.I + ROWS_PER_TASK - 1) / ROWS_PER_TASK, down_tasks = (s.H + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    pool_.run(count * gate_tasks, [&](int task) {
        const int e = task / gate_tasks, first = task % gate_tasks * ROWS_PER_TASK;
        rows_dot(s.gate_up, experts[e].gate_up + size_t(first) * gate_row, std::min(ROWS_PER_TASK, 2 * s.I - first), input_,
                 &gate_up_[size_t(e) * 2 * s.I + first]);
    });
    pool_.run(count, [&](int e) {
        float* hidden = &hidden_[size_t(e) * s.P];
        float* both = &gate_up_[size_t(e) * 2 * s.I];
        if (const float factor = experts[e].gate_up_factor; factor != 1.0f)
            for (int i = 0; i < 2 * s.I; ++i) both[i] *= factor;
        gate(s.act, both, s.I, s.P, hidden, s.gate_cap, s.up_cap);
        prepare(hidden, s.P, down_input_[size_t(e)]);
    });
    pool_.run(count * down_tasks, [&](int task) {
        const int e = task / down_tasks, first = task % down_tasks * ROWS_PER_TASK;
        rows_dot(s.down, experts[e].down + size_t(first) * down_row, std::min(ROWS_PER_TASK, s.H - first), down_input_[size_t(e)],
                 &rows_[size_t(e) * s.H + first]);
    });
    for (int e = 0; e < count; ++e) add_scaled(&rows_[size_t(e) * s.H], experts[e].weight * experts[e].down_factor, s.H, sums);
}

}  // namespace moe_cpu
}  // namespace helios
