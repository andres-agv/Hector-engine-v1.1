// kernels/matmul/quant_formats.cpp
// La tabla de formatos de peso (quant_formats.hpp).

#include "quant_formats.hpp"

#include <vector>

namespace helios {
namespace kernels {

namespace {

using F = QuantFormat;
const uint8_t* u8(const void* p) { return static_cast<const uint8_t*>(p); }

// Un formato con matmul, embedding y descuantización propios por nombre de kernel.
#define HQ_MATMUL(fn) [](const F&, const half* in, const void* w, half* out, int M, int K, int N, \
                         cudaStream_t s) { fn(in, u8(w), out, M, K, N, s); }
#define HQ_EMBED(fn) [](const F&, const int32_t* ids, const void* t, half* out, int b, int sq, int v, \
                        int d, cudaStream_t s) { fn(ids, u8(t), out, b, sq, v, d, s); }
#define HQ_DEQUANT(fn) [](const F&, const void* w, half* out, int K, int N, cudaStream_t s) { \
                         fn(u8(w), out, K, N, s); }

std::vector<QuantFormat> build_table() {
    std::vector<QuantFormat> t;
    {
        F f; f.id = dtype::FP16();
        f.matmul = [](const F&, const half* in, const void* w, half* out, int M, int K, int N, cudaStream_t s) {
            launch_matmul_fp16(in, static_cast<const half*>(w), out, M, K, N, s);
        };
        f.embedding = [](const F&, const int32_t* ids, const void* table, half* out, int b, int sq, int v, int d,
                         cudaStream_t s) { launch_embedding_fp16(ids, static_cast<const half*>(table), out, b, sq, v, d, s); };
        f.moe = MoeWeights::FP16;
        t.push_back(f);
    }
    { F f; f.id = dtype::HQ31(); f.matmul = HQ_MATMUL(launch_matmul_hq31);
      f.dequant = HQ_DEQUANT(launch_dequant_hq31); t.push_back(f); }
    { F f; f.id = dtype::HQ31G16(); f.matmul = HQ_MATMUL(launch_matmul_hq31_g16);
      f.embedding = HQ_EMBED(launch_embedding_hq31_g16); f.dequant = HQ_DEQUANT(launch_dequant_hq31_g16);
      f.moe = MoeWeights::HQ31G16; t.push_back(f); }
    { F f; f.id = dtype::HQ41(); f.matmul = HQ_MATMUL(launch_matmul_hq41); t.push_back(f); }
    { F f; f.id = dtype::HQ51(); f.matmul = HQ_MATMUL(launch_matmul_hq51);
      f.embedding = HQ_EMBED(launch_embedding_hq51); t.push_back(f); }
    { F f; f.id = dtype::HQ42(); f.matmul = HQ_MATMUL(launch_matmul_hq42);
      f.embedding = HQ_EMBED(launch_embedding_hq42); t.push_back(f); }
    { F f; f.id = dtype::HQ52(); f.matmul = HQ_MATMUL(launch_matmul_hq52);
      f.embedding = HQ_EMBED(launch_embedding_hq52); f.dequant = HQ_DEQUANT(launch_dequant_hq52);
      f.moe = MoeWeights::HQ52; t.push_back(f); }
    { F f; f.id = dtype::HQ62(); f.embedding = HQ_EMBED(launch_embedding_hq62); t.push_back(f); }
    { F f; f.id = dtype::HQ44(); f.matmul = HQ_MATMUL(launch_matmul_hq44);
      f.embedding = HQ_EMBED(launch_embedding_hq44); f.dequant = HQ_DEQUANT(launch_dequant_hq44);
      f.moe = MoeWeights::HQ44; t.push_back(f); }
    { F f; f.id = dtype::HQ8(); f.matmul = HQ_MATMUL(launch_matmul_hq8);
      f.embedding = HQ_EMBED(launch_embedding_hq8); f.dequant = HQ_DEQUANT(launch_dequant_hq8); t.push_back(f); }
    for (const char* name : {"hq33_g16", "hq33_g32", "hq43_g16", "hq43_g32", "hq53_g16", "hq53_g32"}) {
        const auto* spec = dtype::hqs_v3(DTypeRegistry::instance().get_id(name));
        F f; f.id = spec->id; f.bits = spec->bits; f.group = spec->group;
        f.matmul = [](const F& q, const half* in, const void* w, half* out, int M, int K, int N, cudaStream_t s) {
            launch_matmul_hqs_v3(in, u8(w), out, M, K, N, q.bits, q.group, s);
        };
        f.embedding = [](const F& q, const int32_t* ids, const void* table, half* out, int b, int sq, int v, int d,
                         cudaStream_t s) { launch_embedding_hqs_v3(ids, u8(table), out, b, sq, v, d, q.bits, q.group, s); };
        f.dequant = [](const F& q, const void* w, half* out, int K, int N, cudaStream_t s) {
            launch_dequant_hqs_v3(u8(w), out, K, N, q.bits, q.group, s);
        };
        t.push_back(f);
    }
    // Su matmul pide la entrada ya cuantizada: va por las ops fq4_input y matmul_fq4 (register_glimmer_kernels.cpp).
    { F f; f.id = dtype::FQ4G256(); f.embedding = HQ_EMBED(launch_embedding_fq4); t.push_back(f); }
    { F f; f.id = dtype::NVFP4(); f.moe = MoeWeights::NVFP4; t.push_back(f); }
    { F f; f.id = dtype::MXFP8(); f.moe = MoeWeights::MXFP8; t.push_back(f); }
    return t;
}

#undef HQ_MATMUL
#undef HQ_EMBED
#undef HQ_DEQUANT

}  // namespace

const QuantFormat* quant_format(DTypeID id) {
    static const std::vector<QuantFormat> table = build_table();
    for (const auto& f : table) if (f.id == id) return &f;
    return nullptr;
}

}  // namespace kernels
}  // namespace helios
