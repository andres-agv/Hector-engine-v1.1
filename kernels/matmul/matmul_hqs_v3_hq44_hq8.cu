// kernels/matmul/matmul_hqs_v3_hq44_hq8.cu
// ============================================================================
// MATMUL HQS x.3 / HQ44 / HQ8 — despacho con autoajuste
// ============================================================================
//
// Los kernels viven en hqs_v3_gemv.cuh, hqs_v4_gemv.cuh y hq8_gemv.cuh; aquí se
// elige la geometría de cada forma y se pasa a cuBLAS en los lotes grandes.
//

#include "hqs_common.cuh"
#include "per_device.hpp"
#include "hqs_v3_gemv.cuh"
#include "hq43_g32_gemv.cuh"
#include "hqs_v4_gemv.cuh"
#include "hqs_v4_multi.cuh"
#include "hq8_gemv.cuh"
#include "hqs_compact_common.cuh"
#include "hqs_tune.hpp"
#include <stdexcept>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

namespace helios {
namespace kernels {

void launch_matmul_hqs_v3_cublas(const half*,const uint8_t*,half*,int,int,int,int,int,cudaStream_t);
template<int Bits, int Group>
static void matmul_v3(const half* input,const uint8_t* weights,half* output,
                      int M,int K,int N,cudaStream_t stream) {
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hqs_v3_cublas(input,weights,output,M,K,N,Bits,Group,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    static const Fn functions[] = {hqs_v3::launch_symmetric<Bits,Group,1,4>,
        hqs_v3::launch_symmetric<Bits,Group,2,8>, hqs_v3::launch_symmetric<Bits,Group,2,4>};
    const std::string format = "hq" + std::to_string(Bits) + "3_g" + std::to_string(Group);
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto& cache = s_tune_cache_v3[format];
    auto it = cache.find(key);
    if (it == cache.end()) {
        int best = 0; float times[3];
        for (int i=0;i<3;++i) times[i]=benchmark_compact_kernel(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<3;++i) if (times[i]<times[best]) best=i;
        cache[key]=best; tune_sidecar_append(format.c_str(),K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",format.c_str(),K,N,'A'+best);
        it=cache.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}
// hq43_g32 con K de superbloques enteros: su propio GEMV (hq43_g32_gemv.cuh). Las geometrías dan
// el mismo resultado bit a bit; se elige midiendo con la L2 fría, la primera vez de cada forma.
static void matmul_hq43_g32(const half* input,const uint8_t* weights,half* output,
                            int M,int K,int N,cudaStream_t stream) {
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    static const Fn functions[] = {hq43_g32::launch_gemv<8,2>, hq43_g32::launch_gemv<8,4>,
                                   hq43_g32::launch_gemv<4,4>};
    constexpr int count = sizeof(functions)/sizeof(functions[0]);
    static std::unordered_map<uint64_t,int> cache;
    const uint64_t key = tune_key(K, N);
    auto it = cache.find(key);
    if (it == cache.end()) {
        int best = 0; float times[count];
        for (int i=0;i<count;++i) times[i]=benchmark_cold_l2(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<count;++i) if (times[i]<times[best]) best=i;
        it = cache.emplace(key,best).first;
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}

void launch_matmul_hqs_v3(const half* input,const uint8_t* weights,half* output,
                          int M,int K,int N,int bits,int group,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%8) throw std::runtime_error("x.3 GEMV requires K divisible by eight");
    if(bits==3 && group==16) return matmul_v3<3,16>(input,weights,output,M,K,N,stream);
    if(bits==3 && group==32) return matmul_v3<3,32>(input,weights,output,M,K,N,stream);
    if(bits==4 && group==16) return matmul_v3<4,16>(input,weights,output,M,K,N,stream);
    if(bits==4 && group==32 && M < COMPACT_GEMM_THRESHOLD && hq43_g32::fits(input,K))
        return matmul_hq43_g32(input,weights,output,M,K,N,stream);
    if(bits==4 && group==32) return matmul_v3<4,32>(input,weights,output,M,K,N,stream);
    if(bits==5 && group==16) return matmul_v3<5,16>(input,weights,output,M,K,N,stream);
    if(bits==5 && group==32) return matmul_v3<5,32>(input,weights,output,M,K,N,stream);
    throw std::runtime_error("Unsupported x.3 format");
}

void launch_matmul_hq44_cublas(const half*,const uint8_t*,half*,int,int,int,cudaStream_t);

// Short batches (2-24 rows) read the 4-bit weights once with the multi-row GEMV
// (hqs_v4_multi.cuh) instead of looping one GEMV per row or expanding the whole
// matrix to FP16 for cuBLAS. Crossover measured on an RTX 5070 Laptop: always
// better up to 8 rows (1.5-2.5x); up to 16 rows from 8M weights and up to 24 from
// 32M; below that cuBLAS wins. HELIOS_NO_MULTI_GEMV=1 turns it off for A/B.
static bool use_multi_hq44(const half* input, int M, int K, int N) {
    static const bool disabled = getenv("HELIOS_NO_MULTI_GEMV") != nullptr;
    if (disabled || M < 2 || !hqs_v4::multi_input_ok(input)) return false;
    const double weights = double(K) * double(N);
    return M <= 8 || (M <= 16 && weights >= 8.0 * (1 << 20)) || (M <= 24 && weights >= 32.0 * (1 << 20));
}

// benchmark_cold_l2 (hqs_tune.cu) mide con la L2 vacía: ver su comentario.
void launch_matmul_hq44(const half* input,const uint8_t* weights,half* output,
                         int M,int K,int N,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%256) throw std::runtime_error("hq44 GEMV requires K divisible by 256");
    if (use_multi_hq44(input,M,K,N)) {
        if (M <= 4) hqs_v4::launch_gemv_multi<1,8,4>(input,weights,output,M,K,N,stream);
        else hqs_v4::launch_gemv_multi<1,8,8>(input,weights,output,M,K,N,stream);
        return;
    }
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq44_cublas(input,weights,output,M,K,N,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    // Unrolled v2 layouts; the best differ by shape (down: 1x8u4/2x8u2, gate/up: 4x2u2/2x4u2).
    static const Fn functions[] = {hqs_v4::launch_gemv2<1,8,4>, hqs_v4::launch_gemv2<2,8,2>,
        hqs_v4::launch_gemv2<2,4,2>, hqs_v4::launch_gemv2<4,2,2>};
    constexpr int count = sizeof(functions)/sizeof(functions[0]);
    static_assert(count == HQ44_TUNE_VARIANTS, "update HQ44_TUNE_TAG and HQ44_TUNE_VARIANTS with the candidate list");
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto it = s_tune_cache_hq44.find(key);
    if (it == s_tune_cache_hq44.end() || it->second >= count) {
        int best = 0; float times[count];
        for (int i=0;i<count;++i) times[i]=benchmark_cold_l2(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<count;++i) if (times[i]<times[best]) best=i;
        s_tune_cache_hq44[key]=best; tune_sidecar_append(HQ44_TUNE_TAG,K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",HQ44_TUNE_TAG,K,N,'A'+best);
        it=s_tune_cache_hq44.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}

void launch_matmul_hq8_cublas(const half*,const uint8_t*,half*,int,int,int,cudaStream_t);

// HQ8: same tuner and layouts as hq44. The cuBLAS path accumulates in FP32.
void launch_matmul_hq8(const half* input,const uint8_t* weights,half* output,
                        int M,int K,int N,cudaStream_t stream) {
    if (M<=0 || K<=0 || N<=0) return;
    if (K%256) throw std::runtime_error("hq8 GEMV requires K divisible by 256");
    if (M >= COMPACT_GEMM_THRESHOLD) {
        launch_matmul_hq8_cublas(input,weights,output,M,K,N,stream);
        return;
    }
    using Fn = void(*)(const half*,const uint8_t*,half*,int,int,cudaStream_t);
    static const Fn functions[] = {hq8::launch_gemv<1,8,4>, hq8::launch_gemv<2,8,2>,
        hq8::launch_gemv<2,4,2>, hq8::launch_gemv<4,2,2>};
    constexpr int count = sizeof(functions)/sizeof(functions[0]);
    static_assert(count == HQ8_TUNE_VARIANTS, "update HQ8_TUNE_TAG and HQ8_TUNE_VARIANTS with the candidate list");
    const uint64_t key = tune_key(K, N);
    tune_sidecar_load_once();
    auto it = s_tune_cache_hq8.find(key);
    if (it == s_tune_cache_hq8.end() || it->second >= count) {
        int best = 0; float times[count];
        for (int i=0;i<count;++i) times[i]=benchmark_cold_l2(functions[i],input,weights,output,K,N,stream);
        for (int i=1;i<count;++i) if (times[i]<times[best]) best=i;
        s_tune_cache_hq8[key]=best; tune_sidecar_append(HQ8_TUNE_TAG,K,N,best);
        if (getenv("HELIOS_TUNE_DEBUG")) fprintf(stderr,"[tune] %s K=%d N=%d -> %c\n",HQ8_TUNE_TAG,K,N,'A'+best);
        it=s_tune_cache_hq8.find(key);
    }
    for (int m=0;m<M;++m) functions[it->second](input+size_t(m)*K,weights,output+size_t(m)*N,K,N,stream);
}

} // namespace kernels
} // namespace helios
