// HQ3.1 with groups of 8 (hq31, 136 B) and of 16 (hq31_g16, 120 B) against a CPU decoder
// written from the format description: dequantization bit for bit, the GEMV (1 and 3 rows)
// and the cuBLAS path (32 rows) within FP16 tolerance.
#include "dtype.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda_require(cudaError_t status, const char* message) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
}

void put_half(uint8_t* dst, float value) {
    const uint16_t bits = __half_as_ushort(__float2half(value));
    dst[0] = uint8_t(bits & 0xFF);
    dst[1] = uint8_t(bits >> 8);
}

float get_half(const uint8_t* src) {
    return __half2float(__ushort_as_half(uint16_t(src[0] | (src[1] << 8))));
}

struct Layout {
    int group, groups, min_offset, header, block;
    explicit Layout(int g) : group(g), groups(256 / g), min_offset(8 + 128 / g),
                             header(8 + 256 / g), block(8 + 256 / g + 96) {}
};

// Random but well-formed blocks: positive d_scale, d_min, a negative min_base.
std::vector<uint8_t> random_weights(const Layout& layout, int N, int K, std::mt19937& rng) {
    std::uniform_real_distribution<float> d_scale(0.05f, 0.3f), d_min(0.0f, 0.1f), base(-0.2f, -0.05f);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> weights(size_t(N) * (K / 256) * layout.block, 0);
    for (size_t b = 0; b < weights.size() / layout.block; ++b) {
        uint8_t* block = weights.data() + b * layout.block;
        put_half(block, d_scale(rng));
        put_half(block + 2, d_min(rng));
        put_half(block + 4, base(rng));
        for (int i = 8; i < layout.block; ++i) block[i] = uint8_t(byte(rng));
    }
    return weights;
}

// weight = q * (d_scale * s/15) / 7 + min_base + d_min * m/15, built as the kernels do.
float cpu_weight(const Layout& layout, const uint8_t* row, int k) {
    const uint8_t* block = row + size_t(k / 256) * layout.block;
    const int in_block = k % 256, group = in_block / layout.group;
    const uint8_t sp = block[8 + group / 2], mp = block[layout.min_offset + group / 2];
    const int s = (group % 2) ? (sp & 15) : (sp >> 4), m = (group % 2) ? (mp & 15) : (mp >> 4);
    const float scoeff = get_half(block) * float(s) * (1.0f / 15.0f) * (1.0f / 7.0f);
    const float min_f = std::fmaf(get_half(block + 2), float(m) * (1.0f / 15.0f), get_half(block + 4));
    const int off = layout.header + (in_block / 8) * 3;
    const uint32_t packed = uint32_t(block[off]) | (uint32_t(block[off + 1]) << 8) | (uint32_t(block[off + 2]) << 16);
    const float q = float((packed >> ((in_block % 8) * 3)) & 7u);
    return std::fmaf(q, scoeff, min_f);
}

template<typename T>
T* device_copy(const std::vector<T>& host) {
    T* device = nullptr;
    cuda_require(cudaMalloc(&device, host.size() * sizeof(T)), "allocation");
    cuda_require(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return device;
}

void check_format(int group) {
    using namespace helios;
    const Layout layout(group);
    const char* name = group == 8 ? "hq31" : "hq31_g16";
    const auto matmul = group == 8 ? kernels::launch_matmul_hq31 : kernels::launch_matmul_hq31_g16;
    const auto dequant = group == 8 ? kernels::launch_dequant_hq31 : kernels::launch_dequant_hq31_g16;
    constexpr int K = 3072, N = 40;
    std::mt19937 rng(1234 + group);
    const std::vector<uint8_t> weights = random_weights(layout, N, K, rng);
    const size_t row_bytes = size_t(K / 256) * layout.block;

    std::vector<half> expected(size_t(N) * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            expected[size_t(n) * K + k] = __float2half(cpu_weight(layout, weights.data() + n * row_bytes, k));

    uint8_t* d_weights = device_copy(weights);
    half* d_dequant = nullptr;
    cuda_require(cudaMalloc(&d_dequant, expected.size() * sizeof(half)), "allocation");
    dequant(d_weights, d_dequant, K, N, nullptr);
    std::vector<half> got(expected.size());
    cuda_require(cudaMemcpy(got.data(), d_dequant, got.size() * sizeof(half), cudaMemcpyDeviceToHost), "dequant");
    for (size_t i = 0; i < got.size(); ++i)
        require(__half_as_ushort(got[i]) == __half_as_ushort(expected[i]),
                std::string(name) + ": dequantization differs from the CPU decoder at " + std::to_string(i));

    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (int M : {1, 3, 32}) {
        std::vector<half> input(size_t(M) * K);
        for (auto& x : input) x = __float2half(value(rng));
        half* d_input = device_copy(input);
        half* d_output = nullptr;
        cuda_require(cudaMalloc(&d_output, size_t(M) * N * sizeof(half)), "allocation");
        matmul(d_input, d_weights, d_output, M, K, N, nullptr);
        cuda_require(cudaDeviceSynchronize(), "matmul");
        std::vector<half> output(size_t(M) * N);
        cuda_require(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost), "out");
        double worst = 0.0, rms = 0.0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double reference = 0.0;
                for (int k = 0; k < K; ++k)
                    reference += double(__half2float(input[size_t(m) * K + k])) *
                                 double(__half2float(expected[size_t(n) * K + k]));
                rms += reference * reference;
                worst = std::max(worst, std::fabs(double(__half2float(output[size_t(m) * N + n])) - reference));
            }
        rms = std::sqrt(rms / (double(M) * N));
        // GEMV accumulates in FP32; the cuBLAS path (M >= 9) in FP16.
        const double tolerance = (M < 9 ? 2e-3 : 1e-2) * rms;
        std::printf("%s M=%d: max error %.4g (rms %.3g)\n", name, M, worst, rms);
        require(worst <= tolerance, std::string(name) + ": matmul differs from the CPU decoder, M=" + std::to_string(M));
        cudaFree(d_input);
        cudaFree(d_output);
    }
    cudaFree(d_weights);
    cudaFree(d_dequant);
}

} // namespace

int main() {
    using namespace helios;
    try {
        require(dtype::HQ31G16() != DTYPE_INVALID, "hq31_g16 is not registered");
        require(dtype_size(dtype::HQ31G16(), 256) == 120, "hq31_g16 one block is 120 bytes");
        require(dtype_size(dtype::HQ31G16(), 3072 * 2) == 24 * 120, "hq31_g16 size of two rows");
        require(DTypeRegistry::canonical_name("hq31_g16") == "hq31_g16", "hq31_g16 keeps its name");
        check_format(8);
        check_format(16);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "PASS: hq31 and hq31_g16 dequantization, GEMV and cuBLAS path" << std::endl;
    return 0;
}
