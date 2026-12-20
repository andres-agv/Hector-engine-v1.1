// HQ3.1 with groups of 8 (hq31, 136 B) and of 16 (hq31_g16, 120 B) against a CPU decoder
// written from the format description: dequantization bit for bit, the GEMV (1 and 3 rows)
// and the cuBLAS path (32 rows) within FP16 tolerance; and the MoE expert GEMV in hq31_g16, by
// index, from a VRAM slot or from the RAM copy, against the same decoder.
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

    if (group == 16) {
        // Embedding: the rows of four ids (one out of range, which gives zeros) are the CPU rows.
        const std::vector<int32_t> ids = {7, 0, N - 1, N + 3};
        int32_t* d_ids = device_copy(ids);
        half* d_rows = nullptr;
        cuda_require(cudaMalloc(&d_rows, ids.size() * K * sizeof(half)), "allocation");
        kernels::launch_embedding_hq31_g16(d_ids, d_weights, d_rows, 1, int(ids.size()), N, K, nullptr);
        std::vector<half> rows(ids.size() * K);
        cuda_require(cudaMemcpy(rows.data(), d_rows, rows.size() * sizeof(half), cudaMemcpyDeviceToHost), "embedding");
        for (size_t t = 0; t < ids.size(); ++t)
            for (int k = 0; k < K; ++k) {
                const uint16_t want = ids[t] < N ? __half_as_ushort(expected[size_t(ids[t]) * K + k]) : 0;
                require(__half_as_ushort(rows[t * K + k]) == want,
                        std::string(name) + ": embedding differs from the CPU decoder, id " + std::to_string(ids[t]));
            }
        cudaFree(d_ids);
        cudaFree(d_rows);
    }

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

// Experts [E, N, K] in hq31_g16; three slots ask for experts 3, 0 and 3 (each with its own input).
// First straight from the tensor; then with a cache map where expert 3 sits in VRAM slot 1 and
// expert 0 is read from place 2 of the RAM copy (-1 - 2), as the expert cache leaves them.
// K picks the kernel: rows of 2, 4 and 8 superblocks have one each with every load in flight, and
// 768 (3 superblocks) takes the one that loops; 21 rows leave a block that is not full.
void check_moe_indexed(int K, int N) {
    using namespace helios;
    const Layout layout(16);
    constexpr int E = 4, SLOTS = 3;
    std::mt19937 rng(77);
    const std::vector<uint8_t> weights = random_weights(layout, E * N, K, rng);
    const size_t stride = size_t(N) * (K / 256) * layout.block;
    const std::vector<int32_t> indices = {3, 0, 3};
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<half> input(size_t(SLOTS) * K);
    for (auto& x : input) x = __float2half(value(rng));
    std::vector<double> reference(size_t(SLOTS) * N, 0.0);
    double rms = 0.0;
    for (int s = 0; s < SLOTS; ++s)
        for (int n = 0; n < N; ++n) {
            const uint8_t* row = weights.data() + indices[s] * stride + size_t(n) * (K / 256) * layout.block;
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += double(__half2float(input[size_t(s) * K + k])) *
                       double(__half2float(__float2half(cpu_weight(layout, row, k))));
            reference[size_t(s) * N + n] = acc;
            rms += acc * acc;
        }
    rms = std::sqrt(rms / reference.size());

    // The RAM copy holds expert 0 at place 2; VRAM slot 1 holds expert 3.
    std::vector<uint8_t> ram(4 * stride, 0), vram(2 * stride, 0);
    std::copy_n(weights.begin(), stride, ram.begin() + 2 * stride);
    std::copy_n(weights.begin() + 3 * stride, stride, vram.begin() + stride);
    const std::vector<int32_t> slot_map = {-1 - 2, 0, 0, 1};

    uint8_t* d_weights = device_copy(weights);
    uint8_t* d_ram = device_copy(ram);
    uint8_t* d_vram = device_copy(vram);
    int32_t* d_indices = device_copy(indices);
    int32_t* d_map = device_copy(slot_map);
    half* d_input = device_copy(input);
    half* d_output = nullptr;
    cuda_require(cudaMalloc(&d_output, reference.size() * sizeof(half)), "allocation");
    for (bool cached : {false, true}) {
        kernels::launch_gemv_hq31_g16_indexed(d_input, d_indices, cached ? d_ram : d_weights, d_output, stride, K,
                                              SLOTS, K, N, nullptr, cached ? d_map : nullptr,
                                              cached ? d_vram : nullptr);
        cuda_require(cudaDeviceSynchronize(), "MoE GEMV");
        std::vector<half> output(reference.size());
        cuda_require(cudaMemcpy(output.data(), d_output, output.size() * sizeof(half), cudaMemcpyDeviceToHost), "out");
        double worst = 0.0;
        for (size_t i = 0; i < output.size(); ++i)
            worst = std::max(worst, std::fabs(double(__half2float(output[i])) - reference[i]));
        std::printf("hq31_g16 MoE %dx%d %s: max error %.4g (rms %.3g)\n", N, K, cached ? "cache" : "direct", worst, rms);
        require(worst <= 2e-3 * rms, std::string("hq31_g16 MoE GEMV differs from the CPU decoder (") +
                                         (cached ? "cache" : "direct") + ")");
    }
    for (void* p : {static_cast<void*>(d_weights), static_cast<void*>(d_ram), static_cast<void*>(d_vram),
                    static_cast<void*>(d_indices), static_cast<void*>(d_map), static_cast<void*>(d_input),
                    static_cast<void*>(d_output)})
        cudaFree(p);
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
        for (const int K : {512, 768, 1024, 2048}) check_moe_indexed(K, K == 768 ? 21 : 24);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "PASS: hq31 and hq31_g16 dequantization, GEMV, cuBLAS path, embedding and MoE experts" << std::endl;
    return 0;
}
