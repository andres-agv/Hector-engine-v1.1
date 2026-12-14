// tests/test_kernels.cpp
// ============================================================================
// HELIOS ENGINE - Kernel Test
// ============================================================================

#include "engine.hpp"
#include "kernels.hpp"
#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>
#include <cstdlib>
#include <string>
#include "platform.hpp"

using namespace helios;

// Helper: allocate and fill tensor with random data
void fill_random_fp16(half* ptr, size_t numel, float min_val, float max_val) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(min_val, max_val);
    
    std::vector<float> host(numel);
    for (size_t i = 0; i < numel; i++) {
        host[i] = dist(rng);
    }
    
    // Convert to half and copy
    std::vector<half> host_half(numel);
    for (size_t i = 0; i < numel; i++) {
        host_half[i] = __float2half(host[i]);
    }
    
    cudaMemcpy(ptr, host_half.data(), numel * sizeof(half), cudaMemcpyHostToDevice);
}

// Helper: copy GPU tensor to host
std::vector<float> to_host(half* ptr, size_t numel) {
    std::vector<half> host_half(numel);
    cudaMemcpy(host_half.data(), ptr, numel * sizeof(half), cudaMemcpyDeviceToHost);
    
    std::vector<float> host(numel);
    for (size_t i = 0; i < numel; i++) {
        host[i] = __half2float(host_half[i]);
    }
    return host;
}

void test_add_kernel() {
    std::cout << "Test: ADD kernel... ";
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    size_t numel = 1024;
    
    engine.tensors().allocate_and_register("a", {(uint32_t)numel}, dtype::FP16());
    engine.tensors().allocate_and_register("b", {(uint32_t)numel}, dtype::FP16());
    engine.tensors().allocate_and_register("c", {(uint32_t)numel}, dtype::FP16());
    
    auto* a = engine.tensors().get("a");
    auto* b = engine.tensors().get("b");
    auto* c = engine.tensors().get("c");
    
    // Fill with known values
    std::vector<half> a_host(numel), b_host(numel);
    for (size_t i = 0; i < numel; i++) {
        a_host[i] = __float2half(1.0f);
        b_host[i] = __float2half(2.0f);
    }
    cudaMemcpy(a->ptr, a_host.data(), numel * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(b->ptr, b_host.data(), numel * sizeof(half), cudaMemcpyHostToDevice);
    
    // Execute
    CommandBuffer cb;
    cb.add_add("c", "a", "b");
    engine.execute(cb);
    engine.sync();
    
    // Verify
    auto c_result = to_host(static_cast<half*>(c->ptr), numel);
    for (size_t i = 0; i < numel; i++) {
        assert(std::abs(c_result[i] - 3.0f) < 0.01f);
    }
    
    std::cout << "PASSED" << std::endl;
}

void test_silu_kernel() {
    std::cout << "Test: SILU kernel... ";
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    size_t numel = 256;
    
    engine.tensors().allocate_and_register("x", {(uint32_t)numel}, dtype::FP16());
    engine.tensors().allocate_and_register("y", {(uint32_t)numel}, dtype::FP16());
    
    auto* x = engine.tensors().get("x");
    auto* y = engine.tensors().get("y");
    
    // Fill with test values
    std::vector<half> x_host(numel);
    for (size_t i = 0; i < numel; i++) {
        x_host[i] = __float2half((float)i / numel * 4.0f - 2.0f);  // Range [-2, 2]
    }
    cudaMemcpy(x->ptr, x_host.data(), numel * sizeof(half), cudaMemcpyHostToDevice);
    
    // Execute
    CommandBuffer cb;
    cb.add_silu("y", "x");
    engine.execute(cb);
    engine.sync();
    
    // Verify (SiLU = x * sigmoid(x))
    auto y_result = to_host(static_cast<half*>(y->ptr), numel);
    for (size_t i = 0; i < numel; i++) {
        float x_val = __half2float(x_host[i]);
        float expected = x_val / (1.0f + std::exp(-x_val));
        assert(std::abs(y_result[i] - expected) < 0.05f);
    }
    
    std::cout << "PASSED" << std::endl;
}

void test_rmsnorm_kernel() {
    std::cout << "Test: RMSNORM kernel... ";
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    int batch = 4;
    int dim = 64;
    
    engine.tensors().allocate_and_register("x", {(uint32_t)batch, (uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("w", {(uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("y", {(uint32_t)batch, (uint32_t)dim}, dtype::FP16());
    
    auto* x = engine.tensors().get("x");
    auto* w = engine.tensors().get("w");
    auto* y = engine.tensors().get("y");
    
    // Fill
    fill_random_fp16(static_cast<half*>(x->ptr), batch * dim, -1.0f, 1.0f);
    
    // Weight = 1.0 for simplicity
    std::vector<half> w_host(dim);
    for (int i = 0; i < dim; i++) {
        w_host[i] = __float2half(1.0f);
    }
    cudaMemcpy(w->ptr, w_host.data(), dim * sizeof(half), cudaMemcpyHostToDevice);
    
    // Execute
    CommandBuffer cb;
    cb.add_rmsnorm("y", "x", "w", 1e-5f);
    engine.execute(cb);
    engine.sync();
    
    // Verify output has reasonable values
    auto y_result = to_host(static_cast<half*>(y->ptr), batch * dim);
    
    // Check each row has RMS ≈ 1
    for (int b = 0; b < batch; b++) {
        float sum_sq = 0.0f;
        for (int d = 0; d < dim; d++) {
            float val = y_result[b * dim + d];
            sum_sq += val * val;
        }
        float rms = std::sqrt(sum_sq / dim);
        // RMS should be close to 1 after normalization (with weight=1)
        assert(std::abs(rms - 1.0f) < 0.2f);  // Allow some tolerance
    }
    
    std::cout << "PASSED" << std::endl;
}

void test_embedding_pageable_mmap() {
    std::cout << "Test: EMBEDDING from pageable mmap... ";

    int device = 0;
    int pageable = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device);
    if (!pageable) {
        std::cout << "SKIPPED (device has no pageableMemoryAccess)" << std::endl;
        return;
    }

    constexpr int vocab = 4;
    constexpr int dim = 8;
    const size_t page_size = platform::page_size();
    assert(page_size > 0);
    void* mapping = platform::map_anonymous(page_size).base;
    assert(mapping != nullptr);
    half* table = static_cast<half*>(mapping);
    for (int row = 0; row < vocab; ++row) {
        for (int col = 0; col < dim; ++col) {
            table[row * dim + col] = __float2half(float(row * 10 + col));
        }
    }

    int32_t token = 2;
    int32_t* d_token = nullptr;
    half* d_output = nullptr;
    cudaMalloc(&d_token, sizeof(token));
    cudaMalloc(&d_output, dim * sizeof(half));
    cudaMemcpy(d_token, &token, sizeof(token), cudaMemcpyHostToDevice);

    kernels::launch_embedding_fp16(
        d_token, table, d_output, 1, 1, vocab, dim, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    const auto output = to_host(d_output, dim);
    for (int col = 0; col < dim; ++col) {
        assert(output[col] == float(20 + col));
    }

    cudaFree(d_output);
    cudaFree(d_token);
    platform::unmap(mapping, page_size);
    std::cout << "PASSED" << std::endl;
}

void test_matmul_fp16_kernel() {
    std::cout << "Test: MATMUL FP16 kernel... ";
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    int M = 4;
    int K = 64;
    int N = 32;
    
    engine.tensors().allocate_and_register("A", {(uint32_t)M, (uint32_t)K}, dtype::FP16());
    // El peso va como [salida, entrada], que es como lo lee el kernel. Con [K, N] (como estaba)
    // calculaba 64 columnas sobre un C de 32 y leía fuera de B; con assert apagado no se veía.
    engine.tensors().allocate_and_register("B", {(uint32_t)N, (uint32_t)K}, dtype::FP16());
    engine.tensors().allocate_and_register("C", {(uint32_t)M, (uint32_t)N}, dtype::FP16());
    
    auto* A = engine.tensors().get("A");
    auto* B = engine.tensors().get("B");
    auto* C = engine.tensors().get("C");
    
    // Fill with simple values for verification
    // A = all 1s, B = all 1s -> C should be all K
    std::vector<half> a_host(M * K), b_host(K * N);
    for (int i = 0; i < M * K; i++) a_host[i] = __float2half(1.0f);
    for (int i = 0; i < K * N; i++) b_host[i] = __float2half(1.0f);
    
    cudaMemcpy(A->ptr, a_host.data(), M * K * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(B->ptr, b_host.data(), K * N * sizeof(half), cudaMemcpyHostToDevice);
    
    // Execute
    CommandBuffer cb;
    cb.add_matmul("C", "A", "B");
    engine.execute(cb);
    engine.sync();
    
    // Verify
    auto c_result = to_host(static_cast<half*>(C->ptr), M * N);
    for (int i = 0; i < M * N; i++) {
        assert(std::abs(c_result[i] - (float)K) < 1.0f);  // Should be K
    }
    
    std::cout << "PASSED" << std::endl;
}

// El GEMV propio de pesos FP16 (pocas filas) contra una suma en double en la CPU y contra cuBLAS, con
// las formas de los mezcladores del Qwen4 (down, up, inject), varias filas, filas partidas en trozos y
// un K impar (ese va por cuBLAS). Cada forma se lanza dos veces con la salida a cero entre medias: si los
// contadores de los trozos no volvieran a cero, la segunda no escribiría.
void test_gemv_fp16_small() {
    std::cout << "Test: GEMV FP16 de pocas filas... ";
    struct Case { int M, K, N; };
    const Case cases[] = {{1, 8192, 256}, {1, 256, 8192}, {1, 8192, 4}, {3, 2048, 1000}, {4, 264, 77},
                          {2, 8, 33}, {1, 100, 50}, {1, 99, 20}};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const Case& c : cases) {
        std::vector<half> x(size_t(c.M) * c.K), w(size_t(c.N) * c.K);
        for (auto& v : x) v = __float2half(dist(rng));
        for (auto& v : w) v = __float2half(dist(rng) * 0.05f);
        half *dx, *dw, *dy, *dz;
        cudaMalloc(&dx, x.size() * 2); cudaMalloc(&dw, w.size() * 2);
        cudaMalloc(&dy, size_t(c.M) * c.N * 2); cudaMalloc(&dz, size_t(c.M) * c.N * 2);
        cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
        kernels::launch_matmul_fp16(dx, dw, dy, c.M, c.K, c.N);
        cudaMemset(dy, 0, size_t(c.M) * c.N * 2);
        kernels::launch_matmul_fp16(dx, dw, dy, c.M, c.K, c.N);
        kernels::launch_matmul_fp16_cublas(dx, dw, dz, c.M, c.K, c.N, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) { std::cerr << "fallo de CUDA\n"; std::exit(1); }
        const auto y = to_host(dy, size_t(c.M) * c.N), z = to_host(dz, size_t(c.M) * c.N);
        double worst = 0, worst_cublas = 0;
        for (int m = 0; m < c.M; ++m)
            for (int n = 0; n < c.N; ++n) {
                double ref = 0, scale = 0;
                for (int k = 0; k < c.K; ++k) {
                    const double p = double(__half2float(x[size_t(m) * c.K + k])) * __half2float(w[size_t(n) * c.K + k]);
                    ref += p; scale += std::abs(p);
                }
                const size_t i = size_t(m) * c.N + n;
                worst = std::max(worst, std::abs(y[i] - ref) / (scale + 1e-6));
                worst_cublas = std::max(worst_cublas, std::abs(y[i] - z[i]) / (scale + 1e-6));
            }
        cudaFree(dx); cudaFree(dw); cudaFree(dy); cudaFree(dz);
        // Lo que separa del valor exacto es redondear la salida a FP16 (2^-11 relativo).
        if (worst > 2e-3 || worst_cublas > 2e-3) {
            std::cerr << "FALLA M=" << c.M << " K=" << c.K << " N=" << c.N << ": " << worst << " / " << worst_cublas << "\n";
            std::exit(1);
        }
    }
    std::cout << "PASSED" << std::endl;
}

void test_softmax_kernel() {
    std::cout << "Test: SOFTMAX kernel... ";
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    int batch = 4;
    int seq = 16;
    
    engine.tensors().allocate_and_register("x", {(uint32_t)batch, (uint32_t)seq}, dtype::FP16());
    engine.tensors().allocate_and_register("y", {(uint32_t)batch, (uint32_t)seq}, dtype::FP16());
    
    auto* x = engine.tensors().get("x");
    auto* y = engine.tensors().get("y");
    
    fill_random_fp16(static_cast<half*>(x->ptr), batch * seq, -2.0f, 2.0f);
    
    // Execute
    CommandBuffer cb;
    cb.add_softmax("y", "x", -1);
    engine.execute(cb);
    engine.sync();
    
    // Verify each row sums to 1
    auto y_result = to_host(static_cast<half*>(y->ptr), batch * seq);
    
    for (int b = 0; b < batch; b++) {
        float sum = 0.0f;
        for (int s = 0; s < seq; s++) {
            float val = y_result[b * seq + s];
            assert(val >= 0.0f && val <= 1.0f);  // Probability
            sum += val;
        }
        assert(std::abs(sum - 1.0f) < 0.05f);  // Should sum to 1
    }
    
    std::cout << "PASSED" << std::endl;
}

void test_engine_forward_simulation() {
    std::cout << "Test: Forward pass simulation... " << std::endl;
    
    Engine engine;
    kernels::register_all_kernels(engine);
    
    // Simulate a mini transformer layer
    int batch = 1;
    int seq = 4;
    int dim = 64;
    int ff_dim = 256;
    
    // Allocate tensors
    engine.tensors().allocate_and_register("hidden", {(uint32_t)batch, (uint32_t)seq, (uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("ln_w", {(uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("h_norm", {(uint32_t)batch, (uint32_t)seq, (uint32_t)dim}, dtype::FP16());
    // Los pesos, [salida, entrada]: al revés el matmul escribía fuera de sus tensores.
    engine.tensors().allocate_and_register("ff_w1", {(uint32_t)ff_dim, (uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("ff_h", {(uint32_t)batch * (uint32_t)seq, (uint32_t)ff_dim}, dtype::FP16());
    engine.tensors().allocate_and_register("ff_act", {(uint32_t)batch * (uint32_t)seq, (uint32_t)ff_dim}, dtype::FP16());
    engine.tensors().allocate_and_register("ff_w2", {(uint32_t)dim, (uint32_t)ff_dim}, dtype::FP16());
    engine.tensors().allocate_and_register("ff_out", {(uint32_t)batch * (uint32_t)seq, (uint32_t)dim}, dtype::FP16());
    engine.tensors().allocate_and_register("output", {(uint32_t)batch, (uint32_t)seq, (uint32_t)dim}, dtype::FP16());
    
    // Initialize
    fill_random_fp16(static_cast<half*>(engine.tensors().get("hidden")->ptr), batch * seq * dim, -1.0f, 1.0f);
    fill_random_fp16(static_cast<half*>(engine.tensors().get("ln_w")->ptr), dim, 0.5f, 1.5f);
    fill_random_fp16(static_cast<half*>(engine.tensors().get("ff_w1")->ptr), dim * ff_dim, -0.1f, 0.1f);
    fill_random_fp16(static_cast<half*>(engine.tensors().get("ff_w2")->ptr), ff_dim * dim, -0.1f, 0.1f);
    
    // Build forward pass
    CommandBuffer cb;
    
    // 1. RMSNorm
    cb.add_rmsnorm("h_norm", "hidden", "ln_w", 1e-5f);
    
    // 2. FF up projection (need to reshape h_norm for matmul)
    // For simplicity, treat [batch, seq, dim] as [batch*seq, dim]
    cb.add_matmul("ff_h", "h_norm", "ff_w1");
    
    // 3. SiLU activation
    cb.add_silu("ff_act", "ff_h");
    
    // 4. FF down projection
    cb.add_matmul("ff_out", "ff_act", "ff_w2");
    
    // 5. Residual add
    cb.add_add("output", "hidden", "ff_out");
    
    std::cout << "  Command buffer: " << cb.size() << " commands" << std::endl;
    
    // Execute
    engine.execute(cb);
    engine.sync();
    
    // Verify output has reasonable values (not NaN/Inf)
    auto output = to_host(static_cast<half*>(engine.tensors().get("output")->ptr), batch * seq * dim);
    
    int valid_count = 0;
    for (size_t i = 0; i < output.size(); i++) {
        if (std::isfinite(output[i]) && std::abs(output[i]) < 100.0f) {
            valid_count++;
        }
    }
    
    float valid_ratio = (float)valid_count / output.size();
    std::cout << "  Valid outputs: " << (valid_ratio * 100.0f) << "%" << std::endl;
    
    assert(valid_ratio > 0.95f);  // At least 95% should be valid
    
    std::cout << "PASSED" << std::endl;
}

// El argmax del muestreo a temperatura 0 contra la CPU: el vocabulario de MiniCPM5 (130.560), uno
// impar (la cola que no llena un float4), la entrada desalineada (camino escalar), empates (gana el
// índice más bajo) y NaN (no gana). Comprobaciones explícitas: assert no hace nada en Release.
void test_argmax_kernel() {
    std::cout << "Test: ARGMAX kernel... ";
    const auto fail = [](const std::string& why) { std::cerr << "FAILED: " << why << std::endl; std::exit(1); };
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-30.0f, 30.0f);
    half* dinput = nullptr;
    int32_t* dout = nullptr;
    cudaMalloc(&dinput, (130560 + 8) * sizeof(half));
    cudaMalloc(&dout, sizeof(int32_t));
    struct Case { int vocab, offset; std::vector<int> ties; bool nans; };
    for (const Case& c : {Case{130560, 0, {}, false}, Case{1001, 0, {}, false}, Case{130560, 1, {}, false},
                          Case{130560, 0, {90001, 7, 4000}, false}, Case{4096, 0, {}, true}}) {
        std::vector<half> host(c.vocab);
        for (auto& h : host) h = __float2half(dist(rng));
        for (int i : c.ties) host[i] = __float2half(40.0f);
        if (c.nans) for (int i = 0; i < c.vocab; i += 3) host[i] = __float2half(std::nanf(""));
        int want = 0;
        float best = -1e30f;
        for (int i = 0; i < c.vocab; ++i) {
            const float v = __half2float(host[i]);
            if (v > best) { best = v; want = i; }
        }
        cudaMemcpy(dinput + c.offset, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice);
        kernels::launch_argmax_fp16(dinput + c.offset, dout, c.vocab, nullptr);
        int32_t got = -1;
        cudaMemcpy(&got, dout, sizeof(got), cudaMemcpyDeviceToHost);
        if (got != want) fail("vocabulario " + std::to_string(c.vocab) + ": " + std::to_string(got) + " en vez de " + std::to_string(want));
    }
    cudaFree(dinput);
    cudaFree(dout);
    std::cout << "PASSED" << std::endl;
}

// Suma + RMSNorm contra la CPU: el camino vectorizado (2048, el ancho de MiniCPM5, y 5376) y el de uno
// en uno (un ancho impar), también con el residuo escrito encima de la entrada, como lo usa el grafo.
void test_fused_add_rmsnorm_kernel() {
    std::cout << "Test: FUSED_ADD_RMSNORM kernel... ";
    const auto fail = [](const std::string& why) { std::cerr << "FAILED: " << why << std::endl; std::exit(1); };
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (const int dim : {2048, 5376, 1001}) {
        for (const bool in_place : {false, true}) {
            const int rows = 3;
            const size_t n = size_t(rows) * dim;
            std::vector<half> ha(n), hb(n), hw(dim);
            for (auto& v : ha) v = __float2half(dist(rng));
            for (auto& v : hb) v = __float2half(dist(rng));
            for (auto& v : hw) v = __float2half(0.5f + dist(rng) * 0.1f);
            half *da, *db, *dw, *dres, *dnorm;
            cudaMalloc(&da, n * 2); cudaMalloc(&db, n * 2); cudaMalloc(&dw, dim * 2);
            cudaMalloc(&dres, n * 2); cudaMalloc(&dnorm, n * 2);
            cudaMemcpy(da, ha.data(), n * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(db, hb.data(), n * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), dim * 2, cudaMemcpyHostToDevice);
            half* out_res = in_place ? da : dres;
            kernels::launch_fused_add_rmsnorm_fp16(da, db, dw, out_res, dnorm, rows, dim, 1e-6f, nullptr);
            const auto res = to_host(out_res, n), norm = to_host(dnorm, n);
            for (int r = 0; r < rows; ++r) {
                double sum_sq = 0.0;
                for (int i = 0; i < dim; ++i) {
                    const float s = __half2float(ha[size_t(r) * dim + i]) + __half2float(hb[size_t(r) * dim + i]);
                    sum_sq += double(s) * s;
                    if (res[size_t(r) * dim + i] != __half2float(__float2half(s))) fail("residuo " + std::to_string(dim));
                }
                const float inv = float(1.0 / std::sqrt(sum_sq / dim + 1e-6));
                for (int i = 0; i < dim; ++i) {
                    const float want = res[size_t(r) * dim + i] * inv * __half2float(hw[i]);
                    if (std::abs(norm[size_t(r) * dim + i] - want) > 2e-3f + 2e-3f * std::abs(want))
                        fail("norma " + std::to_string(dim) + " en " + std::to_string(i));
                }
            }
            cudaFree(da); cudaFree(db); cudaFree(dw); cudaFree(dres); cudaFree(dnorm);
        }
    }
    std::cout << "PASSED" << std::endl;
}

int main() {
    std::cout << "==================================" << std::endl;
    std::cout << "HELIOS ENGINE - Kernel Test" << std::endl;
    std::cout << "==================================" << std::endl;
    
    // Check CUDA
    int device_count;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "ERROR: No CUDA devices found" << std::endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "CUDA Device: " << prop.name << std::endl;
    std::cout << std::endl;
    
    // Run tests
    test_add_kernel();
    test_silu_kernel();
    test_rmsnorm_kernel();
    test_embedding_pageable_mmap();
    test_matmul_fp16_kernel();
    test_gemv_fp16_small();
    test_softmax_kernel();
    test_argmax_kernel();
    test_fused_add_rmsnorm_kernel();
    test_engine_forward_simulation();
    
    std::cout << std::endl;
    std::cout << "==================================" << std::endl;
    std::cout << "ALL TESTS PASSED ✓" << std::endl;
    std::cout << "==================================" << std::endl;
    
    return 0;
}
