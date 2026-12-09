// Comprobaciones de CUDA y cuBLAS y medida de tiempos, comunes a hnf_refine y qwen35_refine.
#pragma once

#include <chrono>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace helios::refine {

void check(cudaError_t error, const std::string& what);
void check(cublasStatus_t status, const std::string& what);
double seconds_since(std::chrono::steady_clock::time_point start);

}  // namespace helios::refine
