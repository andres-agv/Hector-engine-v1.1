// Ayudas comunes de test_gemma4_graph y las pruebas que reparte en sus ficheros.
#pragma once

#include "graph_builder.hpp"
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gemma4_graph_test {

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(1);
    }
}

inline void cuda_require(cudaError_t error, const std::string& where) {
    require(error == cudaSuccess, where + ": " + cudaGetErrorString(error));
}

inline std::vector<half> to_half(const std::vector<float>& values) {
    std::vector<half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = __float2half(values[i]);
    return result;
}

// sinteticas.cu: comandos y contratos del grafo con una configuración sintética.
void test_no_weight_rmsnorm_command(helios::Engine& engine);
void test_multitoken_ple_slice(helios::Engine& engine);
void test_heterogeneous_graph_contract(helios::Engine& engine);
void test_fused_projection_contract(helios::Engine& engine);

// El comando con la operación `op` de `commands` (falla si no hay exactamente uno).
const helios::Command& command_with_op(const helios::CommandBuffer& commands,
                                       helios::OpTypeID op, size_t occurrence = 0);

// capa_real.cu: la primera capa local real contra la referencia de CPU.
void test_real_first_local_layer(helios::Engine& engine,
                                 const std::string& path);

}  // namespace gemma4_graph_test
