// Grafo de Gemma 4: comandos y contratos sintéticos y, con un HNF, la primera capa
// local real. Las pruebas están en tests/gemma4_graph/.
#include "gemma4_graph/comun.hpp"

using namespace gemma4_graph_test;

int main(int argc, char** argv) {
    int devices = 0;
    cuda_require(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    require(devices > 0, "CUDA device required");
    helios::Engine engine;
    helios::kernels::register_all_kernels(engine);
    test_no_weight_rmsnorm_command(engine);
    test_multitoken_ple_slice(engine);
    test_heterogeneous_graph_contract(engine);
    test_fused_projection_contract(engine);
    require(argc <= 2, "Usage: test_gemma4_graph [compact-gemma4.hnf]");
    if (argc == 2) {
        try {
            test_real_first_local_layer(engine, argv[1]);
        } catch (const std::exception& error) {
            std::cerr << "FAIL: excepción: " << error.what() << std::endl;
            return 1;
        }
    }
    return 0;
}
