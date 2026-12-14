// tests/test_engine_capture.cpp
// Un kernel que falla mientras se graba el CUDA Graph no puede dejar el stream capturando: si
// se queda así, todo lo que se lance después falla, de cualquier sesión, hasta reiniciar.
// Se prueba en las dos entradas con grafo: la de un solo grafo por decode y la que regraba.
#include "engine.hpp"

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace helios;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    require(cudaStreamIsCapturing(stream, &status) == cudaSuccess, "cudaStreamIsCapturing");
    return status != cudaStreamCaptureStatusNone;
}

template<typename Run>
void case_for(const char* name, Run run) {
    cudaStream_t stream = nullptr;
    require(cudaStreamCreate(&stream) == cudaSuccess, "no pude crear el stream");
    {
        EngineConfig config;
        config.stream = stream;
        Engine engine(config);
        engine.tensors().allocate_and_register("x", {1, 64}, dtype::FP16());
        engine.tensors().allocate_and_register("y", {1, 64}, dtype::FP16());

        bool fail = true;
        int launched = 0;
        engine.register_kernel(op::SILU(), [&](ExecContext& ctx, const Command&) {
            if (fail) throw std::runtime_error("dimensiones que el kernel rechaza");
            require(cudaMemsetAsync(ctx.output->ptr, 0, 128, ctx.stream) == cudaSuccess, "memset");
            ++launched;
        });
        CommandBuffer commands;
        commands.add_silu("y", "x");

        bool thrown = false;
        try {
            run(engine, commands);
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        require(thrown, std::string(name) + ": el fallo del kernel tiene que llegar al que llama");
        require(!capturing(stream), std::string(name) + ": el stream se quedó capturando tras el fallo");

        // Y el motor sigue sirviendo: el siguiente turno graba y lanza con normalidad.
        fail = false;
        run(engine, commands);
        run(engine, commands);
        require(cudaStreamSynchronize(stream) == cudaSuccess, std::string(name) + ": el stream no se recupera");
        require(cudaGetLastError() == cudaSuccess, std::string(name) + ": queda un error de CUDA pendiente");
        require(launched >= 1, std::string(name) + ": después del fallo no se lanzó nada");
        require(!capturing(stream), std::string(name) + ": captura abierta al acabar");
    }
    cudaStreamDestroy(stream);
    std::cout << "  " << name << ": bien" << std::endl;
}

} // namespace

int main() {
    try {
        case_for("execute_graph_replay", [](Engine& e, const CommandBuffer& c) { e.execute_graph_replay(c); });
        case_for("execute_graphed", [](Engine& e, const CommandBuffer& c) { e.execute_graphed(c); });
    } catch (const std::exception& e) {
        std::cerr << "FAIL EngineCaptureTest: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "PASS EngineCaptureTest" << std::endl;
    return 0;
}
