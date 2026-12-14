// Grafo CUDA por tramos para el decode.
//
// Con los expertos en RAM (caché de expertos en modo mapeo o con reserva), el MoE de cada capa
// espera a la CPU: lee los índices del router y sube los expertos que faltan. Ese comando no se
// puede grabar, y antes eso apagaba el grafo de todo el token. Aquí se graba un grafo por tramo
// entre esos comandos y ellos se ejecutan sueltos, en el mismo stream y en su orden.

#include "engine.hpp"
#include "../kernels/kernels.hpp"

#include <cstdio>

namespace helios {

// CUDA Graph no puede grabar un kernel que lea memoria paginable de Linux (las tablas de
// embedding mapeadas del fichero): esas filas se leen antes del grafo, y sus salidas alimentan
// lo grabado en el mismo stream. Los cortes sin copia (split_qkv, split_half) solo cambian
// punteros en la CPU y van también delante.
bool Engine::is_noncapturable(const Command& cmd) const {
    static const OpTypeID split_qkv = OpTypeRegistry::instance().get_id("split_qkv");
    static const OpTypeID split_half = OpTypeRegistry::instance().get_id("split_half");
    if (cmd.op == split_qkv || cmd.op == split_half) return true;
    if (cmd.op == op::EMBEDDING() && cmd.inputs.size() >= 2) {
        const TensorInfo* table = const_cast<TensorRegistry&>(tensors_).get(cmd.inputs[1]);
        return table && table->file_mapped;
    }
    return false;
}

void Engine::execute_graph_segments(const CommandBuffer& commands, uint32_t slot_index) {
    SegmentSet& set = segments_.at(slot_index);
    const bool fetching = kernels::moe_fetch_any();
    const auto& cmds = commands.commands();
    for (const auto& cmd : cmds)
        if (is_noncapturable(cmd)) execute_command(cmd);

    if (set.valid) {
        size_t next = 0;
        bool open = false;
        for (const auto& cmd : cmds) {
            if (is_noncapturable(cmd)) continue;
            if (is_host_synchronized(cmd, fetching)) {
                if (open) cudaGraphLaunch(set.graphs.at(next++).exec, config_.stream);
                open = false;
                execute_command(cmd);
            } else {
                open = true;
            }
        }
        if (open) cudaGraphLaunch(set.graphs.at(next++).exec, config_.stream);
        return;
    }

    // Primera vez: se graba cada tramo y se lanza en el momento, así este token también sale.
    cudaStreamSynchronize(config_.stream);
    cudaGetLastError();
    std::vector<GraphSlot> graphs;
    bool ok = true;
    size_t i = 0;
    while (i < cmds.size()) {
        const Command& cmd = cmds[i];
        if (is_noncapturable(cmd)) { ++i; continue; }
        if (!ok || is_host_synchronized(cmd, fetching)) { execute_command(cmd); ++i; continue; }

        const size_t start = i;
        bool captured = cudaStreamBeginCapture(config_.stream, cudaStreamCaptureModeThreadLocal) ==
                        cudaSuccess;
        {
            // Si BeginCapture falló no hay nada que cerrar.
            CaptureGuard guard{config_.stream, captured};
            for (; i < cmds.size() && !is_host_synchronized(cmds[i], fetching); ++i) {
                if (!captured || is_noncapturable(cmds[i])) continue;
                auto it = kernels_.find(cmds[i].op);
                if (it == kernels_.end()) { captured = false; continue; }
                ExecContext ctx{tensors_, scratch_, config_.stream, &tensors_, nullptr, {}};
                resolve_tensors(ctx, cmds[i]);
                it->second(ctx, cmds[i]);
            }
            guard.armed = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t end = cudaStreamEndCapture(config_.stream, &graph);
        GraphSlot g;
        if (captured && graph && end == cudaSuccess &&
            cudaGraphInstantiate(&g.exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
            g.graph = graph;
            g.valid = true;
            cudaGraphLaunch(g.exec, config_.stream);
            graphs.push_back(g);
            continue;
        }
        // El tramo no se pudo grabar: no se ejecutó nada de él. Va suelto, y el resto también.
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
        static bool warned = false;
        if (!warned) {
            fprintf(stderr, "[engine] grafo por tramos no disponible (%s); decode sin grafo\n",
                    cudaGetErrorString(end));
            warned = true;
        }
        ok = false;
        for (size_t j = start; j < i; ++j)
            if (!is_noncapturable(cmds[j])) execute_command(cmds[j]);
    }
    if (!ok) {
        for (GraphSlot& g : graphs) {
            cudaGraphExecDestroy(g.exec);
            cudaGraphDestroy(g.graph);
        }
        return;
    }
    for (GraphSlot& g : set.graphs) {
        if (g.exec) cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
    }
    set.graphs = std::move(graphs);
    set.valid = true;
    fprintf(stderr, "[engine] CUDA Graph por tramos: %zu grafos entre comandos que esperan a la CPU\n",
            set.graphs.size());
}

}  // namespace helios
