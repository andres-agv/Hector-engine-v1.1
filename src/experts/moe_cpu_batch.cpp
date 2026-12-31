// src/experts/moe_cpu_batch.cpp
// Expertos en la CPU con varios tokens cada uno (moe_cpu::run_batch), para el prefill corto.
//
// En un prefill de unas decenas de tokens casi todos los expertos de cada capa salen elegidos, y la
// GPU leía los que no están en VRAM por PCIe (~11 GB/s en la 2080 Ti): unos 0,6 s de los ~1,1 s que
// tardaba un mensaje de 40 tokens con el Qwen4 35B. La CPU los lee de la RAM a unas tres veces eso.
// Cada tarea toma un trozo de filas de un experto y lo aplica a todos sus tokens seguidos, así que
// cada trozo de pesos se lee de la RAM una sola vez.

#include "moe_cpu.hpp"
#include "cpu_pool.hpp"

#include <algorithm>
#include <vector>

namespace helios {
namespace moe_cpu {
namespace {
constexpr int ROWS_PER_TASK = 64;
}  // namespace

void run_batch(CpuPool& pool, const Shape& s, const BatchExpert* experts, int count, const uint16_t* inputs, int L,
               float* sums) {
    if (count <= 0) return;
    // Entradas preparadas, una por token que use algún experto de la lista.
    std::vector<int> used(static_cast<size_t>(L), 0);
    for (int e = 0; e < count; ++e)
        for (int t = 0; t < experts[e].count; ++t) used[size_t(experts[e].tokens[t])] = 1;
    std::vector<Input> input(static_cast<size_t>(L));
    std::vector<int> needed;
    for (int t = 0; t < L; ++t) if (used[size_t(t)]) needed.push_back(t);
    pool.run(int(needed.size()), [&](int i) {
        const int t = needed[size_t(i)];
        std::vector<float> wide(size_t(s.H));
        widen(inputs + size_t(t) * s.H, s.H, wide.data());
        prepare(wide.data(), s.H, input[size_t(t)]);
    });
    // Cada (experto, token) tiene su sitio en los búferes: first[e] marca dónde empiezan los del experto e.
    std::vector<size_t> first(size_t(count) + 1, 0);
    for (int e = 0; e < count; ++e) first[size_t(e) + 1] = first[size_t(e)] + size_t(experts[e].count);
    const size_t pairs = first[size_t(count)];
    std::vector<float> gate_up(pairs * 2 * s.I), hidden(pairs * s.P), rows(pairs * s.H);
    std::vector<Input> down_input(pairs);

    const size_t gate_row = row_bytes(s.gate_up, s.H), down_row = row_bytes(s.down, s.P);
    const int gate_tasks = (2 * s.I + ROWS_PER_TASK - 1) / ROWS_PER_TASK, down_tasks = (s.H + ROWS_PER_TASK - 1) / ROWS_PER_TASK;
    pool.run(count * gate_tasks, [&](int task) {
        const int e = task / gate_tasks, row0 = task % gate_tasks * ROWS_PER_TASK, rows_here = std::min(ROWS_PER_TASK, 2 * s.I - row0);
        const uint8_t* w = experts[e].gate_up + size_t(row0) * gate_row;
        for (int t = 0; t < experts[e].count; ++t)
            rows_dot(s.gate_up, w, rows_here, input[size_t(experts[e].tokens[t])], &gate_up[(first[size_t(e)] + size_t(t)) * 2 * s.I + row0]);
    });
    pool.run(int(pairs), [&](int pair) {
        const int e = int(std::upper_bound(first.begin(), first.end(), size_t(pair)) - first.begin()) - 1;
        float* both = &gate_up[size_t(pair) * 2 * s.I];
        if (const float factor = experts[e].gate_up_factor; factor != 1.0f)
            for (int i = 0; i < 2 * s.I; ++i) both[i] *= factor;
        gate(s.act, both, s.I, s.P, &hidden[size_t(pair) * s.P], s.gate_cap, s.up_cap);
        prepare(&hidden[size_t(pair) * s.P], s.P, down_input[size_t(pair)]);
    });
    pool.run(count * down_tasks, [&](int task) {
        const int e = task / down_tasks, row0 = task % down_tasks * ROWS_PER_TASK, rows_here = std::min(ROWS_PER_TASK, s.H - row0);
        const uint8_t* w = experts[e].down + size_t(row0) * down_row;
        for (int t = 0; t < experts[e].count; ++t)
            rows_dot(s.down, w, rows_here, down_input[first[size_t(e)] + size_t(t)], &rows[(first[size_t(e)] + size_t(t)) * s.H + row0]);
    });
    // La suma ponderada, por tokens: cada hilo los suyos, sin pisarse.
    std::vector<std::vector<std::pair<size_t, float>>> per_token(static_cast<size_t>(L));
    for (int e = 0; e < count; ++e)
        for (int t = 0; t < experts[e].count; ++t)
            per_token[size_t(experts[e].tokens[t])].push_back({first[size_t(e)] + size_t(t), experts[e].weights[t] * experts[e].down_factor});
    pool.run(L, [&](int t) {
        float* out = sums + size_t(t) * s.H;
        for (const auto& [pair, weight] : per_token[size_t(t)]) accumulate(&rows[pair * s.H], weight, s.H, out);
    });
}

}  // namespace moe_cpu
}  // namespace helios
