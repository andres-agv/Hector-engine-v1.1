// La ventana automática de los modelos que no caben enteros en una tarjeta (src/inference/auto_window.hpp).
#include "auto_window.hpp"

#include <cstdio>

using helios::WindowPlan;
using helios::choose_split_window;

static int failures = 0;
static void expect(const char* what, uint32_t got, uint32_t want) {
    if (got == want) return;
    std::printf("FALLO %s: %u, se esperaba %u\n", what, got, want);
    ++failures;
}

int main() {
    // Pierde `per_8k` huecos por cada 8k de más.
    const auto losing = [](int at_8k, int per_8k) {
        return [=](uint32_t w) {
            const int slots = at_8k - per_8k * (int(w) / 8192 - 1);
            return WindowPlan{slots > 0, uint32_t(slots > 0 ? slots : 0)};
        };
    };
    // Lo medido con el Qwen4 35B: dos GPUs, 4070 Ti y 8 GB simulados.
    expect("dos GPUs", choose_split_window(0, losing(215, 3)), 40960);
    expect("12 GB", choose_split_window(0, losing(101, 3)), 40960);
    expect("8 GB", choose_split_window(0, losing(54, 3)), 40960);
    // Contexto caro: hasta 32k basta con conservar la mitad, y por debajo solo si no.
    expect("contexto caro", choose_split_window(0, losing(40, 5)), 32768);
    expect("contexto carísimo", choose_split_window(0, losing(20, 10)), 16384);
    // Inkling 2 Mini en una RTX 5070 Laptop de 8 GB: 29 huecos con 8k, 22 con 32k y 20 con 40k.
    expect("Inkling en 8 GB", choose_split_window(0, [](uint32_t w) {
        return WindowPlan{true, w <= 8192 ? 29u : w <= 16384 ? 27u : w <= 24576 ? 24u : w <= 32768 ? 22u : 20u};
    }), 32768);
    // Topes del servidor y del modelo, también los que no son múltiplos del paso.
    expect("tope 32k", choose_split_window(32768, losing(215, 3)), 32768);
    expect("tope 20000", choose_split_window(20000, losing(215, 3)), 20000);
    expect("tope 6000", choose_split_window(6000, losing(215, 3)), 6000);
    // Cabe entero: crece hasta donde siga cabiendo, sin sacar expertos.
    const auto whole_until = [](uint32_t last) {
        return [=](uint32_t w) { return WindowPlan{true, w <= last ? 0u : 100u}; };
    };
    expect("entero hasta 50k", choose_split_window(0, whole_until(50000)), 49152);
    expect("entero siempre", choose_split_window(0, whole_until(1u << 30)), 65536);
    expect("entero solo hasta 20k", choose_split_window(0, whole_until(20000)), 16384);
    expect("entero solo con 8k", choose_split_window(0, whole_until(8192)), 8192);
    // Denso repartido: pasada cierta ventana no carga.
    expect("denso", choose_split_window(0, [](uint32_t w) { return WindowPlan{w <= 30000, 0}; }), 24576);
    // Nada cabe: la base, y el error lo da quien carga.
    expect("no cabe", choose_split_window(0, [](uint32_t) { return WindowPlan{}; }), 8192);
    if (!failures) std::printf("ventana automática: bien\n");
    return failures ? 1 : 0;
}
