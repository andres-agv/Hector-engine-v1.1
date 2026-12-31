// src/inference/auto_window.hpp
// Ventana automática de un modelo que no cabe entero en una tarjeta: repartido entre dos o
// con parte de los expertos fuera de la VRAM. Sin CUDA: el plan llega como función.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace helios {

// Lo que da el plan con una ventana.
struct WindowPlan {
    bool fits = false;     // carga, y sin perder la visión por culpa de la ventana
    uint32_t slots = 0;    // expertos por capa en VRAM; 0 si no falta ninguno
};

// Hasta el 2026-12-28 estos modelos se quedaban en 8.192, y con herramientas eso se llena en una
// tarea. Medido ese día con el Qwen4 35B: de 8k a 40k se pierden 10 huecos de 215 (dos GPUs), 101
// (4070 Ti) o 54 (8 GB simulados), y como mucho un 5 % de velocidad.
constexpr uint32_t kSplitWindowBase = 8192;
constexpr uint32_t kSplitWindowTarget = 40960;
// Por debajo de esto una búsqueda en la web o cuatro herramientas llenan la conversación a la primera:
// solo se baja si con ella se pierde más de la mitad de los expertos o no carga.
constexpr uint32_t kSplitWindowFloor = 32768;
constexpr uint32_t kSplitWindowMost = 65536;   // si no falta ningún experto y sobra VRAM
constexpr uint32_t kSplitWindowStep = 8192;

// La mayor ventana hasta el objetivo que conserva tres cuartos de los expertos que habría en VRAM
// con la base; hasta kSplitWindowFloor basta con la mitad. Si no falta ninguno, sigue subiendo mientras siga sin faltar. `cap` es el tope de
// quien carga y del modelo (0, sin tope). Si ni la base cabe, devuelve la base.
inline uint32_t choose_split_window(uint32_t cap, const std::function<WindowPlan(uint32_t)>& plan) {
    const uint32_t top = cap ? cap : kSplitWindowMost;
    const uint32_t base = std::min(kSplitWindowBase, top);
    const WindowPlan at_base = plan(base);
    if (!at_base.fits) return base;
    const auto good = [&](const WindowPlan& p, uint32_t window) {
        if (!p.fits) return false;
        if (p.slots == 0) return true;
        // Con todos dentro en la base no se saca ninguno por ganar contexto: esa caché cuesta mucho más.
        const uint64_t quarters = window <= kSplitWindowFloor ? 2 : 3;
        return at_base.slots != 0 && uint64_t(p.slots) * 4 >= uint64_t(at_base.slots) * quarters;
    };
    uint32_t window = std::min(kSplitWindowTarget, top);
    WindowPlan chosen = at_base;
    while (window > base) {
        chosen = plan(window);
        if (good(chosen, window)) break;
        window = window > base + kSplitWindowStep ? window - kSplitWindowStep : base;
    }
    if (window <= base) return base;
    if (chosen.slots != 0 || window < kSplitWindowTarget) return window;
    while (window + kSplitWindowStep <= std::min(kSplitWindowMost, top)) {
        const WindowPlan next = plan(window + kSplitWindowStep);
        if (!next.fits || next.slots != 0) break;
        window += kSplitWindowStep;
    }
    return window;
}

}  // namespace helios
