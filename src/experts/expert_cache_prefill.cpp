// src/experts/expert_cache_prefill.cpp
// Prefill corto con los expertos que no están en VRAM calculados en la CPU (kernels/moe/moe_prefill_host.hpp).
//
// Apagado por defecto: HELIOS_PREFILL_CPU=1 lo enciende. Hasta qué longitud lo decide cada capa (mientras a cada
// experto le toquen de media menos de MOE_GEMM_MIN_ROWS tokens; ver moe_prefill_host.hpp); HELIOS_PREFILL_CPU_MAX
// fija en su lugar un tope en tokens. Lee los expertos de donde estén en la RAM: la reserva, la copia completa o el
// anillo del mapeo. Solo formatos que la CPU sabe calcular sin factores (hq44 y hq52), mirados en cada capa:
// el Gemma 26B «d52» lleva el `down` en HQ52 en unas capas y en HQ44 en otras, y tomar el de la primera capa
// para todas leía mal los bloques (NaN y lecturas fuera de sitio, 2026-12-19). Los expertos de la
// CPU redondean distinto que los de la GPU: el texto puede cambiar respecto a calcularlo todo en la GPU.

#include "expert_cache.hpp"
#include "cpu_pool.hpp"
#include "moe_cpu.hpp"
#include "moe_prefill_host.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace helios {

class ExpertPrefillCpu : public kernels::MoePrefillHost {
public:
    ExpertPrefillCpu(ExpertCache& cache, int max_tokens, int threads) : cache_(cache), max_tokens_(max_tokens), pool_(threads) {}

    int max_tokens() const override { return max_tokens_; }

    static moe_cpu::Format format_of(kernels::MoeWeights w) {
        return w == kernels::MoeWeights::HQ44 ? moe_cpu::Format::HQ44 : w == kernels::MoeWeights::HQ52 ? moe_cpu::Format::HQ52
                                                                                                       : moe_cpu::Format::None;
    }
    bool accepts(kernels::MoeWeights gate_up, kernels::MoeWeights down) const override {
        return format_of(gate_up) != moe_cpu::Format::None && format_of(down) != moe_cpu::Format::None;
    }

    void compute(const int32_t* slot_map, const kernels::MoePrefillPick* picks, int count, const uint16_t* inputs,
                 int L, int H, int I, int P, kernels::MoeWeights gate_up, kernels::MoeWeights down, kernels::MoeActivation act,
                 float* sums) override {
        const auto t = std::chrono::steady_clock::now();
        const size_t i = size_t(slot_map - cache_.maps_) / cache_.E_;
        const ExpertCache::Layer& layer = cache_.layers_.at(i);
        const auto where = [&](const ExpertCache::Part& p, int32_t expert) -> const uint8_t* {
            const int32_t slot = layer.slot_of[size_t(expert)];
            if (slot >= 0) throw std::runtime_error("prefill en CPU: el experto está en VRAM");
            if (cache_.reserve_) return p.reserve + size_t(-1 - slot) * p.stride;
            if (cache_.mapeo_) return p.ring + size_t(-1 - slot) * p.stride;
            return p.all + size_t(expert) * p.stride;
        };
        experts_.resize(size_t(count));
        for (int c = 0; c < count; ++c) {
            moe_cpu::BatchExpert& e = experts_[size_t(c)];
            e.gate_up = where(layer.gate_up, picks[c].expert);
            e.down = where(layer.down, picks[c].expert);
            e.tokens = picks[c].tokens;
            e.weights = picks[c].weights;
            e.count = picks[c].count;
        }
        moe_cpu::Shape s;
        s.H = H;
        s.I = I;
        s.P = P;
        s.gate_up = format_of(gate_up);
        s.down = format_of(down);
        // El tamaño de cada experto tiene que ser el de esos formatos: si no, la capa no es lo que parece.
        if (moe_cpu::row_bytes(s.gate_up, H) * size_t(2 * I) != layer.gate_up.stride ||
            moe_cpu::row_bytes(s.down, P) * size_t(H) != layer.down.stride)
            throw std::runtime_error("prefill en CPU: el tamaño de los expertos no cuadra con su formato");
        s.act = act.kind == 2 ? moe_cpu::Activation::Inkling : act.kind == 1 ? moe_cpu::Activation::Silu : moe_cpu::Activation::Gelu;
        s.gate_cap = act.gate_cap;
        s.up_cap = act.up_cap;
        if (!moe_cpu::fits(s.gate_up, s.H) || !moe_cpu::fits(s.down, s.P)) throw std::runtime_error("prefill en CPU: dimensiones no contempladas");
        moe_cpu::run_batch(pool_, s, experts_.data(), count, inputs, L, sums);
        ++layers_;
        experts_done_ += uint64_t(count);
        seconds_ += ExpertCache::seconds_since(t);
    }

    ~ExpertPrefillCpu() override {
        if (layers_) {
            std::cerr << "[prefill en CPU] " << pool_.threads() << " hilos, " << layers_ << " capas, " << experts_done_
                      << " expertos, " << seconds_ * 1e3 / double(layers_) << " ms por capa" << std::endl;
        }
    }

private:
    ExpertCache& cache_;
    int max_tokens_;
    CpuPool pool_;
    std::vector<moe_cpu::BatchExpert> experts_;
    uint64_t layers_ = 0, experts_done_ = 0;
    double seconds_ = 0.0;
};

void ExpertCache::start_prefill_cpu() {
    const char* on = std::getenv("HELIOS_PREFILL_CPU");
    if (!on || *on != '1' || layers_.empty() || !moe_cpu::supported()) return;
    const char* max = std::getenv("HELIOS_PREFILL_CPU_MAX");
    const char* threads = std::getenv("HELIOS_EXPERTOS_CPU_HILOS");
    const int max_tokens = max && *max ? std::atoi(max) : 0;
    prefill_ = std::make_unique<ExpertPrefillCpu>(*this, max_tokens, threads && *threads ? std::atoi(threads) : 0);
    for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_prefill_host(maps_ + i * E_, prefill_.get());
    if (max_tokens > 0) std::cerr << "[prefill en CPU] encendido hasta " << max_tokens << " tokens" << std::endl;
    else std::cerr << "[prefill en CPU] encendido mientras cada experto tenga de media menos de " << kernels::MOE_GEMM_MIN_ROWS
                   << " tokens" << std::endl;
}

void ExpertCache::stop_prefill_cpu() {
    if (!prefill_) return;
    for (size_t i = 0; i < layers_.size(); ++i) kernels::set_moe_prefill_host(maps_ + i * E_, nullptr);
    prefill_.reset();
}

}  // namespace helios
