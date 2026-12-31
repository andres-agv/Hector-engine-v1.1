// expert_cache_cpu.cpp
// Los expertos que no están en la VRAM, calculados por la CPU en decode (kernels/moe/moe_host.cu).
//
// Con un 35B en 8 GB faltan 50-70 expertos por token y subirlos cuesta 0,4 ms cada uno; calcularlos
// en la RAM, unos 0,05. Como un fallo ya no obliga a subir nada, la VRAM se queda con los más
// usados (una cuenta con olvido por experto) en vez de con los últimos.

#include "expert_cache_cpu.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace helios {
namespace {

// Lo que conserva la cuenta de usos de un token al siguiente, y cuánto más tiene que usarse el de
// fuera para echar al de dentro. Elegidos simulando 404 tokens del Qwen4 35B (2026-12-17) con un
// coste de 0,07 ms por experto en la CPU y 0,4 por subida: con 35 huecos, la política de siempre
// (sube todo lo que falta) pide 62 subidas por token; esta, 6, a cambio de 91 cálculos en vez de 62.
constexpr float kKeep = 0.95f;
constexpr float kMargin = 3.0f;

int env_int(const char* name, int otherwise) {
    const char* value = std::getenv(name);
    return value && *value ? std::atoi(value) : otherwise;
}

moe_cpu::Format format_of(kernels::MoeWeights w) {
    return w == kernels::MoeWeights::HQ44    ? moe_cpu::Format::HQ44
           : w == kernels::MoeWeights::HQ52  ? moe_cpu::Format::HQ52
           : w == kernels::MoeWeights::HQ31G16 ? moe_cpu::Format::HQ31G16
           : w == kernels::MoeWeights::NVFP4 ? moe_cpu::Format::NVFP4
           : w == kernels::MoeWeights::MXFP8 ? moe_cpu::Format::MXFP8
                                             : moe_cpu::Format::None;
}

}  // namespace

bool ExpertCache::set_cpu_compute() {
    if (layers_.empty() || !mapeo_ || !moe_cpu::supported()) return false;
    for (const Layer& layer : layers_) {
        for (const char* which : {"gate_up", "down"}) {
            const DTypeID type = engine_.tensors().at(expert_name(arch_prefix_, layer.index, which)).dtype;
            if (type != dtype::HQ44() && type != dtype::HQ52() && type != dtype::HQ31G16() && type != dtype::NVFP4() &&
                type != dtype::MXFP8())
                return false;
        }
    }
    cpu_ = std::make_unique<ExpertCpu>(*this);
    return true;
}

ExpertCpu::ExpertCpu(ExpertCache& cache)
    : cache_(cache), pool_(env_int("HELIOS_EXPERTOS_CPU_HILOS", 0)), runner_(pool_),
      scores_(cache.layers_.size() * cache.E_, 0.0f), touched_(cache.layers_.size() * cache.E_, 0),
      promotions_(env_int("HELIOS_EXPERTOS_CPU_SUBIDAS", 16)) {
    // Los factores de nvfp4 están en la VRAM, un FP32 por experto.
    for (int which = 0; which < 2; ++which) {
        factors_[which].assign(cache_.layers_.size() * cache_.E_, 1.0f);
        for (size_t i = 0; i < cache_.layers_.size(); ++i) {
            const uint32_t index = cache_.layers_[i].index;
            const char* part = which ? "down" : "gate_up";
            if (cache_.engine_.tensors().at(ExpertCache::expert_name(cache_.arch_prefix_, index, part)).dtype != dtype::NVFP4()) continue;
            const TensorInfo& factor = cache_.engine_.tensors().at(cache_.arch_prefix_ + ".layer" + std::to_string(index) +
                                                                   ".moe.expert_factors." + part);
            if (factor.dtype != dtype::FP32() || factor.numel() != cache_.E_) throw std::runtime_error("expertos en CPU: factor inválido");
            if (cudaMemcpy(&factors_[which][i * cache_.E_], factor.ptr, size_t(cache_.E_) * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
                throw std::runtime_error("expertos en CPU: no pude leer los factores");
        }
    }
    // Con perfil, la cuenta empieza donde se quedaría tras muchos tokens con esos usos: si empezara en
    // cero, cualquier experto que fallara un par de veces echaría a los del perfil.
    if (!cache_.profile_counts_.empty() && cache_.profile_tokens_) {
        const float scale = 1.0f / ((1.0f - kKeep) * float(cache_.profile_tokens_));
        for (size_t j = 0; j < scores_.size(); ++j) scores_[j] = float(cache_.profile_counts_[j]) * scale;
    }
    for (size_t i = 0; i < cache_.layers_.size(); ++i) kernels::set_moe_host_compute(cache_.maps_ + i * cache_.E_, this);
}

ExpertCpu::~ExpertCpu() {
    for (size_t i = 0; i < cache_.layers_.size(); ++i) kernels::set_moe_host_compute(cache_.maps_ + i * cache_.E_, nullptr);
}

kernels::MoeHostBuffers& ExpertCpu::buffers(int H, int K) {
    if (!buffers_) buffers_ = std::make_unique<kernels::MoeHostBuffers>(H, K);
    return *buffers_;
}

int ExpertCpu::split(const int32_t* slot_map, kernels::MoeHostBuffers& b, int K) {
    const size_t i = size_t(slot_map - cache_.maps_) / cache_.E_;
    const ExpertCache::Layer& layer = cache_.layers_.at(i);
    work_.clear();
    std::vector<platform::Range> cold;
    int on_gpu = 0;
    for (int k = 0; k < K; ++k) {
        const int32_t expert = b.indices[k];
        if (expert < 0 || uint32_t(expert) >= cache_.E_) throw std::runtime_error("expertos en CPU: id fuera de la capa");
        score(i, expert) += 1.0f;
        cache_.count_use(i, expert);
        if (layer.slot_of[size_t(expert)] >= 0) {
            b.gpu_indices[on_gpu] = expert;
            b.gpu_weights[on_gpu++] = b.weights[k];
            continue;
        }
        const ExpertCache::Part &g = layer.gate_up, &d = layer.down;
        const uint8_t *gate_up = g.all + size_t(expert) * g.stride, *down = d.all + size_t(expert) * d.stride;
        const size_t at = i * cache_.E_ + size_t(expert);
        work_.push_back({gate_up, down, b.weights[k], factors_[0][at], factors_[1][at]});
        missing_.push_back({i, expert});
        uint8_t& seen = touched_[at];
        if (!seen) {
            seen = 1;
            cold.push_back({gate_up, g.stride});
            cold.push_back({down, d.stride});
        }
    }
    // La primera vez puede estar en el disco: se pide entero de golpe, no página a página.
    if (!cold.empty()) platform::prefetch(cold);
    return on_gpu;
}

void ExpertCpu::compute(const int32_t*, kernels::MoeHostBuffers& b, const kernels::MoeHostShape& shape) {
    const auto t = std::chrono::steady_clock::now();
    moe_cpu::Shape s;
    s.H = shape.H;
    s.I = shape.I;
    s.P = shape.P;
    s.gate_up = format_of(shape.gate_up);
    s.down = format_of(shape.down);
    s.act = shape.act.kind == 2   ? moe_cpu::Activation::Inkling
            : shape.act.kind == 1 ? moe_cpu::Activation::Silu
                                  : moe_cpu::Activation::Gelu;
    s.gate_cap = shape.act.gate_cap;
    s.up_cap = shape.act.up_cap;
    if (!moe_cpu::fits(s.gate_up, s.H) || !moe_cpu::fits(s.down, s.P)) {
        throw std::runtime_error("expertos en CPU: formato o dimensiones no contemplados");
    }
    runner_.run(s, b.input, work_.data(), int(work_.size()), b.sums);
    computed_ += work_.size();
    compute_s_ += ExpertCache::seconds_since(t);
}

void ExpertCpu::after_token() {
    ++tokens_;
    ++cache_.clock_;
    ++cache_.tokens_;
    const auto t = std::chrono::steady_clock::now();
    // De los que faltaron en este token, los que más ganan al menos usado de su capa.
    struct Swap { float gain; size_t layer; int32_t expert; uint32_t slot; };
    std::vector<Swap> swaps;
    if (promotions_ > 0) {
        // Con varias pasadas por capa (Inkling 2), una capa sale varias veces: se juntan.
        std::sort(missing_.begin(), missing_.end(), [](const Missing& a, const Missing& b) {
            return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
        });
        size_t last = SIZE_MAX;
        uint32_t coldest = 0;
        for (const Missing& m : missing_) {
            const ExpertCache::Layer& layer = cache_.layers_[m.layer];
            if (m.layer != last) {
                last = m.layer;
                for (uint32_t s = coldest = 0; s < cache_.slots_; ++s)
                    if (score(m.layer, layer.expert_in[s]) < score(m.layer, layer.expert_in[coldest])) coldest = s;
            }
            const float gain = score(m.layer, m.expert) - score(m.layer, layer.expert_in[coldest]);
            // Uno por capa y token: el hueco más frío ya no lo es tras cambiarlo.
            if (gain <= kMargin) continue;
            if (!swaps.empty() && swaps.back().layer == m.layer) {
                if (gain > swaps.back().gain) swaps.back() = {gain, m.layer, m.expert, coldest};
            } else {
                swaps.push_back({gain, m.layer, m.expert, coldest});
            }
        }
        const size_t keep = std::min(swaps.size(), size_t(promotions_));
        std::partial_sort(swaps.begin(), swaps.begin() + std::ptrdiff_t(keep), swaps.end(),
                          [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        swaps.resize(keep);
    }
    missing_.clear();
    for (const Swap& s : swaps) {
        ExpertCache::Layer& layer = cache_.layers_[s.layer];
        for (const ExpertCache::Part* p : {&layer.gate_up, &layer.down}) {
            cache_.upload(*p, p->all + size_t(s.expert) * p->stride, s.slot);
        }
        layer.slot_of[size_t(layer.expert_in[s.slot])] = -1;
        layer.slot_of[size_t(s.expert)] = int32_t(s.slot);
        layer.expert_in[s.slot] = s.expert;
        layer.last_used[s.slot] = cache_.clock_;
        cache_.push_map(s.layer);
    }
    promoted_ += swaps.size();
    cache_.uploads_ += swaps.size();
    for (float& v : scores_) v *= kKeep;
    promote_s_ += ExpertCache::seconds_since(t);
}

void ExpertCpu::report() const {
    if (!tokens_) return;
    std::cerr << "[expertos en la CPU] " << pool_.threads() << " hilos, " << tokens_ << " tokens: "
              << double(computed_) / double(tokens_) << " expertos por token en " << compute_s_ * 1e3 / double(tokens_)
              << " ms, " << double(promoted_) / double(tokens_) << " subidas por token en "
              << promote_s_ * 1e3 / double(tokens_) << " ms" << std::endl;
}

}  // namespace helios
