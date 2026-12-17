// La parte de la caché de expertos que calcula en la CPU (ExpertCache::set_cpu_compute).
#pragma once

#include "cpu_pool.hpp"
#include "expert_cache.hpp"
#include "moe_cpu.hpp"

#include <memory>
#include <vector>

namespace helios {

class ExpertCpu : public kernels::MoeHostCompute {
public:
    explicit ExpertCpu(ExpertCache& cache);
    ~ExpertCpu() override;

    kernels::MoeHostBuffers& buffers(int H, int K) override;
    int split(const int32_t* slot_map, kernels::MoeHostBuffers& b, int K) override;
    void compute(const int32_t* slot_map, kernels::MoeHostBuffers& b, const kernels::MoeHostShape& shape) override;

    // Con el token terminado: sube los que más se usan de los que no están en VRAM.
    void after_token();
    void report() const;

private:
    struct Missing { size_t layer; int32_t expert; };

    float& score(size_t layer, int32_t expert) { return scores_[layer * cache_.E_ + size_t(expert)]; }

    ExpertCache& cache_;
    CpuPool pool_;
    moe_cpu::Runner runner_;
    std::unique_ptr<kernels::MoeHostBuffers> buffers_;
    std::vector<moe_cpu::Expert> work_;      // los de la capa en curso
    std::vector<Missing> missing_;           // los de este token, todas las capas
    std::vector<float> factors_[2];          // [capas, E] de gate_up y down; 1 si el formato no lleva
    std::vector<float> scores_;              // [capas, E]: usos recientes, con olvido
    std::vector<uint8_t> touched_;           // [capas, E]: ya se leyó alguna vez
    int promotions_ = 16;                    // subidas como mucho por token
    uint64_t tokens_ = 0, computed_ = 0, promoted_ = 0;
    double compute_s_ = 0.0, promote_s_ = 0.0;
};

}  // namespace helios
