#include "uso.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace helios::qwen35_refine {

ExpertUsage::ExpertUsage(uint32_t experts) : experts_(experts) {}

void ExpertUsage::print_header() const {
    std::cout << "capa  usados  para el 90%  99%  99,9% de las elecciones   el más usado" << std::endl;
}

void ExpertUsage::add_layer(uint32_t layer, const std::vector<int32_t>& routes) {
    const uint32_t E = experts_;
    std::vector<uint64_t> count(E, 0);
    for (int32_t e : routes) ++count[size_t(e)];
    usage_.push_back(count);
    std::vector<uint64_t> sorted = count;
    std::sort(sorted.rbegin(), sorted.rend());
    const uint64_t total = routes.size();
    const auto needed = [&](double share) {
        uint64_t sum = 0; uint32_t n = 0;
        while (n < E && double(sum) < share * double(total)) sum += sorted[n++];
        return n;
    };
    uint32_t used = 0;
    for (uint64_t c : count) used += c > 0;
    std::printf("%4u  %6u  %11u  %3u  %5u   %.1f %%\n", layer, used, needed(0.90), needed(0.99), needed(0.999),
                100.0 * double(sorted[0]) / double(total));
    std::fflush(stdout);
}

void ExpertUsage::print_summary() const {
    // Es optimista: con otro texto los más usados no serán los mismos.
    std::cout << "\nquedándose con los N más usados de cada capa, elecciones que caen fuera:" << std::endl;
    for (uint32_t keep : {128u, 160u, 192u, 208u, 224u, 240u}) {
        uint64_t missed = 0, total = 0;
        for (auto count : usage_) {
            std::sort(count.rbegin(), count.rend());
            for (uint32_t e = 0; e < experts_; ++e) { total += count[e]; if (e >= keep) missed += count[e]; }
        }
        std::printf("  N = %3u (%.0f %% de los expertos): %.3f %%\n", keep, 100.0 * keep / experts_,
                    100.0 * double(missed) / double(total));
    }
    // Para comparar dos textos: el uso crudo.
    if (const char* dump = std::getenv("QWEN35_USO_VOLCADO")) {
        std::ofstream f(dump, std::ios::binary);
        for (const auto& count : usage_) f.write(reinterpret_cast<const char*>(count.data()), std::streamsize(count.size() * 8));
    }
}

}  // namespace helios::qwen35_refine
