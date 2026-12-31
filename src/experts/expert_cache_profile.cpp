// expert_cache_profile.cpp
// Perfil de expertos: con qué expertos empieza la VRAM.
//
// La caché arrancaba con los expertos 0..huecos-1 de cada capa, un orden que no dice nada, e iba
// aprendiendo token a token. Con la CPU calculando los que faltan, eso se notaba: en la 2080 Ti
// (2026-12-17) el Gemma 26B empezaba a 44 tok/s y no llegaba a los 66-68 de la copia completa hasta la
// quinta pregunta, y el Qwen4 35B igual. Un perfil es la cuenta de usos de cada experto en decode,
// guardada de una sesión anterior (HELIOS_PERFIL_EXPERTOS_GUARDAR=<fichero>, al soltar la caché) y
// leída al cargar (HELIOS_PERFIL_EXPERTOS=<fichero>): la VRAM se llena directamente con los más usados
// de cada capa (fill), sin pasar por los primeros. Subir primero los de siempre y cambiarlos después
// costaba hasta 3,5 s y, peor, los cambiados salían de la caché de disco (se leen con
// POSIX_FADV_DONTNEED), así que la CPU tenía que volver a pedirlos al disco: con el 26B en caliente, la
// primera pregunta leía el prompt en 4,3 s en vez de 0,7.
// Después la caché sigue cambiando como siempre; el perfil solo decide el punto de partida.
//
// El fichero es texto: una cabecera y una línea por capa con su índice y la cuenta de cada experto.

#include "expert_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <utility>

namespace helios {
namespace {
constexpr const char* kMagic = "perfil-expertos-helios";
constexpr int kVersion = 1;
}  // namespace

void ExpertCache::save_profile() {
    const char* path = std::getenv("HELIOS_PERFIL_EXPERTOS_GUARDAR");
    if (!path || !*path || profile_saved_ || layers_.empty() || uses_.empty()) return;
    profile_saved_ = true;
    // Lo leído al cargar se suma: así un perfil se puede ir haciendo en varias sesiones.
    std::vector<uint64_t> total(uses_.begin(), uses_.end());
    uint64_t tokens = tokens_;
    if (!profile_counts_.empty()) {
        for (size_t j = 0; j < total.size(); ++j) total[j] += profile_counts_[j];
        tokens += profile_tokens_;
    }
    if (!tokens) return;
    std::ofstream out(path);
    if (!out) {
        std::cerr << "[perfil de expertos] no pude escribir " << path << std::endl;
        return;
    }
    out << kMagic << ' ' << kVersion << '\n'
        << "capas " << layers_.size() << " expertos " << E_ << " tokens " << tokens << '\n';
    for (size_t i = 0; i < layers_.size(); ++i) {
        out << layers_[i].index;
        for (uint32_t e = 0; e < E_; ++e) out << ' ' << total[i * E_ + e];
        out << '\n';
    }
    std::cerr << "[perfil de expertos] guardado en " << path << ": " << tokens << " tokens" << std::endl;
}

bool ExpertCache::read_profile(const std::string& path, const std::vector<uint32_t>& indices) {
    std::ifstream in(path);
    std::string magic, word;
    int version = 0;
    size_t layers = 0;
    uint32_t experts = 0;
    uint64_t tokens = 0;
    if (!(in >> magic >> version) || magic != kMagic || version != kVersion) {
        std::cerr << "[perfil de expertos] " << path << " no es un perfil" << std::endl;
        return false;
    }
    if (!(in >> word >> layers >> word >> experts >> word >> tokens) || experts != E_) {
        std::cerr << "[perfil de expertos] " << path << " es de otro modelo (" << experts << " expertos por capa, este "
                  << E_ << ")" << std::endl;
        return false;
    }
    std::vector<uint64_t> counts(indices.size() * E_, 0);
    size_t found = 0;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        std::istringstream row(line);
        uint32_t index = 0;
        if (!(row >> index)) continue;
        const auto it = std::find(indices.begin(), indices.end(), index);
        if (it == indices.end()) continue;
        const size_t i = size_t(it - indices.begin());
        for (uint32_t e = 0; e < E_ && row >> counts[i * E_ + e]; ++e) {}
        ++found;
    }
    if (found != indices.size() || !tokens) {
        std::cerr << "[perfil de expertos] " << path << " no cubre las " << indices.size() << " capas de este modelo" << std::endl;
        return false;
    }
    profile_counts_ = std::move(counts);
    profile_tokens_ = tokens;
    return true;
}

void ExpertCache::load_profile(const std::vector<uint32_t>& indices) {
    const char* path = std::getenv("HELIOS_PERFIL_EXPERTOS");
    if (!path || !*path || indices.empty() || used_ >= E_ || !read_profile(path, indices)) return;
    // Los de cada capa que van a VRAM al cargar: los más usados, sin meter uno que no se usó nunca; si
    // no llegan a llenar los huecos, el resto por orden, como sin perfil.
    initial_.assign(indices.size(), {});
    for (size_t i = 0; i < indices.size(); ++i) {
        const uint64_t* count = &profile_counts_[i * E_];
        std::vector<int32_t> order(E_);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return count[a] > count[b]; });
        std::vector<char> taken(E_, 0);
        std::vector<int32_t>& chosen = initial_[i];
        for (int32_t e : order) {
            if (chosen.size() == used_ || count[e] == 0) break;
            chosen.push_back(e);
            taken[size_t(e)] = 1;
        }
        for (uint32_t e = 0; e < E_ && chosen.size() < used_; ++e) {
            if (!taken[e]) chosen.push_back(int32_t(e));
        }
    }
    std::cerr << "[perfil de expertos] " << path << " (" << profile_tokens_ << " tokens): la VRAM empieza con los "
              << used_ << " más usados de cada capa" << std::endl;
}

// La CPU calcula leyendo del fichero mapeado; lo que no está en la caché de disco lo pide al disco en
// ese momento. En la 2080 Ti con el 26B, el primer turno tras cargar iba a 21-28 tok/s y leía el prompt
// en 8-11 s; con el fichero leído antes (cat, 3,9 s), a 44 y en 0,7 s, igual que en caliente.
// HELIOS_EXPERTOS_PRECARGA=0 lo apaga.
void ExpertCache::start_warmup() {
    const char* off = std::getenv("HELIOS_EXPERTOS_PRECARGA");
    if ((off && *off == '0') || layers_.empty()) return;
    // Qué traer, de mayor a menor uso según el perfil (sin perfil, capa a capa).
    struct Item { uint64_t count; size_t layer; int32_t expert; };
    std::vector<Item> items;
    for (size_t i = 0; i < layers_.size(); ++i) {
        for (uint32_t e = 0; e < E_; ++e) {
            if (layers_[i].slot_of[e] >= 0) continue;
            items.push_back({profile_counts_.empty() ? 0 : profile_counts_[i * E_ + e], i, int32_t(e)});
        }
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.count > b.count; });
    // Sin pasar de la RAM disponible menos el margen: el mapeo se elige también cuando falta RAM, y
    // llenar la caché de disco entonces echaría lo que el sistema necesita.
    const uint64_t available = host_ram_available(), margin = host_ram_margin();
    const uint64_t budget = available > margin ? available - margin : 0;
    std::vector<platform::Range> ranges;
    uint64_t planned = 0;
    for (const Item& it : items) {
        const size_t bytes = layers_[it.layer].gate_up.stride + layers_[it.layer].down.stride;
        if (planned + bytes > budget) break;
        planned += bytes;
        for (const Part* p : {&layers_[it.layer].gate_up, &layers_[it.layer].down}) {
            ranges.push_back({p->all + size_t(it.expert) * p->stride, p->stride});
        }
    }
    warmup_stop_ = false;
    warmup_ = std::thread([this, ranges = std::move(ranges)] {
        const auto t = std::chrono::steady_clock::now();
        const size_t page = platform::page_size();
        size_t bytes = 0, done = 0;
        // De 64 en 64 trozos: se piden juntos al sistema y luego se toca una página de cada para
        // esperar a que estén.
        for (size_t at = 0; at < ranges.size() && !warmup_stop_; at += 64) {
            const std::vector<platform::Range> batch(ranges.begin() + std::ptrdiff_t(at),
                                                     ranges.begin() + std::ptrdiff_t(std::min(at + 64, ranges.size())));
            platform::prefetch(batch);
            volatile uint8_t sink = 0;
            for (const platform::Range& r : batch) {
                const uint8_t* base = static_cast<const uint8_t*>(r.address);
                for (size_t off = 0; off < r.size && !warmup_stop_; off += page) sink = sink + base[off];
                bytes += r.size;
            }
            done = std::min(at + 64, ranges.size());
        }
        std::cerr << "[caché de expertos] precarga del fichero: " << (bytes >> 20) << " MiB en "
                  << seconds_since(t) << " s" << (done < ranges.size() ? " (cortada)" : "") << std::endl;
    });
}

void ExpertCache::stop_warmup() {
    warmup_stop_ = true;
    if (warmup_.joinable()) warmup_.join();
}

}  // namespace helios

