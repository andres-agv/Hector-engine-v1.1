// La caché K/V descrita capa a capa (kv_cache.hpp): mezcla de formatos y anillos, capas de otra GPU, capas
// compartidas, anillos prestados y vuelta atrás. La mezcla es la de Glimmer 1.5: de cada cuatro capas, tres con
// ventana de 2048 en FP16 y una completa en 8 bits; 2 cabezas K/V de 128.
#include "kv_cache.hpp"

#include <cstring>
#include <iostream>

using namespace helios;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<KvLayer> mixed(uint32_t count, uint32_t context, uint32_t chunk) {
    std::vector<KvLayer> layers = KVCache::uniform(count, 2, 128, context, KvFormat::Kv8);
    for (uint32_t i = 0; i < count; ++i) {
        if (i % 4 == 3) continue;
        layers[i].window = 2048;
        layers[i].slots = KvLayer::ring_slots(2048, context, chunk);
        layers[i].format = KvFormat::Fp16;
    }
    return layers;
}

void fill(const KVCache& cache, uint32_t layer, int byte) {
    require(cudaMemset(cache.k_data(layer), byte, cache.layer(layer).bytes()) == cudaSuccess &&
            cudaMemset(cache.v_data(layer), byte + 1, cache.layer(layer).bytes()) == cudaSuccess, "llenar la capa");
}
bool holds(const KVCache& cache, uint32_t layer, int byte) {
    std::vector<uint8_t> host(cache.layer(layer).bytes());
    for (int plane = 0; plane < 2; ++plane) {
        const uint8_t* from = plane ? cache.v_data(layer) : cache.k_data(layer);
        if (cudaMemcpy(host.data(), from, host.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (std::any_of(host.begin(), host.end(), [&](uint8_t b) { return b != uint8_t(byte + plane); })) return false;
    }
    return true;
}

void test_layout() {
    const auto layers = mixed(8, 8192, 1024);
    KVCache cache;
    require(cache.allocate(layers, 8192), "reservar la mezcla");
    // Una fila: 256 valores, 512 bytes en FP16 y 272 en 8 bits. Seis anillos de 3072 y dos completas de 8192.
    require(cache.total_bytes() == 2ull * (6 * 3072 * 512 + 2 * 8192 * 272), "bytes de la mezcla");
    require(cache.total_bytes() == KVCache::bytes_required(layers), "bytes_required y allocate no cuadran");
    // Ninguna capa pisa a otra.
    for (uint32_t i = 0; i < 8; ++i) fill(cache, i, int(10 * i));
    for (uint32_t i = 0; i < 8; ++i) require(holds(cache, i, int(10 * i)), "la capa " + std::to_string(i) + " está pisada");

    Engine engine;
    cache.register_tensors(engine, "_kv");
    const TensorInfo& ring = engine.tensors().at("_kv.layer0.k");
    const TensorInfo& full = engine.tensors().at("_kv.layer3.v");
    require(ring.dtype == dtype::FP16() && ring.shape == std::vector<uint32_t>({1, 3072, 2, 128}), "tensor del anillo");
    require(full.dtype == dtype::KV8() && full.shape == std::vector<uint32_t>({1, 8192, 2, 128}), "tensor de la completa");
    require(full.ptr == cache.v_data(3) && full.size_bytes == 8192 * 272, "sitio de la completa");
    KVCache::remove_tensors(engine, "_kv", 0);
    require(!engine.tensors().get("_kv.layer0.k"), "quitar los tensores");
}

void test_hosted_and_shared() {
    auto layers = mixed(8, 4096, 512);
    for (uint32_t i = 0; i < 4; ++i) layers[i].hosted = false;   // están en la otra GPU
    layers[6].source = 5;
    KVCache cache;
    require(cache.allocate(layers, 4096), "reservar media caché");
    require(!cache.k_data(2) && cache.k_data(5), "solo las capas de aquí");
    require(cache.k_data(6) == cache.k_data(5) && cache.v_data(6) == cache.v_data(5), "la 6 lee la de la 5");
    require(cache.total_bytes() == KVCache::bytes_required(layers), "bytes de media caché");

    KVCache bad;
    layers[7].source = 5;    // otra geometría
    require(!bad.allocate(layers, 4096), "una capa no puede leer la de otra distinta");
    layers = mixed(8, 4096, 512);
    layers[2].source = 5;    // posterior
    require(!bad.allocate(layers, 4096) && !bad.is_allocated(), "ni la de una posterior");
}

void test_rings() {
    KVCache owner, guest;
    require(owner.allocate(mixed(8, 8192, 512), 8192) && guest.allocate(mixed(8, 4096, 512), 4096, 1, &owner), "reservar dos");
    require(guest.borrows_rings() && !owner.borrows_rings(), "solo presta el dueño");
    require(guest.k_data(0) == owner.k_data(0) && guest.k_data(3) != owner.k_data(3), "se presta el anillo, no la completa");
    require(guest.total_bytes() == 2ull * 2 * 4096 * 272, "lo prestado no se reserva");
    std::vector<char> saved;
    fill(owner, 0, 3);
    fill(owner, 3, 5);
    require(owner.save_rings(saved), "guardar los anillos");
    fill(guest, 0, 9);
    require(owner.restore_rings(saved) && holds(owner, 0, 3) && holds(owner, 3, 5), "recuperar los anillos");

    owner.advance(5000);     // el anillo de 2560 guarda desde 2440
    require(owner.can_rewind_to(4487) && !owner.can_rewind_to(4486), "límite de la vuelta atrás");
    require(!owner.rewind_to(100) && owner.position() == 5000, "una vuelta imposible no mueve nada");
    KVCache moved(std::move(owner));
    require(!moved.can_rewind_to(4486) && moved.position() == 5000 && !owner.is_allocated(), "mover la caché");
}

}  // namespace

int main() {
    try {
        test_layout();
        test_hosted_and_shared();
        test_rings();
        std::cout << "PASS" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
