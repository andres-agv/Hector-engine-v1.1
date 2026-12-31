// La caché K/V de Gemma 4: la descripción de sus capas para KVCache (kv_cache.hpp).
//
// Las primeras N - num_kv_shared_layers capas tienen caché propia; las demás leen la de la última capa
// anterior de su misma clase (con ventana o completa). Cada una con su head_dim y sus cabezas: una capa de 256
// no paga la geometría de 512 de las completas.
//
// Una capa con ventana guarda un anillo: reservar el contexto entero para las 40 del 12B son 10 GB a 32k; el
// anillo son 480 MiB. Solo las completas, que crecen con el contexto, van en el formato que se pida (`global`).
#pragma once

#include "hnf_loader.hpp"
#include "kv_cache.hpp"

#include <cuda_fp16.h>

namespace helios {

class Gemma4KVCache : public KVCache {
public:
    // Las de [first_layer, end_layer), que con el modelo partido son las de esta GPU. `max_prefill` es la tanda
    // más larga que la sesión escribe de una vez (0: sin anillos). Vacía si la configuración no vale.
    static std::vector<KvLayer> describe(const Gemma4Config& gemma, uint32_t num_kv_heads, uint32_t max_seq_len,
                                         uint32_t max_prefill = 0, uint32_t first_layer = 0,
                                         uint32_t end_layer = std::numeric_limits<uint32_t>::max(),
                                         KvFormat global = KvFormat::Fp16) {
        const uint32_t count = uint32_t(gemma.layers.size());
        if (num_kv_heads == 0 || max_seq_len == 0 || gemma.num_kv_shared_layers >= count) return {};
        const uint32_t first_shared = count - gemma.num_kv_shared_layers;
        std::vector<KvLayer> layers(count);
        uint32_t last_local = KvLayer::OWN, last_global = KvLayer::OWN;
        for (uint32_t i = 0; i < count; ++i) {
            const Gemma4LayerConfig& from = gemma.layers[i];
            const bool whole = from.is_global_attention();
            KvLayer& layer = layers[i];
            layer.kv_heads = from.kv_heads_or(num_kv_heads);
            layer.head_dim = from.head_dim;
            layer.window = whole ? 0 : from.sliding_window;
            layer.slots = KvLayer::ring_slots(layer.window, max_seq_len, max_prefill);
            layer.format = whole ? kv_format_for(layer.kv_heads, layer.head_dim, global) : KvFormat::Fp16;
            layer.hosted = i >= first_layer && i < end_layer;
            uint32_t& last = whole ? last_global : last_local;
            if (i < first_shared) {
                last = i;
                continue;
            }
            // Una capa que lee la de otra tiene que quedar en su GPU.
            if (last == KvLayer::OWN || layer.hosted != layers[last].hosted) return {};
            layer.window = layers[last].window;
            layer.slots = layers[last].slots;
            layer.source = last;
        }
        return layers;
    }

    static uint64_t bytes_required(const Gemma4Config& gemma, uint32_t num_kv_heads, uint32_t max_batch_size,
                                   uint32_t max_seq_len, uint32_t max_prefill = 0, KvFormat global = KvFormat::Fp16) {
        return KVCache::bytes_required(describe(gemma, num_kv_heads, max_seq_len, max_prefill, 0,
                                                std::numeric_limits<uint32_t>::max(), global), max_batch_size);
    }

    bool allocate(const Gemma4Config& gemma, uint32_t num_kv_heads, uint32_t max_batch_size, uint32_t max_seq_len,
                  uint32_t max_prefill = 0, const Gemma4KVCache* ring_owner = nullptr, uint32_t first_layer = 0,
                  uint32_t end_layer = std::numeric_limits<uint32_t>::max(), KvFormat global = KvFormat::Fp16) {
        return KVCache::allocate(describe(gemma, num_kv_heads, max_seq_len, max_prefill, first_layer, end_layer, global),
                                 max_seq_len, max_batch_size, ring_owner);
    }

    // Con la capa en FP16.
    half* k_cache(uint32_t layer) const { return reinterpret_cast<half*>(k_data(layer)); }
    half* v_cache(uint32_t layer) const { return reinterpret_cast<half*>(v_data(layer)); }
};

}  // namespace helios
