// hnf_loader_placement.cpp
// Carga de un tensor y dónde se queda: VRAM, RAM anclada, fichero mapeado o
// memoria gestionada, y los expertos de un MoE que lee la caché de expertos.

#include "file_rows.hpp"
#include "hnf_loader.hpp"
#include "platform.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace helios {

// ============================================================================
// TENSOR LOADING — USES block_id_from_name() CONSISTENTLY
// ============================================================================

bool HnfLoader::read_bytes(std::ifstream& f, uint64_t offset, void* destination, size_t bytes) {
    if (bulk_.is_open()) {
        if (bulk_.read(offset, destination, bytes)) return true;
        std::cerr << "HnfLoader: la lectura directa falla; sigo con la de siempre" << std::endl;
        bulk_.close();
    }
    f.clear();
    if (!f.is_open()) f.open(file_path_, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    f.read(static_cast<char*>(destination), static_cast<std::streamsize>(bytes));
    return f.good();
}

bool HnfLoader::load_tensors(std::ifstream& f, Engine& engine) {
    for (const auto& entry : tensors_) {
        if (!load_tensor(f, entry, engine.tensors())) {
            std::cerr << "HnfLoader: Failed: " << entry.name << std::endl;
            return false;
        }
    }
    return true;
}

bool HnfLoader::load_tensor(std::ifstream& f, const TensorEntry& entry,
                            TensorRegistry& registry) {
    const DTypeID dtype = dtype_from_string(entry.dtype);
    if (dtype == DTYPE_INVALID) {
        std::cerr << "HnfLoader: Unknown dtype: " << entry.dtype
                  << " (" << entry.name << ")" << std::endl;
        return false;
    }
    size_t numel = 1;
    for (uint32_t dim : entry.shape) {
        if (dim == 0 || numel > std::numeric_limits<size_t>::max() / dim) {
            std::cerr << "HnfLoader: Invalid shape: " << entry.name << std::endl;
            return false;
        }
        numel *= dim;
    }
    // Rango 3 solo para los expertos MoE empaquetados (HQ44, HQ52 o hq31_g16): [E, filas, columnas].
    const bool packed_experts = (dtype == helios::dtype::HQ44() || dtype == helios::dtype::HQ52() ||
                                 dtype == helios::dtype::HQ31G16()) &&
                                entry.shape.size() == 3;
    // NVFP4 y MXFP8: expertos [E, filas, columnas] con filas de un múltiplo de 32.
    if ((dtype == helios::dtype::NVFP4() || dtype == helios::dtype::MXFP8()) &&
        (entry.shape.size() != 3 || entry.shape.back() % 32 != 0)) {
        std::cerr << "HnfLoader: NVFP4/MXFP8 are packed experts with rows of a multiple of 32: " << entry.name << std::endl;
        return false;
    }
    if ((helios::dtype::hqs_v3(dtype) || dtype == helios::dtype::HQ44() || dtype == helios::dtype::HQ8() ||
         dtype == helios::dtype::HQ31G16() || dtype == helios::dtype::FQ4G256() || packed_experts) &&
        ((entry.shape.size() != 2 && !packed_experts) || entry.shape.back() % 256 != 0)) {
        std::cerr << "HnfLoader: x.3 requires a matrix with complete row blocks: " << entry.name << std::endl;
        return false;
    }
    if ((dtype == helios::dtype::Q8B32() || dtype == helios::dtype::IQ4NLB32()) &&
        (entry.shape.size() != 2 || entry.shape.back() % 32 != 0)) {
        std::cerr << "HnfLoader: a block-32 table needs rows of a multiple of 32: " << entry.name << std::endl;
        return false;
    }
    const size_t expected_size = dtype_size(dtype, numel);
    if (expected_size == 0 || entry.size != expected_size) {
        std::cerr << "HnfLoader: Size mismatch: " << entry.name
                  << " manifest=" << entry.size
                  << " expected=" << expected_size << std::endl;
        return false;
    }

    // Use block_id_from_name() — single source of truth, covers all blocks
    BlockID block_id = block_id_from_name(entry.block);
    if (block_id == BLOCK_RESERVED_1) {
        std::cerr << "HnfLoader: Unknown block: " << entry.block << std::endl;
        return false;
    }
    
    const BlockEntry& block = blocks_[block_id];
    if (block.size == 0) {
        std::cerr << "HnfLoader: Block is empty: " << entry.block << std::endl;
        return false;
    }

    // Expertos de un MoE con caché y reserva o mapeo: no se leen aquí. La caché de expertos
    // los trae del fichero directamente a la VRAM y a la reserva (o los deja en el fichero
    // mapeado), así que la copia completa no llega a ocupar RAM (antes se anclaba entera y
    // la reserva se llenaba desde ella: el Qwen 3.6 35B pedía 20 + 13,7 GiB a la vez y
    // dejaba un equipo de 30 GB sin memoria).
    const bool cached_expert = is_cached_expert(entry);
    if (cached_expert && (expert_memory_ == ExpertMemory::Reserva || expert_memory_ == ExpertMemory::Mapeo ||
                          expert_memory_ == ExpertMemory::Disco)) {
        TensorInfo info;
        info.shape = entry.shape;
        info.dtype = dtype;
        info.size_bytes = entry.size;
        registry.register_tensor(entry.name, info);
        return true;
    }

    const NgramTable table_mode = ngram_table_mode();
#ifdef _WIN32
    const bool direct_table = table_mode == NgramTable::Direct ||
                              (table_mode == NgramTable::Cpu && expert_memory_ == ExpertMemory::Disco);
#else
    const bool direct_table = table_mode == NgramTable::Direct;
#endif
    if (is_ngram_table(entry) && !file_path_.empty() && entry.shape.size() == 2 && entry.shape[0] && direct_table) {
        auto rows = std::make_shared<FileRows>();
        if (rows->open(file_path_, entry.offset, entry.size / entry.shape[0], entry.shape[0])) {
            TensorInfo info;
            info.shape = entry.shape;
            info.dtype = dtype;
            info.size_bytes = entry.size;
            info.host_only = true;
            info.rows = std::move(rows);
            registry.register_tensor(entry.name, info);
            std::cout << "  [DISCO] " << entry.name << " (" << entry.size / (1024 * 1024)
                      << " MB, filas por lectura directa)" << std::endl;
            return true;
        }
    }

    // ¿Este tensor vive en RAM? La tabla de embeddings ocupa 1.16 GB en un 8B
    // pero por token solo se lee UNA fila (8 KB). Tenerla en VRAM es malgastar
    // memoria carísima: en RAM anclada+mapeada la GPU lee esa fila por PCIe en
    // ~0.3 µs sobre los ~18.000 µs que dura un token (0.002% de coste).
    // Los pesos que SÍ se leen enteros cada token (capas, lm_head) jamás:
    // PCIe es 15× más lento que la VRAM.
    const char* mmap_env = getenv("HELIOS_EMBED_MMAP");
    const bool mmap_requested = mmap_env && *mmap_env == '1';
    // Por defecto; HELIOS_EMBED_IN_RAM=0 la deja en VRAM.
    const char* off = getenv("HELIOS_EMBED_IN_RAM");
    const bool offload_explicit = (off && *off == '1') || mmap_requested;
    const bool embedding_candidate =
        entry.name.find("token_embedding") != std::string::npos;
    // Verifier-only escape hatch: the all-FP16 Gemma 4 control otherwise
    // misses an 8 GiB card by its distinct 768 MiB output head. Reading that
    // full matrix through HMM is intentionally slow and never enabled by the
    // production offload flag alone.
    const char* verify_head_env = getenv("HELIOS_VERIFY_LM_HEAD_MMAP");
    const bool verify_head_mmap = mmap_requested && verify_head_env &&
        *verify_head_env == '1' && entry.name.size() >= 14 &&
        entry.name.compare(entry.name.size() - 14, 14, "lm_head.weight") == 0;
    bool to_host = verify_head_mmap || tensor_lives_in_host_ram(entry);
    if (offload_explicit && embedding_candidate && !to_host &&
        entry.name.find(".ple.") == std::string::npos) {
        std::cout << "  [VRAM] " << entry.name
                  << " compartido con lm_head; no se puede mapear a RAM"
                  << std::endl;
    }

    void* d_ptr = nullptr;
    void* allocation_ptr = nullptr;
    size_t allocation_size = 0;
    bool file_mapped = false;
    bool host_only = false;
    cudaError_t err = cudaSuccess;

    // Linux HMM permite que un kernel CUDA lea directamente un mmap pageable.
    // El puntero es estable (compatible con CUDA Graph), pero solo se vuelven
    // residentes las paginas de las filas realmente consultadas.
    const bool map_expert = cached_expert && expert_memory_ == ExpertMemory::Fichero;
    const bool map_table = is_ngram_table(entry);
    if (to_host && (mmap_requested || map_expert || map_table) && !file_path_.empty()) {
        int device = 0;
        int pageable = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess,
                                   device);
        }
        // La tabla la lee la GPU solo con HELIOS_PLE_TABLA=gpu o =anclada (que con HMM nunca
        // ancló: la RAM que cuenta inference_model.cpp es la de mapearla).
        if (pageable && !(map_table && table_mode != NgramTable::Gpu && table_mode != NgramTable::Pinned)) {
            const platform::Mapping mapping = platform::map_file_readonly(
                file_path_, entry.offset, static_cast<size_t>(entry.size));
            if (mapping) {
                platform::advise(mapping.base, mapping.size, platform::Advice::Random);
                allocation_ptr = mapping.base;
                allocation_size = mapping.size;
                d_ptr = mapping.data;
                file_mapped = true;
                std::cout << "  [MMAP] " << entry.name << " ("
                          << entry.size / (1024 * 1024)
                          << " MB, paginas bajo demanda)" << std::endl;
            }
        }
        if (!file_mapped && map_table && table_mode != NgramTable::Pinned) {
            // La CPU copia las filas de cada llamada (PleStaging); la GPU no lee el mapeo.
            const platform::Mapping mapping = platform::map_file_readonly(
                file_path_, entry.offset, static_cast<size_t>(entry.size));
            if (mapping) {
                platform::advise(mapping.base, mapping.size, platform::Advice::Random);
                allocation_ptr = mapping.base;
                allocation_size = mapping.size;
                d_ptr = mapping.data;
                file_mapped = true;
                host_only = true;
                std::cout << "  [MMAP] " << entry.name << " ("
                          << entry.size / (1024 * 1024)
                          << " MB, filas copiadas por la CPU)" << std::endl;
            }
        }
        if (!file_mapped) {
            if (map_expert) {
                // Se eligió este modo porque la RAM no da para anclarlos: caer a la RAM
                // anclada dejaría el sistema sin memoria.
                std::cerr << "HnfLoader: no pude mapear " << entry.name
                          << " y no hay RAM para anclarlo" << std::endl;
                return false;
            }
            std::cerr << "HnfLoader: mmap pageable no disponible para "
                      << entry.name << " — usando RAM mapeada" << std::endl;
        }
    }

    const auto read_to = [&](void* destination) {
        if (read_bytes(f, entry.offset, destination, entry.size)) return true;
        std::cerr << "HnfLoader: Read failed: " << entry.name << " (offset=" << entry.offset << ")" << std::endl;
        return false;
    };
    if (to_host && !file_mapped) {
        void* h_ptr = nullptr;
        err = cudaHostAlloc(&h_ptr, entry.size, cudaHostAllocMapped);
        if (err == cudaSuccess) err = cudaHostGetDevicePointer(&d_ptr, h_ptr, 0);
        if (err == cudaSuccess && !read_to(h_ptr)) {
            cudaFreeHost(h_ptr);
            return false;
        }
        if (err != cudaSuccess) {
            if (h_ptr) cudaFreeHost(h_ptr);
            std::cerr << "HnfLoader: host-mapped alloc failed para " << entry.name
                      << " — cayendo a VRAM" << std::endl;
            to_host = false;
        } else {
            allocation_ptr = h_ptr;
            // Los del filtro son cientos (un DiT entero) y se resumen al subir por fases.
            if (!host_ram_filter_ || !host_ram_filter_(entry))
            std::cout << "  [RAM] " << entry.name << " ("
                      << entry.size / (1024 * 1024) << " MB fuera de VRAM)" << std::endl;
        }
    }
    std::unique_ptr<uint8_t[]> host_data;   // de paso, camino de la VRAM; sin rellenar de ceros
    if (!to_host) {
        host_data.reset(new uint8_t[entry.size]);
        if (!read_to(host_data.get())) return false;
    }
    // HELIOS_EXPERTOS_GESTIONADOS: los expertos de un MoE en memoria gestionada de CUDA. El
    // driver sube a la tarjeta las páginas de los expertos que se usan y, cuando falta
    // VRAM, devuelve a RAM las de los que llevan más tiempo sin usarse. El puntero no
    // cambia, así que los grafos de decode siguen valiendo. Es para un modelo cuyos
    // expertos no caben todos: cuáles se usan depende del texto, y una lista fija de
    // expertos fuera de la VRAM fallaría una de cada diez elecciones al cambiar de tema.
    const char* managed_env = getenv("HELIOS_EXPERTOS_GESTIONADOS");
    const bool managed = !to_host && managed_env && std::atoi(managed_env) > 0 &&
        entry.name.find(".moe.experts.") != std::string::npos;
    if (managed) {
        err = cudaMallocManaged(&d_ptr, entry.size, cudaMemAttachGlobal);
        if (err != cudaSuccess) {
            std::cerr << "HnfLoader: cudaMallocManaged failed for " << entry.name << ": "
                      << cudaGetErrorString(err) << std::endl;
            return false;
        }
        // Nacen en RAM y suben a la tarjeta que las toque. No se les fija ubicación
        // preferida: cudaMemAdvise cambió de firma entre CUDA 12 y 13.
        std::memcpy(d_ptr, host_data.get(), entry.size);
        allocation_ptr = d_ptr;
    } else if (!to_host) {
        err = cudaMalloc(&d_ptr, entry.size);
        if (err != cudaSuccess) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            cudaMemGetInfo(&free_bytes, &total_bytes);
            std::cerr << "HnfLoader: cudaMalloc failed for " << entry.name
                      << " (" << entry.size << " bytes, "
                      << free_bytes << " free): " << cudaGetErrorString(err)
                      << std::endl;
            return false;
        }
        allocation_ptr = d_ptr;
        err = cudaMemcpy(d_ptr, host_data.get(), entry.size, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(d_ptr);
            std::cerr << "HnfLoader: cudaMemcpy failed" << std::endl;
            return false;
        }
    }

    TensorInfo info;
    info.ptr = d_ptr;
    info.shape = entry.shape;
    info.dtype = dtype;
    info.size_bytes = entry.size;
    info.owns_memory = true;
    info.host_mapped = to_host && !file_mapped;
    info.file_mapped = file_mapped;
    info.host_only = host_only;
    info.allocation_ptr = allocation_ptr;
    info.allocation_size = allocation_size;
    
    registry.register_tensor(entry.name, info);
    return true;
}

} // namespace helios
