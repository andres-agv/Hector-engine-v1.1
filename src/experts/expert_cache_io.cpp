// expert_cache_io.cpp
// Lecturas de los expertos del fichero del modelo y consejos al sistema sobre el
// fichero mapeado: llenar la caché y la reserva al cargar.

#include "expert_cache.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>

#ifdef _WIN32
// En Windows no hay fichero mapeado que aconsejar (la copia completa va en RAM anclada):
// los consejos no hacen nada y solo hace falta que los nombres existan.
#define MADV_SEQUENTIAL 0
#define MADV_RANDOM 0
#define MADV_PAGEOUT 0
#else
// Por si las cabeceras del sistema son anteriores a Linux 5.4.
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
#endif

namespace helios {

void ExpertCache::close_file() {
    bulk_.close();
#ifndef _WIN32
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
}

void ExpertCache::fill(Part& p, const TensorInfo& all, const std::string& source, const std::string& cached,
                       void* reserve, bool from_file) {
    // El fichero mapeado va marcado como de acceso aleatorio, que es lo suyo para leer
    // después un experto suelto. Aquí se lee casi entero y de seguido, y con esa marca
    // cada página de 4 KiB se pide al disco por separado: llenar la caché del 35B
    // tardaba 226 s con un disco que lee esos 16 GiB en 45. Se quita mientras dura.
    const auto t_fill = std::chrono::steady_clock::now();
    if (filling_) {
        // Con perfil (expert_cache_profile.cpp): los elegidos, de uno en uno.
        if (from_file) {
            upload_experts_from_file(source, *filling_, p.cache, p.stride);
        } else {
            for (size_t s = 0; s < filling_->size(); ++s) {
                check(cudaMemcpy(p.cache + s * p.stride, p.all + size_t((*filling_)[s]) * p.stride, p.stride,
                                 cudaMemcpyDefault), "llenar la caché de expertos");
            }
        }
    } else if (from_file) {
        upload_from_file(source, 0, p.cache, p.stride * used_);
    } else {
        advise(all, 0, p.stride * used_, MADV_SEQUENTIAL);
        check(cudaMemcpy(p.cache, p.all, p.stride * used_, cudaMemcpyDefault), "llenar la caché de expertos");
        advise(all, 0, p.stride * used_, MADV_RANDOM);
    }
    fill_s_ += seconds_since(t_fill);
    TensorInfo info;
    info.ptr = p.cache;
    info.shape = {slots_, all.shape[1], all.shape[2]};
    info.dtype = all.dtype;
    info.size_bytes = p.stride * slots_;
    info.owns_memory = false;
    engine_.tensors().register_tensor(cached, info);
    names_.push_back(cached);
    if (reserve) {
        // El resto, a la reserva; y el tensor de expertos de siempre pasa a ser ella. Con
        // eso se suelta la copia completa (el mapa del fichero o sus 18 GiB anclados) y
        // los kernels, que leen de ese tensor lo que no está en VRAM, leen de la reserva.
        const auto t_reserve = std::chrono::steady_clock::now();
        const size_t bytes = p.stride * (E_ - used_);
        // Ese tramo va a vivir en la reserva, así que no debe quedarse además en la caché
        // de disco: ocuparía dos veces en RAM y echaría de la caché lo que la siguiente
        // carga sí va a leer (medido: 7-10 GiB releídos del disco en cada carga).
        if (filling_) {
            // Con perfil, los que no van a VRAM, por orden, cada uno en su sitio de la reserva.
            std::vector<char> in_vram(E_, 0);
            for (int32_t e : *filling_) in_vram[size_t(e)] = 1;
            const uint8_t* host = all.host_mapped && all.allocation_ptr
                ? static_cast<const uint8_t*>(all.allocation_ptr) : p.all;
            size_t place = 0;
            for (uint32_t e = 0; e < E_; ++e) {
                if (in_vram[e]) continue;
                uint8_t* to = static_cast<uint8_t*>(reserve) + place++ * p.stride;
                const bool got = (from_file || all.file_mapped) && read_from_file(source, size_t(e) * p.stride, to, p.stride);
                if (!got && from_file) throw std::runtime_error(source + ": no pude leer los expertos del fichero");
                if (!got) std::memcpy(to, host + size_t(e) * p.stride, p.stride);
            }
        }
        const bool read = filling_ || ((from_file || all.file_mapped) && read_from_file(source, p.stride * used_, reserve, bytes));
        if (!read && from_file) throw std::runtime_error(source + ": no pude leer los expertos del fichero");
        if (!read) {
            // Sin fichero que leer: del mapa, o de la copia anclada del cargador por su
            // dirección de anfitrión. A través del mapa el núcleo trae 128 KiB por fallo
            // de página: los 2,3 GiB del 35B tardan 30 s por USB, contra 7 leyendo.
            advise(all, p.stride * used_, bytes, MADV_SEQUENTIAL);
            const uint8_t* host = all.host_mapped && all.allocation_ptr
                ? static_cast<const uint8_t*>(all.allocation_ptr) : p.all;
            std::memcpy(reserve, host + p.stride * used_, bytes);
            advise(all, p.stride * used_, bytes, MADV_PAGEOUT);
        }
        void* device = nullptr;
        check(cudaHostGetDevicePointer(&device, reserve, 0), "ver la reserva de expertos desde la tarjeta");
        p.reserve = static_cast<uint8_t*>(reserve);
        p.all = nullptr;
        engine_.tensors().replace_storage(source, device, reserve, bytes, true);
        ++adopted_;   // desde aquí esa parte de la reserva la suelta el registro
        reserve_s_ += seconds_since(t_reserve);
    }
}

bool ExpertCache::read_from_file(const std::string& name, size_t offset, void* destination, size_t bytes) {
    if (!loader_ || loader_->file_path().empty()) return false;
    const TensorEntry* entry = nullptr;
    for (const TensorEntry& candidate : loader_->tensors()) {
        if (candidate.name == name) { entry = &candidate; break; }
    }
    if (!entry || offset + bytes > entry->size) return false;
#ifdef _WIN32
    if (bulk_.open(loader_->file_path()) && bulk_.read(entry->offset + offset, destination, bytes)) return true;
    // Lectura corriente del fichero.
    std::ifstream file(loader_->file_path(), std::ios::binary);
    if (!file) return false;
    file.seekg(static_cast<std::streamoff>(entry->offset + offset), std::ios::beg);
    size_t read = 0;
    while (file && read < bytes) {
        const size_t chunk = std::min(bytes - read, size_t(8) << 20);
        file.read(static_cast<char*>(destination) + read, static_cast<std::streamsize>(chunk));
        read += size_t(file.gcount());
        if (size_t(file.gcount()) != chunk) break;
    }
    return read == bytes;
#else
    if (fd_ < 0) {
        fd_ = ::open(loader_->file_path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return false;
        (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    const off_t start = off_t(entry->offset + offset);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd_, static_cast<uint8_t*>(destination) + done,
                                  std::min(bytes - done, size_t(8) << 20), start + off_t(done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += size_t(n);
    }
    (void)posix_fadvise(fd_, start, off_t(bytes), POSIX_FADV_DONTNEED);
    return true;
#endif
}

void ExpertCache::upload_experts_from_file(const std::string& name, const std::vector<int32_t>& experts, uint8_t* device,
                                           size_t stride) {
    void* staging = nullptr;
    check(cudaHostAlloc(&staging, stride, cudaHostAllocDefault), "anclar el búfer de paso");
    try {
        for (size_t s = 0; s < experts.size(); ++s) {
            if (!read_from_file(name, size_t(experts[s]) * stride, staging, stride)) {
                throw std::runtime_error(name + ": no pude leer los expertos del fichero");
            }
            check(cudaMemcpy(device + s * stride, staging, stride, cudaMemcpyHostToDevice), "subir expertos a la caché");
        }
    } catch (...) {
        cudaFreeHost(staging);
        throw;
    }
    cudaFreeHost(staging);
}

void ExpertCache::upload_from_file(const std::string& name, size_t offset, uint8_t* device, size_t bytes) {
    constexpr size_t kChunk = size_t(64) << 20;
    void* staging = nullptr;
    check(cudaHostAlloc(&staging, std::min(bytes, kChunk), cudaHostAllocDefault), "anclar el búfer de paso");
    try {
        for (size_t done = 0; done < bytes;) {
            const size_t n = std::min(bytes - done, kChunk);
            if (!read_from_file(name, offset + done, staging, n)) {
                throw std::runtime_error(name + ": no pude leer los expertos del fichero");
            }
            check(cudaMemcpy(device + done, staging, n, cudaMemcpyHostToDevice), "subir expertos a la caché");
            done += n;
        }
    } catch (...) {
        cudaFreeHost(staging);
        throw;
    }
    cudaFreeHost(staging);
}

int ExpertCache::advise(const TensorInfo& tensor, size_t offset, size_t bytes, int advice) {
    if (!tensor.file_mapped) return 0;
#ifdef _WIN32
    (void)offset; (void)bytes; (void)advice;
    return 0;
#else
    const uintptr_t page = uintptr_t(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = (uintptr_t(tensor.ptr) + offset) & ~(page - 1);
    const uintptr_t end = (uintptr_t(tensor.ptr) + offset + bytes + page - 1) & ~(page - 1);
    return madvise(reinterpret_cast<void*>(begin), end - begin, advice);
#endif
}

}  // namespace helios
