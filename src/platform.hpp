// platform.hpp
// ============================================================================
// HELIOS ENGINE - lo poco que depende del sistema operativo
// ============================================================================
// Todo lo que en Linux sale de <unistd.h>/<sys/mman.h> y en Windows de
// <windows.h> pasa por aquí, para que el resto del motor no tenga #ifdef.
//
// Mapeo de ficheros: en Linux es mmap(MAP_PRIVATE, PROT_READ); en Windows,
// una vista de solo lectura de CreateFileMapping. Las rutas del motor que leen
// un mapeo DESDE un kernel CUDA (HELIOS_EMBED_MMAP, HELIOS_VISION_MMAP)
// necesitan además cudaDevAttrPageableMemoryAccess, que hoy solo da el driver
// de Linux (HMM): en Windows el mapeo funciona, pero esas rutas se descartan
// solas al consultar el atributo y el motor carga los pesos de la forma normal.

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace helios {
namespace platform {

// Región mapeada. `base`/`size` son lo que hay que devolver a unmap();
// `data` apunta al byte pedido (base + desalineado del offset).
struct Mapping {
    void* base = nullptr;
    size_t size = 0;
    void* data = nullptr;
    explicit operator bool() const { return base != nullptr; }
};

enum class Advice { Sequential, Random, WillNeed };

// Vista de solo lectura de `size` bytes de `path` a partir de `offset`.
// El offset puede ser cualquiera: se alinea por dentro. Falla (Mapping vacío)
// si el rango no cabe en el fichero.
Mapping map_file_readonly(const std::string& path, uint64_t offset, size_t size);

// Memoria anónima de lectura/escritura que se libera con unmap().
Mapping map_anonymous(size_t size);

void unmap(void* base, size_t size);

// Pista de acceso al sistema; no hacer nada es una implementación válida.
void advise(void* address, size_t size, Advice advice);

// Pide al sistema que traiga ya del disco estos trozos de un fichero mapeado, todos a la
// vez. En Windows es PrefetchVirtualMemory: con los expertos del Qwen 3.6 que no están en
// la caché de disco, copiar después del mapeo pasó de 1,4 a 3,2 GB/s (RTX 5070 Laptop,
// 2026-12-05), porque el disco recibe lecturas grandes en paralelo en vez de fallos de
// página de uno en uno. En Linux, MADV_WILLNEED en cada trozo.
struct Range {
    const void* address = nullptr;
    size_t size = 0;
};
void prefetch(const std::vector<Range>& ranges);

// Tamaño de página (el de las pistas y el de map_anonymous).
size_t page_size();

// RAM física que el sistema puede dar ahora sin tirar de intercambio: en Linux,
// MemAvailable de /proc/meminfo (cuenta la caché de disco que se puede soltar);
// en Windows, la memoria física disponible. 0 si no se puede saber.
uint64_t available_ram_bytes();

// RAM física total del equipo (MemTotal en Linux). 0 si no se puede saber.
uint64_t total_ram_bytes();

// Memoria del sistema que la tarjeta con este LUID (`cudaDeviceProp::luid`, 8 bytes)
// puede ver todavía, según el sistema. En Windows la RAM anclada con cudaHostAlloc
// cuenta como «memoria compartida de GPU», que WDDM limita (en un equipo de 31,6 GiB,
// 15.414 MiB de presupuesto para el proceso, sobre un tope de la mitad de la RAM):
// pasado ese punto cudaHostAlloc falla aunque haya RAM libre. Devuelve el presupuesto
// de DXGI (segmento no local) menos lo que el proceso ya usa. 0 si no hay tal límite
// (Linux) o no se puede saber.
uint64_t gpu_shared_budget_bytes(const unsigned char luid[8]);

// Directorio personal ($HOME; en Windows %USERPROFILE%). Vacío si no hay.
std::string home_dir();

// Crea un directorio (un nivel) con permisos `mode` (solo POSIX). true si
// existe al volver.
bool make_dir(const std::string& path, unsigned mode = 0755);

// Ruta dentro del directorio temporal del sistema.
std::string temp_path(const std::string& name);

void set_env(const char* name, const char* value, bool overwrite = true);
void unset_env(const char* name);

// Deja la entrada/salida estándar como en Linux. Llamar al principio de main()
// en los programas que hablan por stdin/stdout. En Windows: consola en UTF-8 y
// con secuencias ANSI, y stdin/stdout en modo binario cuando son una tubería o
// un fichero (el modo texto traduce \n <-> \r\n y corta en 0x1A, lo que rompe
// tanto el NDJSON como los adjuntos binarios). En POSIX no hace nada.
void init_stdio();

// std::getline que además quita el '\r' final en Windows, donde un cliente
// puede mandar líneas acabadas en \r\n por una tubería binaria.
bool read_line(std::istream& input, std::string& line);

// ¿Es la entrada estándar un terminal interactivo?
bool stdin_is_tty();

// ¿Hay datos esperando en la entrada estándar antes de `timeout_ms`?
bool stdin_ready(int timeout_ms);

}  // namespace platform
}  // namespace helios
