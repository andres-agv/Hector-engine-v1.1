// platform.cpp
// HELIOS ENGINE - capa de sistema operativo. Ver platform.hpp.

#include "platform.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <istream>
#include <limits>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace helios {
namespace platform {

namespace {

// Rango [aligned, offset + size) con `aligned` múltiplo de `granularity`.
// false si la suma desborda size_t.
bool aligned_range(uint64_t offset, size_t size, uint64_t granularity,
                   uint64_t& aligned, size_t& delta, size_t& map_size) {
    aligned = offset - offset % granularity;
    delta = static_cast<size_t>(offset - aligned);
    if (size == 0 || size > std::numeric_limits<size_t>::max() - delta) return false;
    map_size = delta + size;
    return true;
}

}  // namespace

#ifdef _WIN32

namespace {

const SYSTEM_INFO& system_info() {
    static const SYSTEM_INFO info = [] {
        SYSTEM_INFO value;
        GetSystemInfo(&value);
        return value;
    }();
    return info;
}

std::wstring widen(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, 0, utf8.data(),
                                           int(utf8.size()), nullptr, 0);
    std::wstring wide(size_t(length > 0 ? length : 0), L'\0');
    if (length > 0) {
        MultiByteToWideChar(CP_UTF8, 0, utf8.data(), int(utf8.size()),
                            &wide[0], length);
    }
    return wide;
}

}  // namespace

Mapping map_file_readonly(const std::string& path, uint64_t offset, size_t size) {
    uint64_t aligned = 0;
    size_t delta = 0, map_size = 0;
    // Las vistas empiezan en múltiplos de la granularidad de asignación
    // (64 KiB), no del tamaño de página.
    if (!aligned_range(offset, size, system_info().dwAllocationGranularity,
                       aligned, delta, map_size)) {
        return {};
    }
    const HANDLE file = CreateFileW(widen(path).c_str(), GENERIC_READ,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return {};
    Mapping result;
    LARGE_INTEGER file_size;
    if (GetFileSizeEx(file, &file_size) && file_size.QuadPart >= 0 &&
        aligned <= uint64_t(file_size.QuadPart) &&
        map_size <= uint64_t(file_size.QuadPart) - aligned) {
        const HANDLE section = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (section) {
            void* base = MapViewOfFile(section, FILE_MAP_READ, DWORD(aligned >> 32),
                                       DWORD(aligned & 0xFFFFFFFFu), map_size);
            // La vista mantiene viva la sección: los handles ya no hacen falta.
            CloseHandle(section);
            if (base) {
                result.base = base;
                result.size = map_size;
                result.data = static_cast<uint8_t*>(base) + delta;
            }
        }
    }
    CloseHandle(file);
    return result;
}

Mapping map_anonymous(size_t size) {
    if (size == 0) return {};
    // Sección respaldada por el fichero de paginación: se libera igual que
    // una vista de fichero, así unmap() no necesita saber qué le llega.
    const uint64_t wide = size;
    const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                              DWORD(wide >> 32), DWORD(wide & 0xFFFFFFFFu),
                                              nullptr);
    if (!section) return {};
    void* base = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size);
    CloseHandle(section);
    if (!base) return {};
    Mapping result;
    result.base = base;
    result.size = size;
    result.data = base;
    return result;
}

void unmap(void* base, size_t) {
    if (base) UnmapViewOfFile(base);
}

void advise(void*, size_t, Advice) {}

void prefetch(const std::vector<Range>& ranges) {
    if (ranges.empty()) return;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries(ranges.size());
    for (size_t i = 0; i < ranges.size(); ++i) {
        entries[i].VirtualAddress = const_cast<void*>(ranges[i].address);
        entries[i].NumberOfBytes = ranges[i].size;
    }
    (void)PrefetchVirtualMemory(GetCurrentProcess(), entries.size(), entries.data(), 0);
}

size_t page_size() { return system_info().dwPageSize; }

uint64_t available_ram_bytes() {
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? uint64_t(status.ullAvailPhys) : 0;
}

uint64_t total_ram_bytes() {
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? uint64_t(status.ullTotalPhys) : 0;
}

uint64_t gpu_shared_budget_bytes(const unsigned char luid[8]) {
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory)))) return 0;
    uint64_t budget = 0;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        const bool same = SUCCEEDED(adapter->GetDesc1(&desc)) &&
                          std::memcmp(&desc.AdapterLuid, luid, sizeof(desc.AdapterLuid)) == 0;
        IDXGIAdapter3* adapter3 = nullptr;
        if (same && SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3)))) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)) &&
                info.Budget > info.CurrentUsage) {
                budget = info.Budget - info.CurrentUsage;
            }
            adapter3->Release();
        }
        adapter->Release();
        if (same) break;
    }
    factory->Release();
    return budget;
}

namespace {

// Lee un contador de rendimiento (valor entero) por su ruta en inglés. -1 si no existe.
long long read_counter(const wchar_t* path) {
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return -1;
    long long value = -1;
    PDH_HCOUNTER counter = nullptr;
    PDH_FMT_COUNTERVALUE out{};
    if (PdhAddEnglishCounterW(query, path, 0, &counter) == ERROR_SUCCESS && PdhCollectQueryData(query) == ERROR_SUCCESS &&
        PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, nullptr, &out) == ERROR_SUCCESS)
        value = out.largeValue;
    PdhCloseQuery(query);
    return value;
}

// Instancia de los contadores de la GPU: «luid_0x<alto>_0x<bajo>_phys_0».
std::wstring gpu_instance(const unsigned char luid[8]) {
    LUID l;
    std::memcpy(&l, luid, sizeof(l));
    wchar_t name[64];
    std::swprintf(name, 64, L"luid_0x%08X_0x%08X_phys_0", unsigned(l.HighPart), unsigned(l.LowPart));
    return name;
}

long long process_counter(const unsigned char luid[8], const wchar_t* what) {
    const std::wstring path = L"\\GPU Process Memory(pid_" + std::to_wstring(GetCurrentProcessId()) + L"_" + gpu_instance(luid) + L")\\" + what;
    return read_counter(path.c_str());
}

}  // namespace

uint64_t gpu_vram_used_by_others(const unsigned char luid[8]) {
    const long long adapter = read_counter((L"\\GPU Adapter Memory(" + gpu_instance(luid) + L")\\Dedicated Usage").c_str());
    if (adapter <= 0) return 0;
    const long long own = std::max(process_counter(luid, L"Dedicated Usage"), 0LL);
    return adapter > own ? uint64_t(adapter - own) : 0;
}

uint64_t gpu_adapter_dedicated_usage(const unsigned char luid[8]) {
    const long long adapter = read_counter((L"\\GPU Adapter Memory(" + gpu_instance(luid) + L")\\Dedicated Usage").c_str());
    return adapter > 0 ? uint64_t(adapter) : 0;
}

uint64_t gpu_dedicated_bytes(const unsigned char luid[8]) {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return 0;
    uint64_t bytes = 0;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        const bool same = SUCCEEDED(adapter->GetDesc1(&desc)) &&
                          std::memcmp(&desc.AdapterLuid, luid, sizeof(desc.AdapterLuid)) == 0;
        if (same) bytes = uint64_t(desc.DedicatedVideoMemory);
        adapter->Release();
        if (same) break;
    }
    factory->Release();
    return bytes;
}

uint64_t gpu_process_shared_usage(const unsigned char luid[8]) {
    const long long shared = process_counter(luid, L"Shared Usage");
    return shared > 0 ? uint64_t(shared) : 0;
}

std::string home_dir() {
    for (const char* name : {"HOME", "USERPROFILE"}) {
        const char* value = std::getenv(name);
        if (value && *value) return value;
    }
    return {};
}

void set_env(const char* name, const char* value, bool overwrite) {
    if (!overwrite && std::getenv(name)) return;
    _putenv_s(name, value);
}

void unset_env(const char* name) { _putenv_s(name, ""); }

bool stdin_is_tty() { return _isatty(_fileno(stdin)) != 0; }

void init_stdio() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    for (const DWORD id : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
        const HANDLE handle = GetStdHandle(id);
        DWORD mode = 0;
        if (handle && handle != INVALID_HANDLE_VALUE && GetConsoleMode(handle, &mode)) {
            SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
    if (!_isatty(_fileno(stdin))) _setmode(_fileno(stdin), _O_BINARY);
    if (!_isatty(_fileno(stdout))) _setmode(_fileno(stdout), _O_BINARY);
}

bool read_line(std::istream& input, std::string& line) {
    if (!std::getline(input, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

bool stdin_ready(int timeout_ms) {
    const HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    if (input == nullptr || input == INVALID_HANDLE_VALUE) return false;
    const DWORD type = GetFileType(input);
    const ULONGLONG deadline = GetTickCount64() + ULONGLONG(timeout_ms > 0 ? timeout_ms : 0);
    for (;;) {
        if (type == FILE_TYPE_PIPE) {
            DWORD available = 0;
            // Tubería rota = fin de entrada: la lectura no bloqueará.
            if (!PeekNamedPipe(input, nullptr, 0, nullptr, &available, nullptr)) return true;
            if (available > 0) return true;
        } else if (type == FILE_TYPE_CHAR) {
            // El handle de consola se señala también con ratón, foco o
            // redimensionado; solo cuentan las teclas pulsadas.
            INPUT_RECORD records[64];
            DWORD count = 0;
            if (!PeekConsoleInputW(input, records, 64, &count)) return false;
            for (DWORD i = 0; i < count; ++i) {
                if (records[i].EventType == KEY_EVENT && records[i].Event.KeyEvent.bKeyDown &&
                    records[i].Event.KeyEvent.uChar.UnicodeChar != 0) {
                    return true;
                }
            }
        } else {
            return true;  // fichero redirigido: siempre legible
        }
        if (GetTickCount64() >= deadline) return false;
        Sleep(5);
    }
}

#else  // POSIX

Mapping map_file_readonly(const std::string& path, uint64_t offset, size_t size) {
    uint64_t aligned = 0;
    size_t delta = 0, map_size = 0;
    if (!aligned_range(offset, size, page_size(), aligned, delta, map_size)) return {};
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return {};
    Mapping result;
    struct stat file_stat {};
    if (fstat(fd, &file_stat) == 0 && file_stat.st_size >= 0 &&
        aligned <= uint64_t(file_stat.st_size) &&
        map_size <= uint64_t(file_stat.st_size) - aligned) {
        void* base = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, off_t(aligned));
        if (base != MAP_FAILED) {
            result.base = base;
            result.size = map_size;
            result.data = static_cast<uint8_t*>(base) + delta;
        }
    }
    ::close(fd);
    return result;
}

Mapping map_anonymous(size_t size) {
    if (size == 0) return {};
    void* base = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) return {};
    Mapping result;
    result.base = base;
    result.size = size;
    result.data = base;
    return result;
}

void unmap(void* base, size_t size) {
    if (base) munmap(base, size);
}

void advise(void* address, size_t size, Advice advice) {
    int flag = MADV_NORMAL;
    switch (advice) {
        case Advice::Sequential: flag = MADV_SEQUENTIAL; break;
        case Advice::Random:     flag = MADV_RANDOM; break;
        case Advice::WillNeed:   flag = MADV_WILLNEED; break;
    }
    // madvise exige una dirección alineada a página.
    const size_t page = page_size();
    const uintptr_t start = reinterpret_cast<uintptr_t>(address);
    const uintptr_t aligned = start - start % page;
    (void)madvise(reinterpret_cast<void*>(aligned), size + size_t(start - aligned), flag);
}

void prefetch(const std::vector<Range>& ranges) {
    for (const Range& range : ranges) advise(const_cast<void*>(range.address), range.size, Advice::WillNeed);
}

size_t page_size() {
    static const size_t value = [] {
        const long raw = sysconf(_SC_PAGESIZE);
        return raw > 0 ? size_t(raw) : size_t(4096);
    }();
    return value;
}

static uint64_t meminfo_bytes(const char* format) {
    std::FILE* info = std::fopen("/proc/meminfo", "r");
    if (!info) return 0;
    char line[256];
    unsigned long long kib = 0;
    bool found = false;
    while (!found && std::fgets(line, sizeof(line), info)) {
        found = std::sscanf(line, format, &kib) == 1;
    }
    std::fclose(info);
    return found ? uint64_t(kib) * 1024 : 0;
}

uint64_t available_ram_bytes() { return meminfo_bytes("MemAvailable: %llu kB"); }

uint64_t total_ram_bytes() { return meminfo_bytes("MemTotal: %llu kB"); }

// En Linux la RAM anclada no tiene un tope aparte del de la RAM: lo mira host_ram.hpp.
uint64_t gpu_shared_budget_bytes(const unsigned char*) { return 0; }

// En Linux cudaMemGetInfo ya descuenta la VRAM de los demás procesos.
uint64_t gpu_vram_used_by_others(const unsigned char*) { return 0; }

uint64_t gpu_process_shared_usage(const unsigned char*) { return 0; }
uint64_t gpu_adapter_dedicated_usage(const unsigned char*) { return 0; }
uint64_t gpu_dedicated_bytes(const unsigned char*) { return 0; }

std::string home_dir() {
    const char* value = std::getenv("HOME");
    return value && *value ? std::string(value) : std::string();
}

void set_env(const char* name, const char* value, bool overwrite) {
    setenv(name, value, overwrite ? 1 : 0);
}

void unset_env(const char* name) { unsetenv(name); }

bool stdin_is_tty() { return isatty(0) != 0; }

void init_stdio() {}

bool read_line(std::istream& input, std::string& line) {
    return static_cast<bool>(std::getline(input, line));
}

bool stdin_ready(int timeout_ms) {
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(0, &fds);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    return select(1, &fds, nullptr, nullptr, &tv) > 0;
}

#endif

bool make_dir(const std::string& path, unsigned mode) {
    std::error_code error;
    const std::filesystem::path directory = std::filesystem::u8path(path);
#ifdef _WIN32
    (void)mode;  // los permisos los hereda de la carpeta del usuario
    std::filesystem::create_directory(directory, error);
#else
    (void)::mkdir(path.c_str(), mode_t(mode));  // EEXIST es lo normal
#endif
    return std::filesystem::is_directory(directory, error);
}

std::string temp_path(const std::string& name) {
    std::error_code error;
    std::filesystem::path directory = std::filesystem::temp_directory_path(error);
    if (error) directory = ".";
    return (directory / name).string();
}

}  // namespace platform
}  // namespace helios
