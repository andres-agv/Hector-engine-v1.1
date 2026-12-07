#include "ficheros.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace helios::refine {

#ifdef _WIN32
namespace {

// Windows no tiene pread/pwrite. ReadFile/WriteFile con OVERLAPPED leen en un
// offset explícito sin tocar el puntero del fichero, igual que los de POSIX,
// así que siguen siendo seguros desde varios hilos sobre el mismo descriptor.
long long positional_io(int fd, void* buffer, size_t bytes, uint64_t offset, bool writing) {
    const HANDLE handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
    if (handle == INVALID_HANDLE_VALUE) return -1;
    OVERLAPPED at{};
    at.Offset = DWORD(offset & 0xFFFFFFFFu);
    at.OffsetHigh = DWORD(offset >> 32);
    const DWORD chunk = DWORD(bytes < (size_t(1) << 30) ? bytes : (size_t(1) << 30));
    DWORD done = 0;
    const BOOL ok = writing ? WriteFile(handle, buffer, chunk, &done, &at)
                            : ReadFile(handle, buffer, chunk, &done, &at);
    return ok ? static_cast<long long>(done) : -1;
}
long long fd_pread(int fd, void* out, size_t bytes, uint64_t offset) {
    return positional_io(fd, out, bytes, offset, false);
}
long long fd_pwrite(int fd, const void* data, size_t bytes, uint64_t offset) {
    return positional_io(fd, const_cast<void*>(data), bytes, offset, true);
}
}  // namespace

int fd_open(const fs::path& path, bool writable) {
    return ::_wopen(path.c_str(), (writable ? _O_RDWR : _O_RDONLY) | _O_BINARY);
}
void fd_close(int fd) { ::_close(fd); }
int fd_sync(int fd) { return ::_commit(fd); }
#else
namespace {

long long fd_pread(int fd, void* out, size_t bytes, uint64_t offset) {
    return ::pread(fd, out, bytes, off_t(offset));
}
long long fd_pwrite(int fd, const void* data, size_t bytes, uint64_t offset) {
    return ::pwrite(fd, data, bytes, off_t(offset));
}
}  // namespace

int fd_open(const fs::path& path, bool writable) {
    return ::open(path.c_str(), writable ? O_RDWR : O_RDONLY);
}
void fd_close(int fd) { ::close(fd); }
int fd_sync(int fd) { return ::fsync(fd); }
#endif

void pread_all(int fd, void* out, size_t bytes, uint64_t offset) {
    auto* p = static_cast<char*>(out);
    while (bytes) {
        const long long n = fd_pread(fd, p, bytes, offset);
        if (n <= 0) throw std::runtime_error("pread falló");
        p += n; bytes -= size_t(n); offset += uint64_t(n);
    }
}
void pwrite_all(int fd, const void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<const char*>(data);
    while (bytes) {
        const long long n = fd_pwrite(fd, p, bytes, offset);
        if (n <= 0) throw std::runtime_error("pwrite falló");
        p += n; bytes -= size_t(n); offset += uint64_t(n);
    }
}

// Cabecera del shard y posición del tensor `source`.
void Checkpoint::locate(const std::string& source, ExpertTensor& t) {
    const auto file = shard_of_.find(source);
    if (file == shard_of_.end()) throw std::runtime_error("el checkpoint no trae " + source);
    t.shard = dir_ / file->second;
    auto& header = headers_[file->second];
    if (header.type == Json::Null) {
        std::ifstream f(t.shard, std::ios::binary);
        uint64_t length = 0;
        f.read(reinterpret_cast<char*>(&length), 8);
        std::string text(length, '\0');
        f.read(text.data(), std::streamsize(length));
        if (!f) throw std::runtime_error("cabecera ilegible en " + t.shard.string());
        header = JsonParser(text).parse();
        bases_[file->second] = 8 + length;
    }
    const Json& entry = header.at(source);
    if (entry.at("dtype").string != "BF16") throw std::runtime_error(source + " no es BF16");
    const auto& shape = entry.at("shape").array;
    if (shape.size() != 3 || shape[0].u64() != t.experts || shape[1].u64() != t.rows || shape[2].u64() != t.logical)
        throw std::runtime_error(source + ": forma distinta de la del índice HNFv10");
    t.source_offset = bases_[file->second] + entry.at("data_offsets").array[0].u64();
}

std::vector<double> read_original(const ExpertTensor& t, uint32_t expert) {
    const size_t count = size_t(t.rows) * t.logical;
    std::vector<uint16_t> raw(count);
    const int fd = fd_open(t.shard, false);
    if (fd < 0) throw std::runtime_error("no abro " + t.shard.string());
    pread_all(fd, raw.data(), count * 2, t.source_offset + uint64_t(expert) * count * 2);
    fd_close(fd);
    std::vector<double> out(count);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t bits = uint32_t(raw[i]) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        out[i] = v;
    }
    return out;
}

Calibration read_calibration(const fs::path& dir) {
    Calibration c;
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const auto p = entry.path();
        if (p.extension() == ".ids" && p.stem().extension() == ".forcing") files.push_back(p);
    }
    std::sort(files.begin(), files.end());
    for (const auto& p : files) {
        std::vector<int32_t> ids(fs::file_size(p) / 4);
        std::ifstream f(p, std::ios::binary);
        f.read(reinterpret_cast<char*>(ids.data()), std::streamsize(ids.size() * 4));
        if (ids.size() > MAX_FORCING) ids.resize(MAX_FORCING);
        c.tokens += ids.size();
        c.names.push_back(p.filename().string());
        c.ids.push_back(std::move(ids));
    }
    if (c.ids.empty()) throw std::runtime_error("no hay casos .forcing.ids en " + dir.string());
    return c;
}

// FNV-1a de 64 bits de los IDs de calibración, en orden: identifica el corpus en el registro.
uint64_t fingerprint(const Calibration& c) {
    uint64_t h = 1469598103934665603ull;
    for (const auto& document : c.ids)
        for (int32_t id : document)
            for (int b = 0; b < 4; ++b) { h ^= uint8_t(uint32_t(id) >> (8 * b)); h *= 1099511628211ull; }
    return h;
}

std::string hex64(uint64_t v) { char b[17]; std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(v)); return b; }

}  // namespace helios::refine
