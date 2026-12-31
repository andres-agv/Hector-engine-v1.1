// src/io/direct_file.cpp

#include "direct_file.hpp"

#include <algorithm>
#include <cstring>
#include <memory>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace helios {
namespace {

// Un trozo alineado por hilo.
uint8_t* piece_buffer() {
    static thread_local std::unique_ptr<uint8_t[]> memory(new uint8_t[DirectFile::kPiece + 2 * DirectFile::kAlign]);
    const uintptr_t at = reinterpret_cast<uintptr_t>(memory.get());
    return reinterpret_cast<uint8_t*>((at + DirectFile::kAlign - 1) & ~uintptr_t(DirectFile::kAlign - 1));
}

}  // namespace

#ifdef _WIN32

bool DirectFile::open(const std::string& path) {
    close();
    const std::wstring wide = std::filesystem::u8path(path).wstring();
    for (const bool direct : {true, false}) {
        // Con FILE_FLAG_OVERLAPPED las lecturas de varios hilos no se esperan unas a otras.
        const DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (direct ? FILE_FLAG_NO_BUFFERING : 0);
        HANDLE h = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        handle_ = h;
        direct_ = direct;
        return true;
    }
    return false;
}

void DirectFile::close() {
    if (handle_) CloseHandle(handle_);
    handle_ = nullptr;
}

static size_t read_at(HANDLE handle, uint64_t offset, uint8_t* to, size_t bytes) {
    OVERLAPPED request{};
    request.Offset = DWORD(offset);
    request.OffsetHigh = DWORD(offset >> 32);
    request.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!request.hEvent) return 0;
    DWORD got = 0;
    const bool started = ReadFile(handle, to, DWORD(bytes), nullptr, &request) || GetLastError() == ERROR_IO_PENDING;
    if (!started || !GetOverlappedResult(handle, &request, &got, TRUE)) got = 0;
    CloseHandle(request.hEvent);
    return got;
}

#else

bool DirectFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    direct_ = fd_ >= 0;
    if (direct_ && ::pread(fd_, piece_buffer(), kAlign, 0) < 0) {   // se abre, pero no lo admite
        ::close(fd_);
        fd_ = -1;
        direct_ = false;
    }
    if (fd_ < 0) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ >= 0) (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    }
    return fd_ >= 0;
}

void DirectFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
}

static size_t read_at(int fd, uint64_t offset, uint8_t* to, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, to + done, bytes - done, off_t(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        done += size_t(n);
        // Una lectura directa solo se queda corta al final del fichero, y desde ahí ya no está alineada.
        if (done % DirectFile::kAlign) break;
    }
    return done;
}

#endif

bool DirectFile::read(uint64_t offset, void* destination, size_t bytes) const {
    const uint64_t begin = offset & ~uint64_t(kAlign - 1);
    const size_t skip = size_t(offset - begin);
    const size_t span = (skip + bytes + kAlign - 1) & ~(kAlign - 1);
    if (bytes == 0 || span > kPiece) return bytes == 0;
    uint8_t* buffer = piece_buffer();
#ifdef _WIN32
    const size_t got = read_at(handle_, begin, buffer, span);
#else
    const size_t got = read_at(fd_, begin, buffer, span);
    if (!direct_) (void)posix_fadvise(fd_, off_t(begin), off_t(span), POSIX_FADV_DONTNEED);
#endif
    if (got < skip + bytes) return false;
    std::memcpy(destination, buffer + skip, bytes);
    return true;
}

}  // namespace helios
