// src/io/bulk_reader.cpp

#include "bulk_reader.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#endif

namespace helios {

#ifdef _WIN32

namespace {

constexpr size_t kAlign = 4096;
constexpr size_t kPiece = size_t(1) << 20;
constexpr size_t kPieces = 8;   // peticiones a la vez

}  // namespace

struct BulkReader::State {
    struct Piece {
        OVERLAPPED request{};
        uint8_t* buffer = nullptr;
        uint64_t at = 0;
        size_t span = 0;
        bool pending = false;
    };
    std::string path;
    HANDLE file = INVALID_HANDLE_VALUE;
    uint8_t* memory = nullptr;
    Piece pieces[kPieces];

    ~State() {
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
        for (Piece& p : pieces) if (p.request.hEvent) CloseHandle(p.request.hEvent);
        if (memory) VirtualFree(memory, 0, MEM_RELEASE);
    }

    bool start(Piece& p, uint64_t at, size_t span) {
        const HANDLE event = p.request.hEvent;
        p.request = OVERLAPPED{};
        p.request.hEvent = event;
        p.request.Offset = DWORD(at);
        p.request.OffsetHigh = DWORD(at >> 32);
        p.at = at;
        p.span = span;
        p.pending = ReadFile(file, p.buffer, DWORD(span), nullptr, &p.request) || GetLastError() == ERROR_IO_PENDING;
        return p.pending;
    }

    // Espera a la petición; los bytes leídos.
    size_t wait(Piece& p) {
        if (!p.pending) return 0;
        DWORD got = 0;
        if (!GetOverlappedResult(file, &p.request, &got, TRUE)) got = 0;
        p.pending = false;
        return got;
    }
};

BulkReader::BulkReader() = default;
BulkReader::~BulkReader() = default;

bool BulkReader::is_open() const { return state_ != nullptr; }
void BulkReader::close() { state_.reset(); }

bool BulkReader::open(const std::string& path) {
    if (state_ && state_->path == path) return true;
    close();
    const char* off = std::getenv("HELIOS_CARGA_DIRECTA");
    if (off && *off == '0') return false;
    auto state = std::make_unique<State>();
    state->path = path;
    // La ruta, como la abre std::ifstream en el resto del cargador.
    state->file = CreateFileW(std::filesystem::path(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (state->file == INVALID_HANDLE_VALUE) return false;
    state->memory = static_cast<uint8_t*>(VirtualAlloc(nullptr, kPieces * kPiece, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!state->memory) return false;
    for (size_t i = 0; i < kPieces; ++i) {
        state->pieces[i].buffer = state->memory + i * kPiece;
        state->pieces[i].request.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!state->pieces[i].request.hEvent) return false;
    }
    state_ = std::move(state);
    return true;
}

bool BulkReader::read(uint64_t offset, void* destination, size_t bytes) {
    if (!state_) return false;
    if (!bytes) return true;
    State& s = *state_;
    const uint64_t end = offset + bytes, last = (end + kAlign - 1) & ~uint64_t(kAlign - 1);
    uint64_t next = offset & ~uint64_t(kAlign - 1);
    bool ok = true;
    const auto launch = [&](State::Piece& p) {
        if (!ok || next >= last) return;
        const size_t span = size_t(std::min<uint64_t>(kPiece, last - next));
        ok = s.start(p, next, span);
        next += span;
    };
    for (State::Piece& p : s.pieces) launch(p);
    // En el orden en que se pidieron. Si algo falla, se espera a las que queden: escriben en el búfer.
    for (size_t turn = 0; s.pieces[turn % kPieces].pending; ++turn) {
        State::Piece& p = s.pieces[turn % kPieces];
        const size_t got = s.wait(p);
        const uint64_t from = std::max(p.at, offset), to = std::min<uint64_t>(p.at + p.span, end);
        if (p.at + got < to) ok = false;   // al final del fichero llega menos de lo alineado, y es lo normal
        if (!ok) continue;
        std::memcpy(static_cast<uint8_t*>(destination) + (from - offset), p.buffer + (from - p.at), size_t(to - from));
        launch(p);
    }
    return ok;
}

#else

struct BulkReader::State {};
BulkReader::BulkReader() = default;
BulkReader::~BulkReader() = default;
bool BulkReader::is_open() const { return false; }
void BulkReader::close() {}
bool BulkReader::open(const std::string&) { return false; }
bool BulkReader::read(uint64_t, void*, size_t) { return false; }

#endif

}  // namespace helios
