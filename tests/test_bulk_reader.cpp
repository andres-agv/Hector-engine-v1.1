// BulkReader (src/io/bulk_reader.*): da los mismos bytes que hay en el fichero, sea cual sea la alineación, el
// tamaño o el final del fichero, y falla si se pide más allá. Sin lectura directa (Linux), 77: saltada.
#include "bulk_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace helios;

int main() {
    std::mt19937_64 rng(11);
    std::vector<uint8_t> data((size_t(37) << 20) + 1234);   // sin acabar en 4096
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(rng() >> 24);
    const auto path = std::filesystem::temp_directory_path() / ("bulk_reader_" + std::to_string(std::random_device{}()));
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
    int bad = 0;
    bool direct = false;
    {
        BulkReader reader;
        direct = reader.open(path.string());
        const auto check = [&](size_t at, size_t bytes) {
            std::vector<uint8_t> out(bytes + 2, 0xA5);   // un byte de guarda a cada lado
            const bool ok = reader.read(at, out.data() + 1, bytes) && out.front() == 0xA5 && out.back() == 0xA5 &&
                            std::equal(out.begin() + 1, out.end() - 1, data.begin() + std::ptrdiff_t(at));
            if (!ok) { std::printf("FAIL: %zu bytes desde %zu\n", bytes, at); ++bad; }
        };
        if (direct) {
            const size_t mib = size_t(1) << 20;
            for (size_t at : {size_t(0), size_t(1), size_t(4095), size_t(4096), mib - 1, mib, 3 * mib + 77})
                for (size_t bytes : {size_t(0), size_t(1), size_t(4096), size_t(4097), mib, mib + 1, 8 * mib, 9 * mib + 5, 20 * mib}) check(at, bytes);
            check(0, data.size());
            check(data.size() - 1, 1);
            check(data.size() - 5000, 5000);
            for (int i = 0; i < 200; ++i) {
                const size_t at = rng() % data.size();
                check(at, 1 + rng() % std::min<size_t>(data.size() - at, 12 * mib));
            }
            std::vector<uint8_t> out(10000);
            if (reader.read(data.size() - 100, out.data(), out.size())) { std::printf("FAIL: leyó más allá del final\n"); ++bad; }
            check(12345, 3 * mib);   // y sigue sirviendo después
        }
    }
    std::filesystem::remove(path);
    if (!direct) { std::printf("SALTADA: sin lectura directa\n"); return 77; }
    std::printf(bad ? "FAIL: %d\n" : "PASS: lectura directa, %d fallos\n", bad);
    return bad != 0;
}
