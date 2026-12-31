// crc32.hpp
// CRC-32 (IEEE 802.3, el de zlib) de las cabeceras HNFv10.
//
// Con zlib disponible se usa el suyo. Donde no la hay —lo normal en Windows,
// que no trae zlib de sistema— CMake define HELIOS_BUILTIN_CRC32 y se usa esta
// versión por tabla, que da el mismo resultado: las cabeceras miden 508 bytes,
// la velocidad no importa.

#pragma once

#include <cstddef>
#include <cstdint>

#ifdef HELIOS_BUILTIN_CRC32

namespace helios {

inline uint32_t crc32_ieee(const uint8_t* data, size_t size) {
    static const struct Table {
        uint32_t entry[256];
        Table() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int bit = 0; bit < 8; ++bit) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                entry[i] = c;
            }
        }
    } table;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) crc = table.entry[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

}  // namespace helios

#else

#include <zlib.h>

namespace helios {

inline uint32_t crc32_ieee(const uint8_t* data, size_t size) {
    return uint32_t(::crc32(0L, data, uInt(size)));
}

}  // namespace helios

#endif
