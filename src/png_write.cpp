#include "png_write.hpp"

#include "crc32.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace helios {
namespace {

void put32(std::vector<uint8_t>& out, uint32_t v) {
    for (int shift = 24; shift >= 0; shift -= 8) out.push_back(uint8_t(v >> shift));
}

void chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data) {
    put32(out, uint32_t(data.size()));
    std::vector<uint8_t> body(type, type + 4);
    body.insert(body.end(), data.begin(), data.end());
    out.insert(out.end(), body.begin(), body.end());
    put32(out, crc32_ieee(body.data(), body.size()));
}

// ---- deflate (RFC 1951) ----

constexpr uint16_t kLengthBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049,
                                   3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
constexpr uint8_t kCodeLengthOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

constexpr uint32_t kWindow = 32768, kMinMatch = 3, kMaxMatch = 258;
constexpr uint32_t kHashBits = 15, kMaxChain = 48, kNiceLength = 128;
constexpr size_t kBlockSymbols = size_t(1) << 15;

class BitWriter {
public:
    explicit BitWriter(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t bits, uint32_t count) {
        acc_ |= uint64_t(bits) << used_;
        used_ += count;
        while (used_ >= 8) { out_.push_back(uint8_t(acc_)); acc_ >>= 8; used_ -= 8; }
    }
    void flush() { if (used_) out_.push_back(uint8_t(acc_)); acc_ = 0; used_ = 0; }
private:
    std::vector<uint8_t>& out_;
    uint64_t acc_ = 0;
    uint32_t used_ = 0;
};

// Longitudes de código de Huffman de como mucho `limit` bits. Si el árbol óptimo pasa del límite, se
// aplanan las frecuencias (a la mitad, sin bajar de 1) y se rehace: pierde algo, pero es raro.
std::vector<uint8_t> huffman_lengths(std::vector<uint32_t> freq, uint32_t limit) {
    const size_t n = freq.size();
    std::vector<uint8_t> lengths(n, 0);
    for (;;) {
        std::vector<size_t> used;
        for (size_t i = 0; i < n; ++i) if (freq[i]) used.push_back(i);
        if (used.empty()) return lengths;
        if (used.size() == 1) { lengths[used[0]] = 1; return lengths; }
        // Nodos: hojas 0..n−1, internos a partir de n; parent apunta al padre.
        std::vector<int> parent(2 * n, -1);
        using Item = std::pair<uint64_t, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
        for (size_t i : used) heap.push({freq[i], int(i)});
        int next = int(n);
        while (heap.size() > 1) {
            const Item a = heap.top(); heap.pop();
            const Item b = heap.top(); heap.pop();
            parent[size_t(a.second)] = parent[size_t(b.second)] = next;
            heap.push({a.first + b.first, next++});
        }
        uint32_t deepest = 0;
        for (size_t i : used) {
            uint32_t depth = 0;
            for (int at = int(i); parent[size_t(at)] >= 0; at = parent[size_t(at)]) ++depth;
            lengths[i] = uint8_t(std::min<uint32_t>(depth, 255));
            deepest = std::max(deepest, depth);
        }
        if (deepest <= limit) return lengths;
        for (size_t i : used) freq[i] = std::max<uint32_t>(1, freq[i] >> 1);
    }
}

// Códigos canónicos a partir de las longitudes, ya invertidos (deflate escribe el bit alto primero).
std::vector<uint16_t> canonical_codes(const std::vector<uint8_t>& lengths) {
    uint32_t count[16] = {}, next[16] = {};
    for (uint8_t l : lengths) if (l) ++count[l];
    uint32_t code = 0;
    for (int bits = 1; bits < 16; ++bits) { code = (code + count[bits - 1]) << 1; next[bits] = code; }
    std::vector<uint16_t> codes(lengths.size(), 0);
    for (size_t i = 0; i < lengths.size(); ++i) {
        const uint32_t l = lengths[i];
        if (!l) continue;
        uint32_t c = next[l]++, reversed = 0;
        for (uint32_t b = 0; b < l; ++b) { reversed = (reversed << 1) | (c & 1); c >>= 1; }
        codes[i] = uint16_t(reversed);
    }
    return codes;
}

struct Symbol {
    uint16_t length;   // literal (0..255) si distance == 0; si no, longitud de la copia
    uint16_t distance;
};

int length_code(uint32_t length) {
    int i = 28;
    while (kLengthBase[i] > length) --i;
    return i;
}

int distance_code(uint32_t distance) {
    int i = 29;
    while (kDistBase[i] > distance) --i;
    return i;
}

void write_block(BitWriter& bits, const std::vector<Symbol>& symbols, bool last) {
    std::vector<uint32_t> lit_freq(286, 0), dist_freq(30, 0);
    for (const Symbol& s : symbols) {
        if (!s.distance) { ++lit_freq[s.length]; continue; }
        ++lit_freq[257 + size_t(length_code(s.length))];
        ++dist_freq[size_t(distance_code(s.distance))];
    }
    lit_freq[256] = 1;
    // Algunos lectores no aceptan un árbol de distancias con menos de dos códigos.
    for (size_t i = 0, used = size_t(std::count_if(dist_freq.begin(), dist_freq.end(), [](uint32_t f) { return f > 0; }));
         used < 2; ++i)
        if (!dist_freq[i]) { dist_freq[i] = 1; ++used; }
    const std::vector<uint8_t> lit_len = huffman_lengths(lit_freq, 15), dist_len = huffman_lengths(dist_freq, 15);
    const std::vector<uint16_t> lit_code = canonical_codes(lit_len), dist_code = canonical_codes(dist_len);

    size_t hlit = 286, hdist = 30;
    while (hlit > 257 && !lit_len[hlit - 1]) --hlit;
    while (hdist > 1 && !dist_len[hdist - 1]) --hdist;
    std::vector<uint8_t> all(lit_len.begin(), lit_len.begin() + std::ptrdiff_t(hlit));
    all.insert(all.end(), dist_len.begin(), dist_len.begin() + std::ptrdiff_t(hdist));
    // Las longitudes, con las repeticiones 16 (la anterior 3-6 veces), 17 (ceros 3-10) y 18 (ceros 11-138).
    struct Run { uint8_t symbol, extra_bits; uint8_t extra; };
    std::vector<Run> runs;
    for (size_t i = 0; i < all.size();) {
        size_t j = i;
        while (j < all.size() && all[j] == all[i]) ++j;
        size_t n = j - i;
        if (all[i] == 0) {
            while (n >= 11) { const size_t k = std::min<size_t>(n, 138); runs.push_back({18, 7, uint8_t(k - 11)}); n -= k; }
            if (n >= 3) { runs.push_back({17, 3, uint8_t(n - 3)}); n = 0; }
            while (n--) runs.push_back({0, 0, 0});
        } else {
            runs.push_back({all[i], 0, 0});
            --n;
            while (n >= 3) { const size_t k = std::min<size_t>(n, 6); runs.push_back({16, 2, uint8_t(k - 3)}); n -= k; }
            while (n--) runs.push_back({all[i], 0, 0});
        }
        i = j;
    }
    std::vector<uint32_t> cl_freq(19, 0);
    for (const Run& r : runs) ++cl_freq[r.symbol];
    const std::vector<uint8_t> cl_len = huffman_lengths(cl_freq, 7);
    const std::vector<uint16_t> cl_code = canonical_codes(cl_len);
    size_t hclen = 19;
    while (hclen > 4 && !cl_len[kCodeLengthOrder[hclen - 1]]) --hclen;

    bits.put(last ? 1 : 0, 1);
    bits.put(2, 2);   // Huffman propio
    bits.put(uint32_t(hlit - 257), 5);
    bits.put(uint32_t(hdist - 1), 5);
    bits.put(uint32_t(hclen - 4), 4);
    for (size_t i = 0; i < hclen; ++i) bits.put(cl_len[kCodeLengthOrder[i]], 3);
    for (const Run& r : runs) {
        bits.put(cl_code[r.symbol], cl_len[r.symbol]);
        if (r.extra_bits) bits.put(r.extra, r.extra_bits);
    }
    for (const Symbol& s : symbols) {
        if (!s.distance) { bits.put(lit_code[s.length], lit_len[s.length]); continue; }
        const int lc = length_code(s.length), dc = distance_code(s.distance);
        bits.put(lit_code[257 + size_t(lc)], lit_len[257 + size_t(lc)]);
        if (kLengthExtra[lc]) bits.put(s.length - kLengthBase[lc], kLengthExtra[lc]);
        bits.put(dist_code[size_t(dc)], dist_len[size_t(dc)]);
        if (kDistExtra[dc]) bits.put(s.distance - kDistBase[dc], kDistExtra[dc]);
    }
    bits.put(lit_code[256], lit_len[256]);
}

// LZ77 con cadenas de hash de 3 bytes y una posición de espera («lazy»), como zlib a niveles medios.
class Matcher {
public:
    explicit Matcher(const std::vector<uint8_t>& data)
        : data_(data), head_(size_t(1) << kHashBits, -1), prev_(kWindow, -1) {}

    // La copia más larga que empieza en `at` (longitud 0 si no hay ninguna de 3 o más).
    void longest(size_t at, uint32_t& length, uint32_t& distance) const {
        length = 0; distance = 0;
        if (at + kMinMatch > data_.size()) return;
        const uint32_t limit = uint32_t(std::min<size_t>(kMaxMatch, data_.size() - at));
        int64_t candidate = head_[hash(at)];
        for (uint32_t chain = 0; candidate >= 0 && chain < kMaxChain; ++chain) {
            const size_t c = size_t(candidate);
            if (at - c > kWindow - 262) break;   // margen de zlib: la ventana efectiva queda en 32 K − 262
            if (data_[c + length] == data_[at + length]) {
                uint32_t n = 0;
                while (n < limit && data_[c + n] == data_[at + n]) ++n;
                if (n > length) {
                    length = n; distance = uint32_t(at - c);
                    if (n >= kNiceLength || n == limit) break;
                }
            }
            candidate = prev_[c & (kWindow - 1)];
        }
        if (length < kMinMatch) length = 0;
    }

    void insert(size_t at) {
        if (at + kMinMatch > data_.size()) return;
        const uint32_t h = hash(at);
        prev_[at & (kWindow - 1)] = head_[h];
        head_[h] = int64_t(at);
    }

private:
    uint32_t hash(size_t at) const {
        const uint32_t v = uint32_t(data_[at]) | uint32_t(data_[at + 1]) << 8 | uint32_t(data_[at + 2]) << 16;
        return (v * 2654435761u) >> (32 - kHashBits);
    }
    const std::vector<uint8_t>& data_;
    std::vector<int64_t> head_, prev_;
};

void deflate(const std::vector<uint8_t>& data, std::vector<uint8_t>& out) {
    BitWriter bits(out);
    Matcher matcher(data);
    std::vector<Symbol> symbols;
    symbols.reserve(kBlockSymbols + 2);
    auto emit = [&](Symbol s) {
        symbols.push_back(s);
        if (symbols.size() >= kBlockSymbols) { write_block(bits, symbols, false); symbols.clear(); }
    };
    size_t at = 0;
    uint32_t length = 0, distance = 0;
    matcher.longest(0, length, distance);
    while (at < data.size()) {
        if (length) {
            // Espera de una posición: si la siguiente da una copia más larga, este byte va suelto.
            matcher.insert(at);
            uint32_t next_length = 0, next_distance = 0;
            if (length < kNiceLength) matcher.longest(at + 1, next_length, next_distance);
            if (next_length > length) {
                emit({data[at], 0});
                ++at;
                length = next_length; distance = next_distance;
                continue;
            }
            emit({uint16_t(length), uint16_t(distance)});
            for (size_t k = 1; k < length; ++k) matcher.insert(at + k);
            at += length;
        } else {
            matcher.insert(at);
            emit({data[at], 0});
            ++at;
        }
        matcher.longest(at, length, distance);
    }
    write_block(bits, symbols, true);
    bits.flush();
}

uint8_t paeth(int a, int b, int c) {
    const int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    return uint8_t(pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
}

}  // namespace

std::vector<uint8_t> zlib_compress(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> z = {0x78, 0x9C};
    deflate(data, z);
    uint32_t a = 1, b = 0;   // Adler-32 de lo que se comprime
    for (size_t i = 0; i < data.size();) {
        const size_t end = std::min(data.size(), i + 5552);   // sin pasar de 2³² antes del módulo
        for (; i < end; ++i) { a += data[i]; b += a; }
        a %= 65521; b %= 65521;
    }
    put32(z, (b << 16) | a);
    return z;
}

std::vector<uint8_t> encode_png(const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height, uint32_t channels) {
    if ((channels != 3 && channels != 4) || width == 0 || height == 0 || pixels.size() != size_t(width) * height * channels)
        throw std::runtime_error("PNG: tamaño de imagen");
    // Cada fila con el filtro (0 ninguno, 1 izquierda, 2 arriba, 3 media, 4 Paeth) cuya salida, leída
    // con signo, suma menos: la heurística de libpng.
    const size_t row = size_t(width) * channels, bpp = channels;
    std::vector<uint8_t> raw;
    raw.reserve(height * (row + 1));
    std::vector<uint8_t> trial(row), best(row);
    const std::vector<uint8_t> zero(row, 0);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* cur = pixels.data() + size_t(y) * row;
        const uint8_t* up = y ? cur - row : zero.data();
        uint64_t best_cost = UINT64_MAX;
        uint8_t best_filter = 0;
        for (uint8_t filter = 0; filter < 5; ++filter) {
            uint64_t cost = 0;
            for (size_t x = 0; x < row; ++x) {
                const int a = x >= bpp ? cur[x - bpp] : 0, b = up[x], c = x >= bpp ? up[x - bpp] : 0;
                uint8_t v = cur[x];
                switch (filter) {
                    case 1: v = uint8_t(v - a); break;
                    case 2: v = uint8_t(v - b); break;
                    case 3: v = uint8_t(v - ((a + b) >> 1)); break;
                    case 4: v = uint8_t(v - paeth(a, b, c)); break;
                    default: break;
                }
                trial[x] = v;
                cost += uint64_t(std::abs(int(int8_t(v))));
            }
            if (cost < best_cost) { best_cost = cost; best_filter = filter; best.swap(trial); }
        }
        raw.push_back(best_filter);
        raw.insert(raw.end(), best.begin(), best.end());
    }

    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<uint8_t> header;
    put32(header, width);
    put32(header, height);
    header.insert(header.end(), {8, uint8_t(channels == 4 ? 6 : 2), 0, 0, 0});   // 8 bits, RGB o RGBA, deflate, filtros, sin entrelazado
    chunk(out, "IHDR", header);
    chunk(out, "IDAT", zlib_compress(raw));
    chunk(out, "IEND", {});
    return out;
}

bool write_png(const std::string& path, const std::vector<uint8_t>& pixels, uint32_t width, uint32_t height, uint32_t channels) {
    const std::vector<uint8_t> png = encode_png(pixels, width, height, channels);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png.data()), std::streamsize(png.size()));
    return bool(file);
}

}  // namespace helios
