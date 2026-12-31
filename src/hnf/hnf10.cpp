// HNFv10: lector del contenedor. Ver hnf10.hpp.
#include "hnf10.hpp"
#include "crc32.hpp"
#include "dtype.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

// libxxhash 0.8 del sistema, sin cabecera de desarrollo: la misma ABI que xxhash.h.
extern "C" {
struct XXH128_hash_t { uint64_t low64, high64; };
XXH128_hash_t XXH3_128bits(const void* data, size_t length);
}

namespace helios { namespace hnf10 {
namespace {

constexpr size_t HEADER = 512;
constexpr uint64_t PAYLOAD_START = 4096, ALIGN = 4096;
constexpr uint32_t OPTIONAL_SECTION = 1u << 31, NONE = 0xFFFFFFFFu;

using Hash = std::array<uint8_t, 16>;

Hash xxh3_128(const void* data, size_t length) {
    const XXH128_hash_t h = XXH3_128bits(data, length);
    Hash out;
    std::memcpy(out.data(), &h.low64, 8);
    std::memcpy(out.data() + 8, &h.high64, 8);
    return out;
}

template <typename T> T at(const uint8_t* p) { T v; std::memcpy(&v, p, sizeof(T)); return v; }

struct Header {
    uint64_t sequence = 0, metadata_offset = 0, metadata_size = 0, file_size = 0;
    uint32_t state = 0;
    Hash metadata_hash{};
};

bool parse_header(const uint8_t* b, Header& h) {
    if (std::memcmp(b, MAGIC, 8) != 0 || at<uint16_t>(b + 8) != 10 || at<uint32_t>(b + 12) != HEADER) return false;
    if (at<uint32_t>(b + 508) != crc32_ieee(b, 508)) return false;
    h.sequence = at<uint64_t>(b + 16);
    h.state = at<uint32_t>(b + 24);
    h.metadata_offset = at<uint64_t>(b + 32);
    h.metadata_size = at<uint64_t>(b + 40);
    std::memcpy(h.metadata_hash.data(), b + 48, 16);
    h.file_size = at<uint64_t>(b + 64);
    return (h.state == 1 || h.state == 2) && h.metadata_offset >= PAYLOAD_START && h.metadata_offset % ALIGN == 0 &&
           h.metadata_offset + h.metadata_size <= h.file_size;
}

// Lector acotado de una sección, con las cadenas de STRINGS.
struct In {
    const uint8_t* b; size_t size, pos = 0;
    const uint8_t* strings; size_t strings_size;
    bool ok = true;
    const uint8_t* take(size_t n) { if (!ok || pos + n > size) { ok = false; return nullptr; } const uint8_t* p = b + pos; pos += n; return p; }
    uint8_t u8() { const uint8_t* p = take(1); return p ? *p : 0; }
    uint32_t u32() { const uint8_t* p = take(4); return p ? at<uint32_t>(p) : 0; }
    uint64_t u64() { const uint8_t* p = take(8); return p ? at<uint64_t>(p) : 0; }
    double f64() { const uint8_t* p = take(8); return p ? at<double>(p) : 0.0; }
    Hash h() { Hash v{}; const uint8_t* p = take(16); if (p) std::memcpy(v.data(), p, 16); return v; }
    std::string s() {
        const uint32_t o = u32(), l = u32();
        if (!ok || uint64_t(o) + l > strings_size) { ok = false; return {}; }
        return std::string(reinterpret_cast<const char*>(strings) + o, l);
    }
};

// Bytes de `elements` pesos en `dtype`; 0 si el dtype no se conoce o la forma no es divisible.
uint64_t bytes_for(const std::string& dtype, uint64_t elements) {
    const auto block = [&](uint64_t bytes) { return elements % 256 == 0 ? elements / 256 * bytes : 0; };
    if (dtype == "fp32" || dtype == "int32") return elements * 4;
    if (dtype == "fp16" || dtype == "bf16") return elements * 2;
    if (dtype == "int8") return elements;
    if (dtype == "hq31") return block(136);
    if (dtype == "hq31_g16") return block(120);
    // 4 y 3 bits simétricos por grupos de 32 (hqs_v3).
    if (dtype == "hq43_g32") return block(136);
    if (dtype == "hq33_g32") return block(104);
    if (dtype == "hq44") return block(152);
    if (dtype == "hq52") return block(184);
    if (dtype == "hq62") return block(264);
    if (dtype == "hq8") return block(272);
    // Los expertos tal como los publica su autor (kernels/moe/moe_fp4.cu), por tramos de 32.
    if (dtype == "nvfp4") return elements % 32 == 0 ? elements / 32 * 18 : 0;
    if (dtype == "mxfp8") return elements % 32 == 0 ? elements / 32 * 33 : 0;
    // Los 4 bits de Muse Glimmer 1.5 (kernels/matmul/matmul_fq4.cu) y los de su borrador, por grupos de 32.
    if (dtype == "fq4_g256") return block(132);
    if (dtype == "q4a_b32") return elements % 32 == 0 ? elements / 32 * 20 : 0;
    // Por bloques de 32 (la tabla de n-gramas del Qwen4): Q8_0 e IQ4_NL.
    if (dtype == "q8_b32") return elements % 32 == 0 ? elements / 32 * 34 : 0;
    if (dtype == "iq4nl_b32") return elements % 32 == 0 ? elements / 32 * 18 : 0;
    return 0;
}

bool known(uint32_t kind) {
    return kind == TEXT || kind == VISION || kind == AUDIO || kind == VIDEO || kind == DIFFUSION || kind == AUTOENCODER || kind == DRAFT ||
           kind == TOKENIZER || kind == CONFIG || kind == TEMPLATE || kind == LORA;
}

}  // namespace

bool is_hnf10(std::ifstream& file) {
    char magic[8] = {};
    file.clear();
    file.seekg(0);
    file.read(magic, 8);
    const bool yes = file.good() && std::memcmp(magic, MAGIC, 8) == 0;
    file.clear();
    file.seekg(0);
    return yes;
}

bool read(std::ifstream& file, Contents& out, std::string& error, bool allow_in_progress) {
    file.clear();
    file.seekg(0, std::ios::end);
    const uint64_t length = uint64_t(file.tellg());
    uint8_t slots[2][HEADER] = {};
    file.seekg(0);
    file.read(reinterpret_cast<char*>(slots), sizeof(slots));
    if (!file.good()) { error = "HNFv10 más corto que sus cabeceras"; return false; }

    // La válida con mayor secuencia; «en curso» rechaza el fichero aunque la otra esté completa.
    bool found = false;
    Header best;
    std::vector<uint8_t> metadata;
    for (const auto& slot : slots) {
        Header h;
        if (!parse_header(slot, h) || h.file_size > length) continue;
        std::vector<uint8_t> bytes(h.metadata_size);
        file.clear();
        file.seekg(std::streamoff(h.metadata_offset));
        file.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!file.good() || xxh3_128(bytes.data(), bytes.size()) != h.metadata_hash) continue;
        if (!found || h.sequence > best.sequence) { best = h; metadata.swap(bytes); found = true; }
    }
    if (!found) { error = "HNFv10 sin ninguna cabecera válida"; return false; }
    if (best.state != 1 && !allow_in_progress) { error = "HNFv10 con una escritura de pesos en curso: repararlo antes de usarlo"; return false; }
    out.state = best.state;
    out.sequence = best.sequence;
    out.file_size = best.file_size;

    // Tabla de secciones.
    const uint8_t* m = metadata.data();
    if (metadata.size() < 16 || std::memcmp(m, "HNFM", 4) != 0 || at<uint32_t>(m + 4) != 1) { error = "metadatos HNFv10 sin magic o de otra versión"; return false; }
    const uint32_t count = at<uint32_t>(m + 8);
    if (16 + 24ull * count > metadata.size()) { error = "tabla de secciones truncada"; return false; }
    std::map<uint32_t, std::pair<const uint8_t*, size_t>> sections;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* e = m + 16 + 24 * i;
        const uint32_t type = at<uint32_t>(e);
        const uint64_t offset = at<uint64_t>(e + 8), size = at<uint64_t>(e + 16);
        if (offset + size > metadata.size()) { error = "sección fuera de los metadatos"; return false; }
        if (type >= 1 && type <= 6) sections[type] = {m + offset, size_t(size)};
        else if (!(type & OPTIONAL_SECTION)) { error = "sección obligatoria desconocida en HNFv10"; return false; }
    }
    for (uint32_t type : {1u, 2u, 3u, 6u}) if (!sections.count(type)) { error = "falta una sección de metadatos HNFv10"; return false; }
    const auto [strings, strings_size] = sections[1];

    In c{sections[2].first, sections[2].second, 0, strings, strings_size};
    std::vector<Hash> composites, resource_hashes;
    std::vector<uint32_t> formula_of;   // índice en MEMORY de cada componente, o 0xFFFFFFFF
    for (uint32_t n = c.u32(), i = 0; i < n && c.ok; ++i) {
        Component x;
        x.id = c.u32(); x.kind = c.u32(); x.required = (c.u32() & 1) != 0; x.name = c.s();
        x.offset = c.u64(); x.size = c.u64(); const uint32_t alignment = c.u32(); c.u32();
        x.weight_bytes = c.u64(); formula_of.push_back(c.u32());
        x.first_tensor = c.u32(); x.tensor_count = c.u32(); c.u32();   // depende de
        composites.push_back(c.h()); resource_hashes.push_back(c.h());
        if (!known(x.kind) && x.required) { error = "componente obligatorio de tipo desconocido: " + x.name; return false; }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || (x.size > 0 && (x.offset < PAYLOAD_START || x.offset % alignment != 0)) ||
            x.offset + x.size > best.metadata_offset) {
            error = "payload fuera de sitio: " + x.name; return false;
        }
        out.components.push_back(x);
    }
    if (!c.ok || c.pos != c.size) { error = "sección de componentes mal formada"; return false; }
    // Los recursos sin tensores (tokenizer, configuración, plantilla) son pocos MB: su hash de
    // bytes se comprueba siempre. Los pesos, no (§6: bajo demanda, con `hnf10 verify`).
    for (size_t i = 0; i < out.components.size(); ++i) {
        const Component& x = out.components[i];
        if (x.tensor_count != 0 || x.size == 0) continue;
        std::vector<uint8_t> bytes(x.size);
        file.clear();
        file.seekg(std::streamoff(x.offset));
        file.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
        if (!file.good()) { error = "no leo el recurso " + x.name; return false; }
        if (xxh3_128(bytes.data(), bytes.size()) != resource_hashes[i]) {
            error = "el recurso " + x.name + " no cuadra con su hash: fichero dañado"; return false;
        }
    }

    In t{sections[3].first, sections[3].second, 0, strings, strings_size};
    std::vector<Hash> hashes;
    for (uint32_t n = t.u32(), i = 0; i < n && t.ok; ++i) {
        Tensor x;
        x.name = t.s(); x.component = t.u32(); x.layer = int32_t(t.u32()); x.dtype = DTypeRegistry::canonical_name(t.s());
        const uint32_t rank = t.u32(); t.u32();
        for (uint32_t d = 0; d < 4; ++d) { const uint64_t v = t.u64(); if (d < rank) x.shape.push_back(uint32_t(v)); }
        x.logical_last = t.u64();
        x.offset = t.u64(); x.size = t.u64(); x.experts = t.u32(); t.u32();
        hashes.push_back(t.h()); x.source = t.s(); t.u64();  // hash del origen
        if (rank < 1 || rank > 4) { error = "rango de tensor no admitido: " + x.name; return false; }
        out.tensors.push_back(std::move(x));
    }
    if (!t.ok || t.pos != t.size) { error = "sección de tensores mal formada"; return false; }

    // Tensores dentro de su componente, sin solapes, y compuesto de cada componente.
    for (size_t i = 0; i < out.components.size(); ++i) {
        const Component& x = out.components[i];
        if (uint64_t(x.first_tensor) + x.tensor_count > out.tensors.size()) { error = "tensores fuera del índice: " + x.name; return false; }
        std::vector<uint8_t> buf;
        for (uint32_t k = x.first_tensor; k < x.first_tensor + x.tensor_count; ++k) {
            const Tensor& y = out.tensors[k];
            if (y.component != x.id || y.offset < x.offset || y.offset + y.size > x.offset + x.size) {
                error = "tensor fuera de su componente: " + y.name; return false;
            }
            const uint8_t* o = reinterpret_cast<const uint8_t*>(&y.offset);
            const uint8_t* s = reinterpret_cast<const uint8_t*>(&y.size);
            buf.insert(buf.end(), o, o + 8);
            buf.insert(buf.end(), s, s + 8);
            buf.insert(buf.end(), hashes[k].begin(), hashes[k].end());
        }
        if (xxh3_128(buf.data(), buf.size()) != composites[i]) { error = "el compuesto no cuadra con sus tensores: " + x.name; return false; }
    }
    // Nombres únicos y tamaño coherente con dtype y forma física.
    {
        std::map<std::string, int> seen;
        for (const auto& y : out.tensors) {
            if (seen[y.name]++) { error = "tensor repetido: " + y.name; return false; }
            uint64_t elements = 1;
            for (uint32_t d : y.shape) elements *= d;
            const uint64_t expected = bytes_for(y.dtype, elements);
            if (expected == 0 || expected != y.size) { error = "tamaño incoherente con dtype y forma: " + y.name; return false; }
            if (y.logical_last > y.shape.back()) { error = "más columnas lógicas que físicas: " + y.name; return false; }
        }
    }
    // Cada tensor en exactamente un rango de componente y dentro de la zona de payloads.
    std::vector<uint32_t> owners(out.tensors.size(), 0);
    for (const auto& x : out.components)
        for (uint32_t k = x.first_tensor; k < x.first_tensor + x.tensor_count; ++k) ++owners[k];
    for (size_t k = 0; k < out.tensors.size(); ++k) {
        const Tensor& y = out.tensors[k];
        if (owners[k] != 1) { error = "tensor en " + std::to_string(owners[k]) + " rangos de componente: " + y.name; return false; }
        if (y.offset < PAYLOAD_START || y.offset + y.size < y.offset || y.offset + y.size > best.metadata_offset) {
            error = "tensor fuera de la zona de payloads: " + y.name; return false;
        }
    }
    // Fórmulas de memoria: variables 1–4, exponentes 1–3, coeficientes finitos y no
    // negativos, y un máximo para cada variable que se use.
    std::vector<double> at_maximum;   // cada fórmula evaluada en sus máximos
    if (sections.count(4)) {
        In f{sections[4].first, sections[4].second, 0, strings, strings_size};
        for (uint32_t n = f.u32(), i = 0; i < n && f.ok; ++i) {
            double bytes = double(f.u64());
            const uint32_t terms = f.u32(), maxima = f.u32();
            struct Term { uint32_t variable, power; double coefficient; };
            std::vector<Term> list;
            for (uint32_t k = 0; k < terms && f.ok; ++k) { Term t{f.u32(), f.u32(), f.f64()}; list.push_back(t); }
            bool has_max[5] = {};
            uint64_t max_of[5] = {};
            for (uint32_t k = 0; k < maxima && f.ok; ++k) {
                const uint32_t v = f.u32(); f.u32(); const uint64_t max = f.u64();
                if (v < 1 || v > 4 || max == 0 || has_max[v]) { error = "fórmula de memoria con máximos no válidos"; return false; }
                has_max[v] = true;
                max_of[v] = max;
            }
            for (const Term& t : list) {
                if (t.variable < 1 || t.variable > 4 || t.power < 1 || t.power > 3 || !(t.coefficient >= 0.0) ||
                    t.coefficient == HUGE_VAL || !has_max[t.variable]) {
                    error = "fórmula de memoria no válida"; return false;
                }
                bytes += t.coefficient * std::pow(double(max_of[t.variable]), double(t.power));
            }
            at_maximum.push_back(bytes);
        }
        if (!f.ok || f.pos != f.size) { error = "sección de memoria mal formada"; return false; }
    }
    for (size_t i = 0; i < out.components.size(); ++i) {
        const uint32_t formula = formula_of[i];
        if (formula == 0xFFFFFFFFu) continue;
        if (formula >= at_maximum.size() || !(at_maximum[formula] < 1.8e19)) {
            error = "fórmula de memoria inexistente o desbordada: " + out.components[i].name; return false;
        }
        out.components[i].working_bytes = uint64_t(std::ceil(at_maximum[formula]));
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& y : out.tensors) ranges.push_back({y.offset, y.offset + y.size});
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) if (ranges[i - 1].second > ranges[i].first) { error = "tensores solapados en HNFv10"; return false; }

    In p{sections[6].first, sections[6].second, 0, strings, strings_size};
    for (uint32_t n = p.u32(), i = 0; i < n && p.ok; ++i) {
        Property x;
        x.component = p.u32(); x.key = p.s(); x.type = p.u8();
        switch (x.type) {
            case 1: x.boolean = p.u8() != 0; break;
            case 2: x.integer = int64_t(p.u64()); break;
            case 3: x.real = p.f64(); break;
            case 4: x.text = p.s(); break;
            case 5: { const uint32_t l = p.u32(); p.take(l); break; }
            default: error = "propiedad de tipo desconocido: " + x.key; return false;
        }
        out.properties.push_back(std::move(x));
    }
    if (best.state == 2) {
        // La procedencia solo interesa aquí: su último paso es la edición abierta.
        if (!sections.count(5)) { error = "HNFv10 en curso sin procedencia"; return false; }
        In s{sections[5].first, sections[5].second, 0, strings, strings_size};
        uint32_t state = 0;
        for (uint32_t n = s.u32(), i = 0; i < n && s.ok; ++i) {
            out.touched.clear();
            s.u32(); state = s.u32(); s.s(); s.s(); s.s(); s.h(); s.h(); s.s();   // tipo; herramienta, versión, commit, identidades, calibración
            for (uint32_t m = s.u32(), k = 0; k < m && s.ok; ++k) out.touched.push_back(s.s());
            for (uint32_t m = s.u32(), k = 0; k < m && s.ok; ++k) {
                s.s();
                switch (s.u8()) {
                    case 1: s.u8(); break;
                    case 2: case 3: s.u64(); break;
                    case 4: s.s(); break;
                    case 5: s.take(s.u32()); break;
                    default: s.ok = false;
                }
            }
        }
        if (!s.ok || s.pos != s.size || state != 2) { error = "procedencia mal formada en un HNFv10 en curso"; return false; }
    }
    if (!p.ok || p.pos != p.size) { error = "sección de propiedades mal formada"; return false; }
    return true;
}

} } // helios::hnf10
