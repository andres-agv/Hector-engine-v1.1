#pragma once

// Herramientas web de helios_server: buscar y leer páginas públicas.
//
// No forman parte del motor. El servidor las ofrece al modelo solo si se arranca
// con `--web` y la petición las pide. Sin dependencias de compilación: la descarga
// la hace el ejecutable `curl` del sistema (Windows 10+ y Linux lo traen).
//
// Lo que se cuida aquí:
//   - Solo http y https, puertos 80 y 443, sin credenciales en la URL.
//   - El nombre se resuelve aquí, se rechaza si alguna dirección es local o
//     privada, y a curl se le fija esa dirección (`resolve`): la página no puede
//     cambiar de IP entre la comprobación y la descarga.
//   - Las redirecciones no las sigue curl: cada salto vuelve a pasar la comprobación.
//   - La URL y la consulta van a curl por un fichero de configuración, nunca por
//     la línea de órdenes: lo que escribe el modelo no llega a un intérprete.
//   - Tamaño y tiempo acotados. El texto devuelto es siempre UTF-8 válido.

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <process.h>
#else
#  include <arpa/inet.h>
#  include <netdb.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace helios {
namespace web_tools {

constexpr size_t kMaxDownload = 5'000'000;
constexpr int kMaxResults = 6;
constexpr int kMaxRedirects = 5;
constexpr char kUserAgent[] = "Mozilla/5.0 (compatible; Helios/1.0; public-web-reader)";

struct Outcome {
    bool ok = false;
    std::string text;      // lo que lee el modelo (o el motivo del fallo)
    std::string title;     // título de la página leída
    std::string url;       // URL final tras redirecciones
    size_t count = 0;      // resultados de la búsqueda o caracteres leídos
};

// ---------------------------------------------------------------------------
// Texto
// ---------------------------------------------------------------------------
inline std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline size_t find_ci(const std::string& hay, const char* needle, size_t from = 0) {
    const size_t n = std::strlen(needle);
    if (n == 0 || hay.size() < n) return std::string::npos;
    for (size_t i = from; i + n <= hay.size(); ++i) {
        size_t k = 0;
        while (k < n && std::tolower(static_cast<unsigned char>(hay[i + k])) == needle[k]) ++k;
        if (k == n) return i;
    }
    return std::string::npos;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp == 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// UTF-8 válido y sin caracteres de control (salvo el salto de línea): lo que no
// lo es se sustituye por U+FFFD. El resultado va a JSON y al tokenizer.
inline std::string valid_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if (c == '\n' || c >= 0x20) { if (c != 0x7F) out += static_cast<char>(c); }
            else if (c == '\t' || c == '\r') out += ' ';
            ++i;
            continue;
        }
        const int extra = (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2
                        : (c >= 0xF0 && c <= 0xF4) ? 3 : -1;
        bool good = extra > 0 && i + static_cast<size_t>(extra) < s.size();
        uint32_t cp = extra == 1 ? (c & 0x1Fu) : extra == 2 ? (c & 0x0Fu) : (c & 0x07u);
        for (int k = 1; good && k <= extra; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            if ((d & 0xC0) != 0x80) good = false;
            cp = (cp << 6) | (d & 0x3Fu);
        }
        if (good && ((extra == 2 && cp < 0x800) || (extra == 3 && cp < 0x10000) || cp > 0x10FFFF ||
                     (cp >= 0xD800 && cp <= 0xDFFF))) good = false;
        if (good) { out.append(s, i, static_cast<size_t>(extra) + 1); i += static_cast<size_t>(extra) + 1; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    return out;
}

inline std::string latin1_to_utf8(const std::string& s) {
    // windows-1252 en el tramo 0x80-0x9F, que es donde difiere de ISO-8859-1.
    static const uint16_t cp1252[32] = {
        0x20AC, 0xFFFD, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
        0x2039, 0x0152, 0xFFFD, 0x017D, 0xFFFD, 0xFFFD, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
        0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0xFFFD, 0x017E, 0x0178};
    std::string out;
    out.reserve(s.size() + s.size() / 8);
    for (unsigned char c : s) {
        if (c < 0x80) out += static_cast<char>(c);
        else append_utf8(out, c < 0xA0 ? cp1252[c - 0x80] : c);
    }
    return out;
}

inline std::string decode_entities(const std::string& s) {
    static const struct { const char* name; uint32_t cp; } named[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", ' '},
        {"aacute", 0xE1}, {"eacute", 0xE9}, {"iacute", 0xED}, {"oacute", 0xF3}, {"uacute", 0xFA},
        {"Aacute", 0xC1}, {"Eacute", 0xC9}, {"Iacute", 0xCD}, {"Oacute", 0xD3}, {"Uacute", 0xDA},
        {"ntilde", 0xF1}, {"Ntilde", 0xD1}, {"uuml", 0xFC}, {"Uuml", 0xDC}, {"ccedil", 0xE7},
        {"iquest", 0xBF}, {"iexcl", 0xA1}, {"laquo", 0xAB}, {"raquo", 0xBB}, {"copy", 0xA9},
        {"reg", 0xAE}, {"deg", 0xB0}, {"euro", 0x20AC}, {"pound", 0xA3}, {"middot", 0xB7},
        {"mdash", 0x2014}, {"ndash", 0x2013}, {"hellip", 0x2026}, {"bull", 0x2022},
        {"lsquo", 0x2018}, {"rsquo", 0x2019}, {"ldquo", 0x201C}, {"rdquo", 0x201D},
        {"times", 0xD7}, {"trade", 0x2122}};
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] != '&') { out += s[i++]; continue; }
        const size_t semi = s.find(';', i + 1);
        if (semi == std::string::npos || semi - i > 10) { out += s[i++]; continue; }
        const std::string name = s.substr(i + 1, semi - i - 1);
        bool done = false;
        if (name.size() > 1 && name[0] == '#') {
            const bool hex = name[1] == 'x' || name[1] == 'X';
            char* end = nullptr;
            const unsigned long cp = std::strtoul(name.c_str() + (hex ? 2 : 1), &end, hex ? 16 : 10);
            if (end && *end == '\0' && end != name.c_str() + (hex ? 2 : 1)) {
                append_utf8(out, static_cast<uint32_t>(cp));
                done = true;
            }
        } else {
            for (const auto& entry : named) {
                if (name == entry.name) { append_utf8(out, entry.cp); done = true; break; }
            }
        }
        if (done) i = semi + 1;
        else out += s[i++];
    }
    return out;
}

// Un espacio entre palabras, líneas recortadas y como mucho una línea en blanco.
inline std::string tidy(const std::string& s) {
    std::string out, line;
    int blank = 2;   // sin líneas en blanco al principio
    const auto flush = [&]() {
        while (!line.empty() && line.back() == ' ') line.pop_back();
        if (line.empty()) {
            if (blank == 0) out += '\n';
            if (blank < 2) ++blank;
        } else {
            out += line;
            out += '\n';
            blank = 0;
        }
        line.clear();
    };
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0xA0) { c = ' '; ++i; }
        if (c == '\n') { flush(); continue; }
        if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') {
            if (!line.empty() && line.back() != ' ') line += ' ';
            continue;
        }
        line += static_cast<char>(c);
    }
    flush();
    while (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

// Fin de la etiqueta que empieza en `at` ('<'): el '>' que no está entre comillas.
inline size_t tag_end(const std::string& html, size_t at) {
    char quote = 0;
    for (size_t i = at + 1; i < html.size(); ++i) {
        const char c = html[i];
        if (quote) { if (c == quote) quote = 0; }
        else if (c == '"' || c == '\'') quote = c;
        else if (c == '>') return i;
    }
    return std::string::npos;
}

// HTML -> texto legible. No es un navegador: quita lo que no es contenido
// (scripts, estilos, menús, pies) y deja saltos de línea en los bloques.
inline std::string html_to_text(const std::string& html) {
    static const char* const skipped[] = {"script", "style", "noscript", "svg", "template", "head",
                                          "nav", "footer", "iframe", "select", "button", "form"};
    static const char* const blocks[] = {"p", "div", "br", "li", "ul", "ol", "tr", "table", "h1", "h2",
                                         "h3", "h4", "h5", "h6", "section", "article", "header", "main",
                                         "aside", "blockquote", "pre", "hr", "dt", "dd", "figcaption",
                                         "title", "td", "th"};
    std::string out;
    out.reserve(html.size() / 4);
    for (size_t i = 0; i < html.size();) {
        if (html[i] != '<') { out += html[i++]; continue; }
        if (html.compare(i, 4, "<!--") == 0) {
            const size_t end = html.find("-->", i + 4);
            i = end == std::string::npos ? html.size() : end + 3;
            continue;
        }
        size_t n = i + 1;
        const bool closing = n < html.size() && html[n] == '/';
        if (closing) ++n;
        std::string name;
        while (n < html.size() && std::isalnum(static_cast<unsigned char>(html[n])))
            name += static_cast<char>(std::tolower(static_cast<unsigned char>(html[n++])));
        if (name.empty() && !(n < html.size() && (html[n] == '!' || html[n] == '?'))) {
            out += html[i++];   // un '<' suelto es texto
            continue;
        }
        size_t end = tag_end(html, i);
        if (end == std::string::npos) break;
        bool skip = false;
        if (!closing) for (const char* tag : skipped) if (name == tag) { skip = true; break; }
        if (skip) {
            const std::string close = "</" + name;
            const size_t at = find_ci(html, close.c_str(), end + 1);
            if (at == std::string::npos) break;
            end = html.find('>', at);
            if (end == std::string::npos) break;
            out += '\n';
        } else {
            bool block = false;
            for (const char* tag : blocks) if (name == tag) { block = true; break; }
            if (block) out += (name == "td" || name == "th") ? ' ' : '\n';
        }
        i = end + 1;
    }
    return tidy(valid_utf8(decode_entities(out)));
}

inline std::string html_title(const std::string& html) {
    const size_t open = find_ci(html, "<title");
    if (open == std::string::npos) return "";
    const size_t start = html.find('>', open);
    const size_t close = start == std::string::npos ? start : find_ci(html, "</title", start);
    if (close == std::string::npos) return "";
    std::string title = tidy(valid_utf8(decode_entities(html.substr(start + 1, close - start - 1))));
    for (char& c : title) if (c == '\n') c = ' ';
    return title.substr(0, 200);
}

// Corta por caracteres completos y avisa de que hay más.
inline std::string clipped(const std::string& text, size_t max_chars, bool* cut = nullptr) {
    if (cut) *cut = text.size() > max_chars;
    if (text.size() <= max_chars) return text;
    size_t end = max_chars;
    while (end > 0 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
    return text.substr(0, end);
}

// ---------------------------------------------------------------------------
// URL
// ---------------------------------------------------------------------------
struct Url {
    bool https = true;
    std::string host;
    int port = 443;
    std::string rest;   // desde la primera '/', con consulta; sin fragmento
    std::string text() const {
        const bool standard = port == (https ? 443 : 80);
        return std::string(https ? "https://" : "http://") + host +
               (standard ? "" : ":" + std::to_string(port)) + rest;
    }
};

inline std::string percent_decode(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            out += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else if (s[i] == '+') {
            out += ' ';
        } else {
            out += s[i];
        }
    }
    return out;
}

inline bool parse_url(std::string raw, Url* url, std::string* error) {
    while (!raw.empty() && std::isspace(static_cast<unsigned char>(raw.back()))) raw.pop_back();
    size_t skip = 0;
    while (skip < raw.size() && std::isspace(static_cast<unsigned char>(raw[skip]))) ++skip;
    raw.erase(0, skip);
    const std::string head = lower(raw.substr(0, 8));
    size_t at;
    if (head.compare(0, 8, "https://") == 0) { url->https = true; at = 8; }
    else if (head.compare(0, 7, "http://") == 0) { url->https = false; at = 7; }
    else { *error = "only public http and https URLs can be read"; return false; }
    const size_t end = raw.find_first_of("/?#", at);
    std::string authority = raw.substr(at, end == std::string::npos ? std::string::npos : end - at);
    std::string rest = end == std::string::npos ? "/" : raw.substr(end);
    if (rest[0] != '/') rest = "/" + rest;
    if (const size_t hash = rest.find('#'); hash != std::string::npos) rest.resize(hash);
    if (authority.find('@') != std::string::npos) { *error = "URLs with credentials are not accepted"; return false; }
    url->port = url->https ? 443 : 80;
    if (const size_t colon = authority.find(':'); colon != std::string::npos) {
        const std::string port = authority.substr(colon + 1);
        if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos) {
            *error = "invalid port";
            return false;
        }
        url->port = std::atoi(port.c_str());
        authority.resize(colon);
    }
    if (url->port != 80 && url->port != 443) { *error = "only ports 80 and 443 are allowed"; return false; }
    url->host = lower(authority);
    if (url->host.empty() || url->host.size() > 253 ||
        url->host.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789.-") != std::string::npos ||
        url->host.front() == '.' || url->host.front() == '-') {
        *error = "invalid host name";
        return false;
    }
    // Lo que no es ASCII imprimible se codifica; comillas y barras invertidas no
    // llegan nunca al fichero de configuración de curl.
    url->rest.clear();
    for (unsigned char c : rest) {
        if (c <= 0x20 || c >= 0x7F || c == '"' || c == '\\' || c == '<' || c == '>' || c == '`' ||
            c == '{' || c == '}' || c == '|' || c == '^') {
            char buffer[4];
            snprintf(buffer, sizeof(buffer), "%%%02X", c);
            url->rest += buffer;
        } else {
            url->rest += static_cast<char>(c);
        }
    }
    if (url->rest.size() > 2000) { *error = "URL too long"; return false; }
    return true;
}

inline bool public_v4(uint32_t a) {   // en orden de host
    const uint32_t b0 = a >> 24, b1 = (a >> 16) & 0xFF, b2 = (a >> 8) & 0xFF;
    if (b0 == 0 || b0 == 10 || b0 == 127 || b0 >= 224) return false;
    if (b0 == 100 && b1 >= 64 && b1 <= 127) return false;       // CGNAT
    if (b0 == 169 && b1 == 254) return false;                   // enlace local
    if (b0 == 172 && b1 >= 16 && b1 <= 31) return false;
    if (b0 == 192 && b1 == 168) return false;
    if (b0 == 192 && b1 == 0 && (b2 == 0 || b2 == 2)) return false;
    if (b0 == 198 && (b1 == 18 || b1 == 19)) return false;
    if (b0 == 198 && b1 == 51 && b2 == 100) return false;
    if (b0 == 203 && b1 == 0 && b2 == 113) return false;
    return true;
}

inline bool public_v6(const unsigned char* a) {
    bool zeros10 = true;
    for (int i = 0; i < 10; ++i) if (a[i]) zeros10 = false;
    const uint32_t tail = (uint32_t(a[12]) << 24) | (uint32_t(a[13]) << 16) | (uint32_t(a[14]) << 8) | a[15];
    if (zeros10 && a[10] == 0xFF && a[11] == 0xFF) return public_v4(tail);       // ::ffff:a.b.c.d
    if (zeros10 && a[10] == 0 && a[11] == 0) return false;                        // ::, ::1 y compatibles
    if (a[0] == 0x00 && a[1] == 0x64 && a[2] == 0xFF && a[3] == 0x9B) return public_v4(tail);   // NAT64
    if ((a[0] & 0xFE) == 0xFC) return false;                                      // fc00::/7
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0x80) return false;                      // fe80::/10
    if (a[0] == 0xFF) return false;                                               // multidifusión
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x0D && a[3] == 0xB8) return false;   // documentación
    return (a[0] & 0xE0) == 0x20;                                                 // 2000::/3: lo global
}

// Resuelve el nombre y exige que TODAS sus direcciones sean públicas. Devuelve
// la primera (IPv4 si la hay) lista para la opción `resolve` de curl.
inline bool resolve_public(const Url& url, std::string* address, std::string* error) {
    addrinfo hints{};
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* list = nullptr;
    if (getaddrinfo(url.host.c_str(), nullptr, &hints, &list) != 0 || !list) {
        *error = "could not resolve the host name " + url.host;
        return false;
    }
    std::string v4, v6;
    bool all_public = true, any = false;
    for (const addrinfo* it = list; it; it = it->ai_next) {
        char text[INET6_ADDRSTRLEN] = {0};
        if (it->ai_family == AF_INET) {
            const auto* in = reinterpret_cast<const sockaddr_in*>(it->ai_addr);
            any = true;
            if (!public_v4(ntohl(in->sin_addr.s_addr))) all_public = false;
            if (v4.empty() && inet_ntop(AF_INET, &in->sin_addr, text, sizeof(text))) v4 = text;
        } else if (it->ai_family == AF_INET6) {
            const auto* in6 = reinterpret_cast<const sockaddr_in6*>(it->ai_addr);
            any = true;
            if (!public_v6(reinterpret_cast<const unsigned char*>(&in6->sin6_addr))) all_public = false;
            if (v6.empty() && inet_ntop(AF_INET6, &in6->sin6_addr, text, sizeof(text)))
                v6 = "[" + std::string(text) + "]";
        }
    }
    freeaddrinfo(list);
    if (!any) { *error = "the host name has no usable address"; return false; }
    if (!all_public) { *error = "localhost and private networks cannot be reached"; return false; }
    *address = !v4.empty() ? v4 : v6;
    return true;
}

// ---------------------------------------------------------------------------
// Descarga con curl
// ---------------------------------------------------------------------------
inline std::string run_command(const std::string& command, int* exit_code) {
#ifdef _WIN32
    FILE* pipe = _popen(command.c_str(), "rb");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    std::string out;
    if (!pipe) { *exit_code = -1; return out; }
    char buffer[4096];
    size_t got;
    while ((got = fread(buffer, 1, sizeof(buffer), pipe)) > 0 && out.size() < 65536) out.append(buffer, got);
#ifdef _WIN32
    *exit_code = _pclose(pipe);
#else
    const int status = pclose(pipe);
    *exit_code = status >= 256 ? status >> 8 : status;
#endif
    return out;
}

inline bool curl_available() {
    int code = -1;
#ifdef _WIN32
    const std::string out = run_command("curl --version 2>NUL", &code);
#else
    const std::string out = run_command("curl --version 2>/dev/null", &code);
#endif
    return code == 0 && out.compare(0, 4, "curl") == 0;
}

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const char* suffix) {
        static std::atomic<uint64_t> counter{0};
#ifdef _WIN32
        const long pid = _getpid();
#else
        const long pid = static_cast<long>(getpid());
#endif
        std::error_code ec;
        path = std::filesystem::temp_directory_path(ec) /
               ("helios-web-" + std::to_string(pid) + "-" + std::to_string(++counter) + suffix);
    }
    ~TempFile() { std::error_code ec; std::filesystem::remove(path, ec); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

// Cadena entre comillas del fichero de configuración de curl.
inline std::string curl_quoted(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') { out += '\\'; out += static_cast<char>(c); }
        else if (c < 0x20 || c == 0x7F) out += ' ';
        else out += static_cast<char>(c);
    }
    return out + "\"";
}

struct Fetched {
    long status = 0;
    std::string content_type, body, url;
    bool cut = false;
};

// `form_field` no vacío convierte la petición en un POST de formulario ("q=texto").
inline bool fetch(const std::string& start, const std::string& form_field, Fetched* fetched, std::string* error) {
    std::string current = start;
    for (int hop = 0; hop <= kMaxRedirects; ++hop) {
        Url url;
        std::string address;
        if (!parse_url(current, &url, error) || !resolve_public(url, &address, error)) return false;
        TempFile config(".cfg"), body(".body");
        {
            std::ofstream out(config.path, std::ios::binary);
            out << "globoff\nsilent\n"
                << "url = " << curl_quoted(url.text()) << "\n"
                << "output = " << curl_quoted(body.path.string()) << "\n"
                << "resolve = " << curl_quoted(url.host + ":" + std::to_string(url.port) + ":" + address) << "\n"
                << "proto = \"=http,https\"\n"
                << "max-redirs = 0\nconnect-timeout = 8\nmax-time = 20\n"
                << "max-filesize = " << kMaxDownload << "\n"
                << "user-agent = " << curl_quoted(kUserAgent) << "\n"
                << "header = \"Accept: text/html,text/plain,application/json;q=0.9,*/*;q=0.5\"\n"
                << "write-out = \"%{http_code}\\n%{content_type}\\n%{redirect_url}\\n\"\n";
            if (!form_field.empty()) out << "data-urlencode = " << curl_quoted(form_field) << "\n";
            if (!out) { *error = "could not write the temporary request file"; return false; }
        }
        int code = -1;
        const std::string report = run_command("curl -q --config \"" + config.path.string() + "\"", &code);
        if (code != 0 && code != 63) {
            *error = code == 6 ? "could not resolve the host name"
                   : code == 7 ? "could not connect to the site"
                   : code == 28 ? "the site took too long to answer"
                   : (code == 35 || code == 60) ? "the secure connection to the site failed"
                   : (code == 127 || code == 9009) && report.empty() ? "curl is not available on this system"
                   : "download failed (curl exit " + std::to_string(code) + ")";
            return false;
        }
        if (code == 63) { *error = "the page is too large to read"; return false; }
        std::vector<std::string> lines;
        for (size_t a = 0; a <= report.size();) {
            size_t b = report.find('\n', a);
            if (b == std::string::npos) b = report.size();
            std::string line = report.substr(a, b - a);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            lines.push_back(line);
            a = b + 1;
        }
        lines.resize(3);
        fetched->status = std::atol(lines[0].c_str());
        fetched->content_type = lower(lines[1]);
        fetched->url = url.text();
        if (fetched->status >= 300 && fetched->status < 400 && !lines[2].empty() && form_field.empty()) {
            current = lines[2];
            continue;
        }
        if (fetched->status < 200 || fetched->status >= 300) {
            *error = fetched->status == 401 || fetched->status == 403 || fetched->status == 429
                ? "the site refuses automated reading (HTTP " + std::to_string(fetched->status) +
                  "); retrying will not change that"
                : "the site answered HTTP " + std::to_string(fetched->status);
            return false;
        }
        std::ifstream in(body.path, std::ios::binary);
        fetched->body.resize(kMaxDownload + 1);
        in.read(&fetched->body[0], static_cast<std::streamsize>(fetched->body.size()));
        fetched->body.resize(static_cast<size_t>(in.gcount()));
        fetched->cut = fetched->body.size() > kMaxDownload;
        if (fetched->cut) fetched->body.resize(kMaxDownload);
        return true;
    }
    *error = "too many redirects";
    return false;
}

// Cuerpo descargado -> UTF-8, según el charset que declare la respuesta o el HTML.
inline std::string body_utf8(const Fetched& fetched) {
    std::string charset;
    if (const size_t at = fetched.content_type.find("charset="); at != std::string::npos)
        charset = fetched.content_type.substr(at + 8);
    if (charset.empty()) {
        const std::string head = lower(fetched.body.substr(0, 2048));
        if (const size_t at = head.find("charset="); at != std::string::npos) charset = head.substr(at + 8, 24);
    }
    while (!charset.empty() && (charset[0] == '"' || charset[0] == '\'' || charset[0] == ' ')) charset.erase(0, 1);
    const bool latin = charset.compare(0, 10, "iso-8859-1") == 0 || charset.compare(0, 12, "windows-1252") == 0 ||
                       charset.compare(0, 6, "latin1") == 0 || charset.compare(0, 11, "iso-8859-15") == 0;
    return valid_utf8(latin ? latin1_to_utf8(fetched.body) : fetched.body);
}

// ---------------------------------------------------------------------------
// Las dos herramientas
// ---------------------------------------------------------------------------
inline Outcome read(const std::string& address, size_t max_chars) {
    Outcome outcome;
    Fetched fetched;
    if (!fetch(address, "", &fetched, &outcome.text)) return outcome;
    const std::string& type = fetched.content_type;
    const bool html = type.find("html") != std::string::npos ||
                      (type.empty() && find_ci(fetched.body.substr(0, 1024), "<html") != std::string::npos);
    const bool plain = type.compare(0, 5, "text/") == 0 || type.find("json") != std::string::npos ||
                       type.find("xml") != std::string::npos || type.empty();
    if (!html && !plain) {
        outcome.text = "this address is not a readable page (content type: " + type.substr(0, 60) + ")";
        return outcome;
    }
    const std::string source = body_utf8(fetched);
    std::string text = html ? html_to_text(source) : tidy(source);
    outcome.title = html ? html_title(source) : "";
    outcome.url = fetched.url;
    if (text.size() < 200 && html &&
        (find_ci(text, "captcha") != std::string::npos || find_ci(text, "just a moment") != std::string::npos ||
         find_ci(text, "access denied") != std::string::npos || find_ci(text, "enable javascript") != std::string::npos)) {
        outcome.text = "the site shows a verification or JavaScript wall instead of its content; "
                       "retrying will not change that";
        return outcome;
    }
    if (text.empty()) { outcome.text = "the page has no readable text"; return outcome; }
    bool cut = false;
    text = clipped(text, max_chars, &cut);
    outcome.count = text.size();
    outcome.text = "URL: " + fetched.url + "\n" + (outcome.title.empty() ? "" : "Title: " + outcome.title + "\n") +
                   "\n" + text + ((cut || fetched.cut) ? "\n[...the page continues; text cut here]" : "");
    outcome.ok = true;
    return outcome;
}

inline std::string attribute(const std::string& tag, const char* name) {
    const std::string key = std::string(name) + "=";
    size_t at = find_ci(tag, key.c_str());
    if (at == std::string::npos) return "";
    at += key.size();
    if (at >= tag.size()) return "";
    const char quote = tag[at];
    if (quote != '"' && quote != '\'') return "";
    const size_t end = tag.find(quote, at + 1);
    return end == std::string::npos ? "" : decode_entities(tag.substr(at + 1, end - at - 1));
}

struct SearchItem { std::string title, url, snippet; };

// Resultados de la página HTML de DuckDuckGo. Sus enlaces pasan por un
// redirector propio (`uddg=`); los anuncios apuntan a duckduckgo.com y se quitan.
inline std::vector<SearchItem> parse_search(const std::string& html) {
    std::vector<SearchItem> items;
    for (size_t at = 0; (at = find_ci(html, "<a ", at)) != std::string::npos;) {
        const size_t end = tag_end(html, at);
        if (end == std::string::npos) break;
        const std::string tag = html.substr(at, end - at + 1);
        const size_t close = find_ci(html, "</a>", end);
        if (close == std::string::npos) break;
        const bool title = tag.find("result__a") != std::string::npos;
        const bool snippet = tag.find("result__snippet") != std::string::npos;
        if (title || snippet) {
            std::string inner = html_to_text(html.substr(end + 1, close - end - 1));
            for (char& c : inner) if (c == '\n') c = ' ';
            if (title) {
                std::string target = attribute(tag, "href");
                if (target.compare(0, 2, "//") == 0) target = "https:" + target;
                if (target.find("duckduckgo.com/l/") != std::string::npos) {
                    const size_t param = target.find("uddg=");
                    if (param != std::string::npos) {
                        const size_t amp = target.find('&', param);
                        target = percent_decode(target.substr(param + 5, amp == std::string::npos ? amp : amp - param - 5));
                    }
                }
                items.push_back({inner, target, ""});
            } else if (!items.empty() && items.back().snippet.empty()) {
                items.back().snippet = inner;
            }
            at = close + 4;
        } else {
            at = end + 1;
        }
    }
    std::vector<SearchItem> kept;
    for (auto& item : items) {
        Url url;
        std::string ignored;
        if (item.title.empty() || !parse_url(item.url, &url, &ignored)) continue;
        if (url.host == "duckduckgo.com" || (url.host.size() > 15 &&
            url.host.compare(url.host.size() - 15, 15, ".duckduckgo.com") == 0)) continue;
        item.url = url.text();
        kept.push_back(std::move(item));
    }
    return kept;
}

inline Outcome search(std::string query, size_t max_chars, const std::string& today) {
    Outcome outcome;
    for (char& c : query) if (static_cast<unsigned char>(c) < 0x20) c = ' ';
    query = tidy(valid_utf8(query));
    if (query.empty()) { outcome.text = "empty search query"; return outcome; }
    if (query.size() > 300) query = clipped(query, 300);
    Fetched fetched;
    if (!fetch("https://html.duckduckgo.com/html/", "q=" + query, &fetched, &outcome.text)) {
        outcome.text = "the search engine did not answer: " + outcome.text;
        return outcome;
    }
    const std::vector<SearchItem> items = parse_search(body_utf8(fetched));
    if (items.empty()) {
        outcome.text = "the search engine returned no readable results (it may be limiting automated queries)";
        return outcome;
    }
    std::string text = "Search results for \"" + query + "\" (today is " + today + "):\n";
    for (const SearchItem& item : items) {
        if (outcome.count >= static_cast<size_t>(kMaxResults)) break;
        const std::string entry = std::to_string(outcome.count + 1) + ". " + clipped(item.title, 160) + "\n   " +
                                  item.url + "\n" +
                                  (item.snippet.empty() ? "" : "   " + clipped(item.snippet, 320) + "\n");
        if (text.size() + entry.size() + 200 > max_chars && outcome.count > 0) break;
        text += entry;
        ++outcome.count;
    }
    text += "These are search snippets, not confirmed facts. Use web_read on a result to read the page.";
    outcome.text = clipped(text, max_chars);
    outcome.ok = true;
    return outcome;
}

}  // namespace web_tools
}  // namespace helios
