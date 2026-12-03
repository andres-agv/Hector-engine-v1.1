// Servidor HTTP/1.1 mínimo para helios_server: sockets del sistema, un hilo por
// conexión y `Connection: close` siempre. Sin TLS, sin keep-alive, sin chunked de
// entrada. Está pensado para escuchar en la máquina local, no en Internet.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace helios {
namespace mini_http {

#ifdef _WIN32
using Socket = SOCKET;
constexpr Socket kNoSocket = INVALID_SOCKET;
inline void close_socket(Socket s) { closesocket(s); }
constexpr int kSendFlags = 0;
#else
using Socket = int;
constexpr Socket kNoSocket = -1;
inline void close_socket(Socket s) { ::close(s); }
#  ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#  else
constexpr int kSendFlags = 0;
#  endif
#endif

struct Request {
    std::string method, path, body;
    std::map<std::string, std::string> headers;   // nombres en minúsculas
    std::string header(const std::string& name) const {
        const auto it = headers.find(name);
        return it == headers.end() ? std::string() : it->second;
    }
};

inline const char* status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

class Connection {
public:
    explicit Connection(Socket s) : socket_(s) {}

    // El cliente cerró o la escritura falló: quien genera debe dejar de hacerlo.
    bool alive() const { return alive_; }

    bool write(const char* data, size_t size) {
        while (alive_ && size > 0) {
            const int chunk = static_cast<int>(size > (1u << 20) ? (1u << 20) : size);
            const auto sent = ::send(socket_, data, chunk, kSendFlags);
            if (sent <= 0) { alive_ = false; break; }
            data += sent;
            size -= static_cast<size_t>(sent);
        }
        return alive_;
    }
    bool write(const std::string& text) { return write(text.data(), text.size()); }

    // Respuesta completa.
    bool respond(int status, const std::string& content_type, const std::string& body) {
        std::string head = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) +
            "\r\nContent-Type: " + content_type +
            "\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n";
        return write(head) && write(body);
    }

    // Respuesta sin longitud: el cuerpo acaba cuando se cierra la conexión (SSE).
    bool begin_stream(const std::string& content_type) {
        return write("HTTP/1.1 200 OK\r\nContent-Type: " + content_type +
                     "\r\nCache-Control: no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n");
    }

private:
    Socket socket_;
    bool alive_ = true;
};

using Handler = std::function<void(const Request&, Connection&)>;

namespace detail {

constexpr size_t kMaxHeaderBytes = 64 * 1024;
constexpr size_t kMaxBodyBytes = 256u * 1024 * 1024;

inline std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

inline std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

// 0 = petición leída; si no, el código HTTP con el que rechazarla (-1: cerrar sin más).
inline int read_request(Socket s, Request* request) {
    std::string buffer;
    size_t header_end = std::string::npos;
    char chunk[16384];
    while (header_end == std::string::npos) {
        const auto got = ::recv(s, chunk, sizeof(chunk), 0);
        if (got <= 0) return -1;
        buffer.append(chunk, static_cast<size_t>(got));
        header_end = buffer.find("\r\n\r\n");
        if (header_end == std::string::npos && buffer.size() > kMaxHeaderBytes) return 413;
    }
    const std::string head = buffer.substr(0, header_end);
    size_t line_end = head.find("\r\n");
    const std::string first = head.substr(0, line_end);
    const size_t sp1 = first.find(' ');
    const size_t sp2 = sp1 == std::string::npos ? sp1 : first.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return 400;
    request->method = first.substr(0, sp1);
    request->path = first.substr(sp1 + 1, sp2 - sp1 - 1);
    if (const size_t query = request->path.find('?'); query != std::string::npos)
        request->path.resize(query);
    while (line_end != std::string::npos) {
        const size_t start = line_end + 2;
        line_end = head.find("\r\n", start);
        const std::string line = head.substr(start, line_end == std::string::npos ? std::string::npos
                                                                                  : line_end - start);
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        request->headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }
    if (!request->header("transfer-encoding").empty()) return 400;   // sin chunked de entrada
    size_t length = 0;
    if (const std::string value = request->header("content-length"); !value.empty()) {
        for (char c : value) {
            if (c < '0' || c > '9' || length > kMaxBodyBytes) return 400;
            length = length * 10 + static_cast<size_t>(c - '0');
        }
    }
    if (length > kMaxBodyBytes) return 413;
    request->body = buffer.substr(header_end + 4);
    if (request->body.size() > length) request->body.resize(length);
    request->body.reserve(length);
    while (request->body.size() < length) {
        const auto got = ::recv(s, chunk, sizeof(chunk), 0);
        if (got <= 0) return -1;
        request->body.append(chunk, static_cast<size_t>(got));
    }
    if (request->body.size() > length) request->body.resize(length);
    return 0;
}

inline void serve_connection(Socket s, const Handler& handler) {
    Request request;
    Connection connection(s);
    const int rejected = read_request(s, &request);
    if (rejected == 0) {
        try {
            handler(request, connection);
        } catch (const std::exception& e) {
            connection.respond(500, "text/plain; charset=utf-8", e.what());
        }
    } else if (rejected > 0) {
        connection.respond(rejected, "text/plain; charset=utf-8", status_text(rejected));
    }
#ifdef _WIN32
    shutdown(s, SD_SEND);
#else
    shutdown(s, SHUT_WR);
#endif
    close_socket(s);
}

}  // namespace detail

// Escucha en host:port y no vuelve salvo error. `host` es una IPv4 literal.
inline bool serve(const std::string& host, uint16_t port, const Handler& handler,
                  std::string* error) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { *error = "WSAStartup falló"; return false; }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    const Socket listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listener == kNoSocket) { *error = "no pude crear el socket"; return false; }
#ifndef _WIN32
    // En Windows SO_REUSEADDR dejaría que otro proceso robase el puerto.
    const int yes = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        *error = "dirección no válida: " + host;
        close_socket(listener);
        return false;
    }
    if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(listener, 16) != 0) {
        *error = "no pude escuchar en " + host + ":" + std::to_string(port) + " (¿puerto ocupado?)";
        close_socket(listener);
        return false;
    }
    for (;;) {
        const Socket client = ::accept(listener, nullptr, nullptr);
        if (client == kNoSocket) continue;
        const int nodelay = 1;
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        std::thread(detail::serve_connection, client, std::cref(handler)).detach();
    }
}

}  // namespace mini_http
}  // namespace helios
