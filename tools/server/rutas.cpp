// Rutas de helios_server, el filtro de máquina local y los JSON de error.
#include "servidor.hpp"

#include <cstdio>
#include <mutex>
#include <string>

#include "helios_server_page.hpp"

namespace helios::server {

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\t': o += "\\t";  break;
            case '\r': o += "\\r";  break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    return o;
}

std::string error_json(const std::string& message, const std::string& code) {
    return "{\"error\":{\"message\":\"" + json_escape(message) +
           "\",\"type\":\"invalid_request_error\",\"code\":\"" + json_escape(code) + "\"}}";
}

namespace {

// Con el servidor en la máquina local, una página web ajena abierta en el navegador
// no debe poder hablarle: se rechazan los `Host` y `Origin` que no sean locales.
bool is_local_name(std::string value) {
    if (const size_t scheme = value.find("://"); scheme != std::string::npos) value.erase(0, scheme + 3);
    if (!value.empty() && value[0] == '[') {
        const size_t end = value.find(']');
        value = value.substr(0, end == std::string::npos ? value.size() : end + 1);
    } else if (const size_t colon = value.find(':'); colon != std::string::npos) {
        value.resize(colon);
    }
    return value == "localhost" || value == "127.0.0.1" || value == "[::1]";
}

}  // namespace

void handle(Server& server, const http::Request& request, http::Connection& connection) {
    if (server.loopback) {
        const std::string origin = request.header("origin");
        if (!is_local_name(request.header("host")) || (!origin.empty() && !is_local_name(origin))) {
            connection.respond(403, kJson, error_json("solo se atiende a la máquina local", "forbidden"));
            return;
        }
    }
    if (request.method == "GET" && (request.path == "/" || request.path == "/index.html")) {
        connection.respond(200, "text/html; charset=utf-8",
                           std::string(reinterpret_cast<const char*>(kServerPage), kServerPageSize));
    } else if (request.method == "GET" && request.path == "/v1/models") {
        std::string name;
        {
            std::lock_guard<std::mutex> meta(server.meta);
            name = server.snapshot.model;
        }
        connection.respond(200, kJson, name.empty() ? std::string("{\"object\":\"list\",\"data\":[]}")
                                       : "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(name) +
                                         "\",\"object\":\"model\",\"owned_by\":\"helios\"}]}");
    } else if (request.method == "GET" && (request.path == "/props" || request.path == "/health")) {
        connection.respond(200, kJson, props_json(server));
    } else if (request.method == "GET" && request.path == "/monitor") {
        connection.respond(200, kJson, monitor_json(server));
    } else if (request.method == "GET" && request.path == "/models") {
        connection.respond(200, kJson, models_json(server));
    } else if (request.method == "POST" && request.path == "/models/load") {
        load_request(server, request, connection);
    } else if (request.method == "POST" && request.path == "/v1/chat/completions") {
        chat_completions(server, request, connection);
    } else if (request.method == "POST" && request.path == "/reset") {
        std::lock_guard<std::mutex> lock(server.busy);
        if (server.session) server.session->reset();
        server.held.clear();
        server.dropped.clear();
        {
            std::lock_guard<std::mutex> meta(server.meta);
            server.snapshot.cache_position = 0;
        }
        connection.respond(200, kJson, "{\"ok\":true}");
    } else {
        connection.respond(404, kJson, error_json("ruta desconocida: " + request.path, "not_found"));
    }
}

}  // namespace helios::server
