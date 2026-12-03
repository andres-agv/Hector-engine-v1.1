// helios_server de extremo a extremo: arranca el ejecutable de verdad, sin
// modelo, y le habla por HTTP como lo haría la página.
//
// Cubre lo que no se ve en las pruebas del motor: arranque sin modelo, carga y
// recarga desde la API, el ajuste de contexto, la reutilización del prefijo
// entre turnos, el streaming y el recorte cuando la conversación no cabe.
//
//   test_server_e2e <helios_server> <modelo.hnf>
//
// Devuelve 77 (prueba saltada) si el HNF no está en este equipo.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using Socket = SOCKET;
const Socket kNoSocket = INVALID_SOCKET;
void close_socket(Socket s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
using Socket = int;
const Socket kNoSocket = -1;
void close_socket(Socket s) { ::close(s); }
#endif

#include "../tools/mini_json.hpp"

namespace mj = helios::mini_json;
namespace fs = std::filesystem;

namespace {

int fallos = 0;

void check(bool ok, const char* nombre, const std::string& detalle = {}) {
    std::printf("  %-62s %s%s\n", nombre, ok ? "OK" : "MAL",
                (ok || detalle.empty()) ? "" : ("  <- " + detalle).c_str());
    std::fflush(stdout);
    if (!ok) fallos++;
}

// ---------------------------------------------------------------- proceso hijo

struct Child {
#ifdef _WIN32
    HANDLE process = nullptr;
#else
    pid_t pid = -1;
#endif
};

// Arranca el servidor con su salida en `log`. Los argumentos no llevan comillas.
bool start(const std::string& exe, const std::vector<std::string>& args, const std::string& log, Child* child) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE out = CreateFileA(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                             CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) return false;
    std::string line = "\"" + exe + "\"";
    for (const auto& a : args) line += " \"" + a + "\"";
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = out;
    si.hStdError = out;
    si.hStdInput = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi{};
    const BOOL ok = CreateProcessA(nullptr, line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                   nullptr, nullptr, &si, &pi);
    CloseHandle(out);
    if (!ok) return false;
    CloseHandle(pi.hThread);
    child->process = pi.hProcess;
    return true;
#else
    const pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        const int out = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out >= 0) { dup2(out, 1); dup2(out, 2); }
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(exe.c_str()));
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        execv(exe.c_str(), argv.data());
        _exit(127);
    }
    child->pid = pid;
    return true;
#endif
}

bool alive(const Child& child) {
#ifdef _WIN32
    return child.process && WaitForSingleObject(child.process, 0) == WAIT_TIMEOUT;
#else
    return child.pid > 0 && waitpid(child.pid, nullptr, WNOHANG) == 0;
#endif
}

void stop(Child* child) {
#ifdef _WIN32
    if (!child->process) return;
    TerminateProcess(child->process, 0);
    WaitForSingleObject(child->process, 10000);
    CloseHandle(child->process);
    child->process = nullptr;
#else
    if (child->pid <= 0) return;
    kill(child->pid, SIGTERM);
    waitpid(child->pid, nullptr, 0);
    child->pid = -1;
#endif
}

// ------------------------------------------------------------------------ HTTP

sockaddr_in loopback(uint16_t port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return address;
}

// Un puerto libre: el sistema lo elige y el servidor lo recibe por `--port`.
uint16_t free_port() {
    const Socket s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kNoSocket) return 0;
    sockaddr_in address = loopback(0);
    socklen_t size = sizeof(address);
    uint16_t port = 0;
    if (::bind(s, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0 &&
        getsockname(s, reinterpret_cast<sockaddr*>(&address), &size) == 0)
        port = ntohs(address.sin_port);
    close_socket(s);
    return port;
}

struct Reply {
    int status = 0;        // 0: no hubo conexión o respuesta
    std::string body;
    mj::Value json;        // el cuerpo, si era JSON
};

uint16_t g_port = 0;

// El servidor cierra la conexión al terminar: se lee hasta el final.
Reply http(const std::string& method, const std::string& path, const std::string& body = {},
           const std::string& host = "localhost") {
    Reply reply;
    const Socket s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kNoSocket) return reply;
#ifdef _WIN32
    const DWORD wait = 600000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&wait), sizeof(wait));
#else
    const timeval wait{600, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait));
#endif
    const sockaddr_in address = loopback(g_port);
    if (::connect(s, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) { close_socket(s); return reply; }
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n";
    if (method == "POST")
        request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    request += "Connection: close\r\n\r\n" + body;
    for (size_t sent = 0; sent < request.size();) {
        const auto n = ::send(s, request.data() + sent, static_cast<int>(request.size() - sent), 0);
        if (n <= 0) { close_socket(s); return reply; }
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buffer[16384];
    for (;;) {
        const auto n = ::recv(s, buffer, sizeof(buffer), 0);
        if (n <= 0) break;
        raw.append(buffer, static_cast<size_t>(n));
    }
    close_socket(s);
    const size_t end = raw.find("\r\n\r\n");
    if (raw.compare(0, 5, "HTTP/") != 0 || end == std::string::npos || raw.size() < 12) return reply;
    reply.status = std::atoi(raw.c_str() + 9);
    reply.body = raw.substr(end + 4);
    std::string ignored;
    mj::Parser::parse(reply.body, &reply.json, &ignored);
    return reply;
}

// Campos anidados: number(reply.json, {"timings", "prefill_tokens"}).
const mj::Value* field(const mj::Value& root, std::initializer_list<const char*> keys) {
    const mj::Value* v = &root;
    for (const char* key : keys) {
        v = v->get(key);
        if (!v) return nullptr;
    }
    return v;
}
double number(const mj::Value& root, std::initializer_list<const char*> keys, double def = -1) {
    const mj::Value* v = field(root, keys);
    return v ? v->num(def) : def;
}
std::string text(const mj::Value& root, std::initializer_list<const char*> keys) {
    const mj::Value* v = field(root, keys);
    return v ? v->str() : std::string();
}
std::string answer_of(const mj::Value& root) {
    const mj::Value* choices = root.get("choices");
    if (!choices || !choices->is_array() || choices->array->empty()) return {};
    return text((*choices->array)[0], {"message", "content"});
}

std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out + "\"";
}

struct Message { std::string role, content; };

std::string chat_body(const std::vector<Message>& messages, int max_tokens, bool stream = false) {
    std::string body = "{\"temperature\":0,\"max_tokens\":" + std::to_string(max_tokens) +
                       (stream ? ",\"stream\":true" : "") + ",\"messages\":[";
    for (size_t i = 0; i < messages.size(); i++)
        body += std::string(i ? "," : "") + "{\"role\":" + quoted(messages[i].role) +
                ",\"content\":" + quoted(messages[i].content) + "}";
    return body + "]}";
}

std::string tail(const std::string& path, size_t bytes = 3000) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream all;
    all << in.rdbuf();
    const std::string s = all.str();
    return s.size() > bytes ? s.substr(s.size() - bytes) : s;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "uso: test_server_e2e <helios_server> <modelo.hnf>\n"); return 2; }
    const std::string exe = argv[1];
    const fs::path hnf = fs::u8path(argv[2]);
    std::error_code ec;
    if (!fs::exists(hnf, ec)) {
        std::printf("SALTADA: no está %s\n", argv[2]);
        return 77;
    }
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    g_port = free_port();
    if (!g_port) { std::fprintf(stderr, "no pude reservar un puerto\n"); return 2; }
    const std::string name = hnf.filename().u8string();
    const std::string log = (fs::temp_directory_path() / ("helios-server-e2e-" + std::to_string(g_port) + ".log")).string();

    Child server;
    if (!start(exe, {"--port", std::to_string(g_port), "--models-dir", hnf.parent_path().u8string(), "--ctx", "4096"},
               log, &server)) {
        std::fprintf(stderr, "no pude arrancar %s\n", exe.c_str());
        return 2;
    }
    // Todo lo que sigue termina con el servidor parado, pase lo que pase.
    struct Guard { Child* c; ~Guard() { stop(c); } } guard{&server};

    bool up = false;
    for (int i = 0; i < 300 && alive(server) && !up; i++) {
        up = http("GET", "/props").status == 200;
        if (!up) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (!up) {
        std::fprintf(stderr, "el servidor no respondió. Su salida:\n%s\n", tail(log).c_str());
        return 1;
    }

    std::printf("Sin modelo\n");
    Reply r = http("GET", "/props");
    check(text(r.json, {"status"}) == "no_model", "/props dice no_model", r.body);
    r = http("GET", "/v1/models");
    check(r.status == 200 && field(r.json, {"data"}) && field(r.json, {"data"})->is_array() &&
          field(r.json, {"data"})->array->empty(), "/v1/models, lista vacía", r.body);
    r = http("POST", "/v1/chat/completions", chat_body({{"user", "hola"}}, 8));
    check(r.status == 503 && text(r.json, {"error", "code"}) == "no_model", "chat sin modelo, 503", r.body);
    r = http("GET", "/");
    check(r.status == 200 && r.body.find("<title>H\xC3\xA9" "ctor</title>") != std::string::npos, "la página se sirve");
    r = http("GET", "/models");
    bool listed = false;
    if (const mj::Value* list = field(r.json, {"models"}); list && list->is_array())
        for (const auto& m : *list->array) listed = listed || (m.get("name") && m.get("name")->str() == name);
    check(r.status == 200 && listed, "/models lista el HNF de la carpeta", r.body);
    r = http("GET", "/monitor");
    check(r.status == 200 && field(r.json, {"gpus"}) && number(r.json, {"process_memory"}) > 0, "/monitor responde", r.body);

    std::printf("Peticiones que se rechazan\n");
    r = http("GET", "/props", {}, "example.com");
    check(r.status == 403, "Host ajeno, 403", r.body);
    r = http("GET", "/no-existe");
    check(r.status == 404, "ruta desconocida, 404", r.body);
    r = http("POST", "/v1/chat/completions", "{esto no es json");
    check(r.status == 400, "JSON roto, 400", r.body);
    r = http("POST", "/models/load", "{\"ctx\":12}");
    check(r.status == 400, "contexto fuera de rango, 400", r.body);
    r = http("POST", "/models/load", "{\"name\":\"../no-esta.hnf\"}");
    check(r.status == 404, "modelo que no está en la carpeta, 404", r.body);

    std::printf("Carga del modelo\n");
    r = http("POST", "/models/load", "{\"name\":" + quoted(name) + "}");
    check(r.status == 200 && text(r.json, {"status"}) == "ok", "carga por nombre", r.body);
    check(number(r.json, {"max_seq_len"}) == 4096 && number(r.json, {"ctx"}) == 4096, "respeta --ctx 4096", r.body);
    if (r.status != 200) {
        std::fprintf(stderr, "sin modelo no se puede seguir. Salida del servidor:\n%s\n", tail(log).c_str());
        return 1;
    }
    r = http("GET", "/v1/models");
    check(field(r.json, {"data"}) && field(r.json, {"data"})->is_array() && field(r.json, {"data"})->array->size() == 1,
          "/v1/models, un modelo", r.body);

    std::printf("Conversación\n");
    std::string largo = "Voy a darte una lista de ciudades inventadas:";
    for (int i = 1; i <= 40; i++) largo += " la ciudad " + std::to_string(i) + " tiene " + std::to_string(i * 3) + " puentes,";
    largo += " y nada mas. Responde solo: anotado.";
    std::vector<Message> chat = {{"user", largo}};
    r = http("POST", "/v1/chat/completions", chat_body(chat, 24));
    const double first_prefill = number(r.json, {"timings", "prefill_tokens"});
    check(r.status == 200 && !answer_of(r.json).empty(), "primer turno con respuesta", r.body);
    check(first_prefill > 150 && number(r.json, {"trimmed_messages"}) == 0, "prefill del turno entero, sin recorte", r.body);
    chat.push_back({"assistant", answer_of(r.json)});
    chat.push_back({"user", "Di solo: vale."});
    r = http("POST", "/v1/chat/completions", chat_body(chat, 24));
    const double second_prefill = number(r.json, {"timings", "prefill_tokens"});
    check(r.status == 200 && !answer_of(r.json).empty(), "segundo turno con respuesta", r.body);
    check(second_prefill > 0 && second_prefill < 100, "el segundo turno reutiliza el contexto anterior",
          "prefill " + std::to_string(second_prefill) + " tras " + std::to_string(first_prefill));

    std::printf("Streaming\n");
    r = http("POST", "/v1/chat/completions", chat_body({{"user", "Cuenta del uno al cinco."}}, 32, true));
    std::string streamed;
    bool done = false, timings = false, broken = false;
    {
        std::istringstream lines(r.body);
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.compare(0, 6, "data: ") != 0) continue;
            const std::string data = line.substr(6);
            if (data == "[DONE]") { done = true; continue; }
            mj::Value event;
            std::string error;
            if (!mj::Parser::parse(data, &event, &error)) { broken = true; continue; }
            if (event.get("timings")) timings = true;
            const mj::Value* choices = event.get("choices");
            if (choices && choices->is_array() && !choices->array->empty())
                streamed += text((*choices->array)[0], {"delta", "content"});
        }
    }
    check(r.status == 200 && !broken && !streamed.empty(), "llegan trozos con texto", r.body.substr(0, 300));
    check(done && timings, "termina con las cifras y [DONE]");

    std::printf("Conversación más larga que el contexto\n");
    std::vector<Message> lleno = {{"system", "Responde siempre en una sola frase corta."}};
    for (int n = 1; n <= 8; n++) {
        std::string dato = "Dato " + std::to_string(n) + ":";
        for (int i = 0; i < 60; i++)
            dato += " la ciudad numero " + std::to_string(n * 100 + i) + " tiene " + std::to_string(n * 7 + i) + " puentes,";
        lleno.push_back({"user", dato});
        lleno.push_back({"assistant", "Anotado el dato " + std::to_string(n) + "."});
    }
    lleno.push_back({"user", "La palabra clave es MANZANA. Repite solo la palabra clave."});
    r = http("POST", "/v1/chat/completions", chat_body(lleno, 32));
    const double trimmed = number(r.json, {"trimmed_messages"});
    const double refill = number(r.json, {"timings", "prefill_tokens"});
    check(r.status == 200 && !answer_of(r.json).empty(), "responde aunque no quepa", r.body.substr(0, 400));
    check(trimmed > 0, "avisa de los mensajes recortados", r.body.substr(0, 400));
    check(number(r.json, {"timings", "cache_position"}) <= 4096 && number(r.json, {"timings", "max_seq_len"}) == 4096,
          "el contexto no pasa de la ventana");
    check(answer_of(r.json).find("MANZANA") != std::string::npos, "conserva el último mensaje", answer_of(r.json));
    // El cliente reenvía la historia entera, con lo ya recortado: no se reprocesa.
    lleno.push_back({"assistant", answer_of(r.json)});
    lleno.push_back({"user", "Repite otra vez solo la palabra clave."});
    r = http("POST", "/v1/chat/completions", chat_body(lleno, 32));
    const double after = number(r.json, {"timings", "prefill_tokens"});
    check(r.status == 200 && !answer_of(r.json).empty(), "sigue respondiendo con la historia completa", r.body.substr(0, 400));
    check(after > 0 && after < 200 && after < refill, "lo recortado no se vuelve a procesar",
          "prefill " + std::to_string(after) + " tras " + std::to_string(refill));

    std::printf("Reinicio y recarga\n");
    r = http("POST", "/reset", "{}");
    check(r.status == 200, "/reset");
    r = http("GET", "/props");
    check(number(r.json, {"cache_position"}) == 0, "tras /reset el contexto está vacío", r.body);
    r = http("POST", "/models/load", "{\"ctx\":8192}");
    check(r.status == 200 && number(r.json, {"max_seq_len"}) == 8192, "recarga con otro contexto", r.body);
    r = http("POST", "/v1/chat/completions", chat_body({{"user", "Di solo: hola."}}, 16));
    check(r.status == 200 && !answer_of(r.json).empty(), "genera tras la recarga", r.body);
    r = http("POST", "/models/load", "{\"ctx\":\"auto\"}");
    check(r.status == 200 && text(r.json, {"ctx"}) == "auto" && number(r.json, {"max_seq_len"}) >= 4096,
          "contexto automático", r.body);

    check(alive(server), "el servidor sigue en pie");
    if (fallos) std::fprintf(stderr, "\nSalida del servidor:\n%s\n", tail(log).c_str());
    stop(&server);
    fs::remove(log, ec);
    std::printf("\n%s: %d fallo(s)\n", fallos ? "FAIL" : "PASS", fallos);
    return fallos ? 1 : 0;
}
