// Estado de helios_server y las piezas que se reparten sus ficheros.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "inference_session.hpp"
#include "../mini_http.hpp"

namespace helios::server {

namespace http = helios::mini_http;

// Escape de cadenas JSON; a diferencia del de helios_runtime, conserva los \r.
std::string json_escape(const std::string& s);
std::string error_json(const std::string& message, const std::string& code);

const char kJson[] = "application/json; charset=utf-8";

// Lo que el KV ya contiene, tal como lo vería el cliente al reenviarlo.
struct Held {
    std::string role, text;
    uint64_t images_hash = 0;
};

// Lo que cuentan /props y /monitor. Se copia aquí para no tocar la sesión
// mientras genera o mientras se está cambiando de modelo.
struct Snapshot {
    std::string model, architecture;
    uint32_t max_seq_len = 0, cache_position = 0;
    bool vision = false, loading = false;
    uint64_t requests = 0, prompt_tokens = 0, generated_tokens = 0;
    uint32_t last_prefill_tokens = 0, last_generated = 0;
    double last_prefill_ms = 0, last_decode_ms = 0, last_first_token_ms = -1;
};

struct Server {
    std::unique_ptr<InferenceSession> session;
    std::mutex busy;              // una generación (o una carga de modelo) a la vez
    std::mutex meta;              // protege snapshot
    Snapshot snapshot;
    std::atomic<bool> generating{false};
    std::string model_path, models_dir;
    uint32_t ctx = 8192;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::vector<Held> held;       // protegido por busy
    std::vector<Held> dropped;    // turnos antiguos que ya se recortaron de esta conversación
    bool ctx_auto = true;         // el contexto lo elige el motor según la VRAM libre
    uint32_t ctx_cap = 32768;     // tope del contexto automático
    std::string model_name;
    float temperature = -1.0f;   // negativa: la del modelo
    // Las LoRA de --lora y el modelo de arranque, que es el único al que se aplican.
    std::vector<std::string> lora_paths;
    std::string lora_model;
    bool loopback = true;
    std::atomic<uint64_t> served{0};
};

// chat.cpp: POST /v1/chat/completions.
void chat_completions(Server& server, const http::Request& request, http::Connection& connection);

// modelos.cpp: carga de modelos, /props, /monitor, /models y /models/load.
// Carga `path` en una sesión nueva. Quien llama tiene `busy`. La sesión anterior
// se suelta antes: dos modelos a la vez no caben en la VRAM de casi nadie.
bool load_model(Server& server, const std::string& path, std::string* error);
std::string props_json(Server& server);
std::string monitor_json(Server& server);
std::string models_json(Server& server);
void load_request(Server& server, const http::Request& request, http::Connection& connection);

// rutas.cpp: reparte cada petición a su ruta (la página va incluida en el binario).
void handle(Server& server, const http::Request& request, http::Connection& connection);

// ventana.cpp: carpeta del ejecutable y ventana propia tras un doble clic.
std::filesystem::path executable_dir();
void open_window(const std::string& url);

}  // namespace helios::server
