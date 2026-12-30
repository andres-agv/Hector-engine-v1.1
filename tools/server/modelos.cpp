// Carga de modelos y lo que cuentan /props, /monitor y /models.
#include "servidor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../../src/mini_json.hpp"

#include <cuda_runtime.h>
#ifdef _WIN32
#  include <psapi.h>
#else
#  include <unistd.h>
#endif

namespace helios::server {

namespace mj = helios::mini_json;

namespace {

std::string model_label(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string name = path.substr(slash == std::string::npos ? 0 : slash + 1);
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".hnf") == 0) name.resize(name.size() - 4);
    return name;
}

uint64_t process_memory_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) ? counters.WorkingSetSize : 0;
#else
    std::ifstream statm("/proc/self/statm");
    uint64_t total = 0, resident = 0;
    statm >> total >> resident;
    return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
#endif
}

// Los .hnf de la carpeta de modelos, por nombre de fichero.
std::vector<std::pair<std::string, uint64_t>> list_models(const Server& server) {
    std::vector<std::pair<std::string, uint64_t>> models;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(std::filesystem::u8path(server.models_dir), ec), end;
         !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".hnf") continue;
        models.emplace_back(it->path().filename().u8string(), static_cast<uint64_t>(it->file_size(ec)));
    }
    std::sort(models.begin(), models.end());
    return models;
}

}  // namespace

// Carga `path` en una sesión nueva. Quien llama tiene `busy`. La sesión anterior
// se suelta antes: dos modelos a la vez no caben en la VRAM de casi nadie.
bool load_model(Server& server, const std::string& path, std::string* error) {
    {
        std::lock_guard<std::mutex> meta(server.meta);
        server.snapshot.loading = true;
    }
    server.session.reset();
    server.held.clear();
    server.dropped.clear();
    auto session = std::make_unique<InferenceSession>();
    InferenceSession::Config config;
    config.hnf_path = path;
    if (path == server.lora_model) config.lora_paths = server.lora_paths;
    config.max_seq_len = server.ctx;
    config.auto_max_seq_len = server.ctx_auto;
    config.auto_max_seq_cap = server.ctx_auto ? server.ctx_cap : 0;
    config.temperature = server.temperature;
    std::cerr << "[server] cargando " << path << " ..." << std::endl;
    const bool ok = session->load(config, error);
    std::lock_guard<std::mutex> meta(server.meta);
    server.snapshot.loading = false;
    if (!ok) {
        server.snapshot.model.clear();
        server.snapshot.architecture.clear();
        server.snapshot.max_seq_len = server.snapshot.cache_position = 0;
        server.snapshot.vision = false;
        return false;
    }
    const auto& info = session->info();
    server.session = std::move(session);
    server.model_path = path;
    server.model_name = model_label(path);
    server.snapshot.model = server.model_name;
    server.snapshot.architecture = info.architecture;
    server.snapshot.max_seq_len = info.max_seq_len;
    server.snapshot.vision = info.multimodal;
    server.snapshot.cache_position = 0;
    std::cerr << "[server] " << info.architecture << ", contexto " << info.max_seq_len
              << (info.multimodal ? ", con visión" : ", solo texto") << std::endl;
    return true;
}

std::string props_json(Server& server) {
    std::lock_guard<std::mutex> meta(server.meta);
    const Snapshot& s = server.snapshot;
    return "{\"status\":\"" + std::string(s.loading ? "loading" : s.model.empty() ? "no_model" : "ok") +
           "\",\"model\":\"" + json_escape(s.model) + "\",\"architecture\":\"" + json_escape(s.architecture) +
           "\",\"max_seq_len\":" + std::to_string(s.max_seq_len) + ",\"vision\":" + (s.vision ? "true" : "false") +
           ",\"busy\":" + (server.generating.load() ? "true" : "false") +
           ",\"ctx\":" + (server.ctx_auto ? std::string("\"auto\"") : std::to_string(server.ctx)) +
           ",\"cache_position\":" + std::to_string(s.cache_position) + "}";
}

std::string monitor_json(Server& server) {
    std::string gpus;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
    for (int device = 0; device < count; ++device) {
        size_t free_bytes = 0, total_bytes = 0;
        cudaDeviceProp properties{};
        if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) continue;
        const bool named = cudaGetDeviceProperties(&properties, device) == cudaSuccess;
        gpus += std::string(gpus.empty() ? "" : ",") + "{\"index\":" + std::to_string(device) + ",\"name\":\"" +
                json_escape(named ? properties.name : "") + "\",\"memory_used\":" +
                std::to_string(total_bytes - free_bytes) + ",\"memory_total\":" + std::to_string(total_bytes) + "}";
    }
    const double uptime = std::chrono::duration<double>(std::chrono::steady_clock::now() - server.started).count();
    std::lock_guard<std::mutex> meta(server.meta);
    const Snapshot& s = server.snapshot;
    const double tps = s.last_decode_ms > 0 ? s.last_generated * 1000.0 / s.last_decode_ms : 0.0;
    char numbers[512];
    snprintf(numbers, sizeof(numbers),
             "\"uptime_s\":%.0f,\"process_memory\":%llu,\"cache_position\":%u,\"max_seq_len\":%u,"
             "\"requests\":%llu,\"prompt_tokens\":%llu,\"generated_tokens\":%llu,"
             "\"last\":{\"prefill_tokens\":%u,\"prefill_ms\":%.1f,\"generated_tokens\":%u,\"decode_ms\":%.1f,"
             "\"tokens_per_second\":%.2f,\"first_token_ms\":%.1f}",
             uptime, static_cast<unsigned long long>(process_memory_bytes()), s.cache_position, s.max_seq_len,
             static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.prompt_tokens),
             static_cast<unsigned long long>(s.generated_tokens), s.last_prefill_tokens, s.last_prefill_ms,
             s.last_generated, s.last_decode_ms, tps, s.last_first_token_ms);
    return "{\"model\":\"" + json_escape(s.model) + "\",\"busy\":" + (server.generating.load() ? "true" : "false") +
           ",\"loading\":" + (s.loading ? "true" : "false") + ",\"gpus\":[" + gpus + "]," + numbers + "}";
}

std::string models_json(Server& server) {
    std::string current;
    {
        std::lock_guard<std::mutex> meta(server.meta);
        current = server.snapshot.model;
    }
    std::string list;
    for (const auto& [name, bytes] : list_models(server)) {
        list += std::string(list.empty() ? "" : ",") + "{\"name\":\"" + json_escape(name) + "\",\"bytes\":" +
                std::to_string(bytes) + ",\"loaded\":" + (model_label(name) == current ? "true" : "false") + "}";
    }
    return "{\"dir\":\"" + json_escape(server.models_dir) + "\",\"models\":[" + list + "]}";
}

void load_request(Server& server, const http::Request& request, http::Connection& connection) {
    mj::Value doc;
    std::string error;
    if (!mj::Parser::parse(request.body, &doc, &error) || !doc.is_object()) {
        connection.respond(400, kJson, error_json("JSON no válido", "invalid_request"));
        return;
    }
    // `ctx`: "auto" o un número de tokens. Cambiarlo recarga el modelo, porque la
    // memoria del KV se reserva entera al cargar.
    bool ctx_auto = server.ctx_auto;
    uint32_t ctx = server.ctx;
    if (const auto* v = doc.get("ctx")) {
        const double number = v->num(0);
        ctx_auto = number == 0 && v->str() == "auto";
        if (!ctx_auto) {
            if (number < 1024 || number > 1048576) {
                connection.respond(400, kJson, error_json("`ctx` debe ser \"auto\" o un número entre 1024 y 1048576", "invalid_request"));
                return;
            }
            ctx = static_cast<uint32_t>(number);
        }
    }
    // Sin `name` se recarga el modelo actual. Con él, solo ficheros que salen en la
    // lista: el nombre no es una ruta.
    const std::string name = doc.get("name") ? doc.get("name")->str() : "";
    if (!name.empty()) {
        bool known = false;
        for (const auto& model : list_models(server)) known = known || model.first == name;
        if (!known) {
            connection.respond(404, kJson, error_json("ese modelo no está en la carpeta de modelos", "model_not_found"));
            return;
        }
    }
    std::unique_lock<std::mutex> lock(server.busy, std::try_to_lock);
    if (!lock.owns_lock()) {
        connection.respond(409, kJson, error_json("hay una generación en curso", "busy"));
        return;
    }
    const std::string previous = server.model_path;
    const bool previous_auto = server.ctx_auto;
    const uint32_t previous_ctx = server.ctx;
    server.ctx_auto = ctx_auto;
    server.ctx = ctx;
    if (name.empty() && previous.empty()) {      // sin modelo: solo se guarda el ajuste
        connection.respond(200, kJson, props_json(server));
        return;
    }
    const std::string path = name.empty() ? previous
        : (std::filesystem::u8path(server.models_dir) / std::filesystem::u8path(name)).u8string();
    if (load_model(server, path, &error)) {
        connection.respond(200, kJson, props_json(server));
        return;
    }
    server.ctx_auto = previous_auto;
    server.ctx = previous_ctx;
    std::cerr << "[server] no pude cargar " << name << ": " << error << std::endl;
    std::string ignored;
    if (!previous.empty()) load_model(server, previous, &ignored);   // volver a lo que había
    connection.respond(500, kJson, error_json(error, "model_load_failed"));
}

}  // namespace helios::server
