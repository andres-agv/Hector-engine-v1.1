// helios_server — Héctor por HTTP en la máquina local.
//
//   GET  /                      página de chat (texto e imagen), incluida en el binario
//   GET  /v1/models             modelo cargado, formato OpenAI
//   GET  /props                 arquitectura, contexto, visión y posición del KV
//   POST /v1/chat/completions   chat compatible con OpenAI, con o sin `stream`
//   POST /reset                 vacía la conversación que guarda el KV
//   GET  /monitor               memoria de GPU y del proceso, KV y cifras del último turno
//   GET  /models                ficheros .hnf de la carpeta de modelos
//   POST /models/load           carga otro modelo de esa carpeta: {"name":"fichero.hnf"}
//
// Una sola conversación en el KV. La API de OpenAI no tiene estado: el cliente
// reenvía el historial entero en cada petición. El servidor recuerda qué mensajes
// tiene ya el KV y, si la petición los trae como prefijo, solo procesa los nuevos;
// si no coincide, vacía el KV y procesa todo.
//
// Imágenes: el motor recibe píxeles RGB8. Se aceptan como `image_url` con una
// URL `data:`: PNG o JPEG en base64 (lo que envían los clientes de OpenAI), que
// se decodifican aquí con stb_image, o píxeles ya decodificados como
// `data:image/x-rgb8;width=W;height=H;base64,...`, que es lo que envía la página.
// No se descargan imágenes de URLs http. Una imagen por turno, en el último mensaje.
//
// Las piezas están en tools/server/: chat (completions), modelos (carga, /props,
// /monitor, /models), rutas, imágenes y ventana.

#include "inference_session.hpp"
#include "platform.hpp"

#include "mini_http.hpp"
#include "server/servidor.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

using namespace helios::server;

int main(int argc, char** argv) {
    helios::platform::init_stdio();
    std::string model, models_dir, host = "127.0.0.1";
    std::vector<std::string> loras;
    uint32_t ctx = 8192, ctx_max = 32768, port = 8080;
    bool ctx_auto = true;
    float temperature = -1.0f;   // sin --temp, la del modelo
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (arg == "--model") model = next();
        else if (arg == "--ctx") {
            const std::string value = next();
            ctx_auto = value == "auto";
            if (!ctx_auto) ctx = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
        }
        else if (arg == "--ctx-max") ctx_max = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
        else if (arg == "--port") port = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
        else if (arg == "--host") host = next();
        else if (arg == "--temp") temperature = static_cast<float>(std::atof(next().c_str()));
        else if (arg == "--lora") loras.push_back(next());
        else if (arg == "--models-dir") models_dir = next();
        else if (model.empty() && arg.rfind("--", 0) != 0) model = arg;
        else { std::cerr << "argumento desconocido: " << arg << std::endl; return 2; }
    }
    if (ctx == 0 || ctx_max == 0 || port == 0 || port > 65535) {
        std::cerr << "Uso: helios_server [--model modelo.hnf] [--ctx auto|N] [--ctx-max 32768] [--port 8080] "
                     "[--host 127.0.0.1] [--temp 0.7] [--models-dir carpeta] [--lora carpeta]..." << std::endl;
        return 2;
    }
    if (!loras.empty() && model.empty()) {
        std::cerr << "--lora necesita --model: vale solo para el modelo de arranque" << std::endl;
        return 2;
    }
    // Sin argumentos es un doble clic: se abre el navegador y, si algo falla, la
    // ventana espera para que el mensaje se pueda leer.
    const bool double_click = argc == 1;
    const auto fail = [&](int code) {
        if (double_click) { std::cerr << "Pulsa Intro para cerrar." << std::endl; std::cin.get(); }
        return code;
    };

    Server server;
    server.temperature = temperature;
    server.lora_paths = loras;
    server.lora_model = model;
    server.loopback = host == "127.0.0.1";
    server.ctx = ctx;
    server.ctx_auto = ctx_auto;
    server.ctx_cap = ctx_max;
    // Sin --models-dir, la carpeta de modelos es la del modelo con el que se arranca;
    // sin modelo, la carpeta `models` que hay junto al ejecutable (se crea si falta).
    if (models_dir.empty()) {
        if (!model.empty()) {
            const size_t slash = model.find_last_of("/\\");
            models_dir = slash == std::string::npos ? "." : model.substr(0, slash);
        } else {
            const std::filesystem::path dir = executable_dir() / "models";
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            models_dir = dir.u8string();
        }
    }
    server.models_dir = models_dir;

    // Sin --model se arranca vacío: el modelo se elige en Ajustes, en la página.
    std::string error;
    if (model.empty()) {
        std::cerr << "[server] sin modelo: elige uno en Ajustes. Carpeta de modelos: " << models_dir << std::endl;
    } else if (!load_model(server, model, &error)) {
        std::cerr << "[server] no pude cargar el modelo: " << error << std::endl;
        return fail(1);
    }
    if (!server.loopback)
        std::cerr << "[server] AVISO: escuchando fuera de la máquina local, sin autenticación" << std::endl;
    const std::string url = "http://" + std::string(server.loopback ? "localhost" : host) + ":" + std::to_string(port);
    std::cerr << "[server] listo: " << url << std::endl;
    if (double_click) open_window(url);

    const http::Handler handler = [&server](const http::Request& request, http::Connection& connection) {
        handle(server, request, connection);
    };
    if (!http::serve(host, static_cast<uint16_t>(port), handler, &error)) {
        std::cerr << "[server] " << error << std::endl;
        return fail(1);
    }
    return 0;
}
