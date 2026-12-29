// helios_runtime — E1 del plan de evacuación cognitiva.
//
// Mismo motor que helios_chat, eventos tipados en vez de marcadores de
// terminal. NO tiene mente: ni identidad, ni memoria, ni actos, ni registro.
// Recibe mensajes con rol, aplica la plantilla del modelo y emite eventos.
//
// Protocolo: tools/RUNTIME_PROTOCOL.md
//   stdin  = una petición JSON por línea
//   stdout = un evento JSON por línea, y NADA más
//   stderr = log humano
//
// Un solo `turn` activo. `cancel` y `status` se atienden MIENTRAS genera, así
// que stdin se lee en un hilo aparte: si el bucle de decode leyera stdin, la
// cancelación no podría llegar nunca.
//
// Las piezas están en tools/runtime/: salida (eventos), cola (lector de stdin
// y adjuntos), sesiones (anillos prestados), turno, imagen, vídeo y registro.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "inference_session.hpp"
#include "platform.hpp"
#include "runtime/cola.hpp"
#include "runtime/imagen.hpp"
#include "runtime/salida.hpp"
#include "runtime/sesiones.hpp"
#include "runtime/turno.hpp"
#include "runtime/video.hpp"

using helios::InferenceSession;
using helios::Model;

int main(int argc, char** argv) {
    using namespace helios::runtime;
    helios::platform::init_stdio();
    std::string hnf, multimodal;
    std::vector<std::string> loras_sueltas;
    uint32_t ctx = 4096;
    bool ctx_auto = false;
    uint32_t ctx_max = 0;
    float temp = -1.0f;   // sin --temp, la del modelo
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) hnf = argv[++i];
        else if (a == "--multimodal" && i + 1 < argc) multimodal = argv[++i];
        else if (a == "--lora" && i + 1 < argc) loras_sueltas.push_back(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) {
            const std::string v = argv[++i];
            ctx_auto = v == "auto";
            if (!ctx_auto) ctx = (uint32_t)atoi(v.c_str());
        }
        else if (a == "--ctx-max" && i + 1 < argc) ctx_max = (uint32_t)atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else {
            std::fprintf(stderr, "uso: %s --model <hnf> [--multimodal <hnf>] "
                         "[--ctx N|auto] [--ctx-max N] [--temp T] [--lora <carpeta PEFT>]...\n", argv[0]);
            return 2;
        }
    }
    if (hnf.empty()) {
        std::fprintf(stderr, "falta --model\n");
        return 2;
    }

    // Un HNF de imagen o de vídeo va por su propio camino: no hay modelo de chat que cargar.
    if (const FamiliaVisual familia = familia_visual(hnf); !familia.imagen.empty() || !familia.video.empty()) {
        std::cout.rdbuf(std::cerr.rdbuf());
        if (!loras_sueltas.empty()) {
            emit_load_failed("--lora es para modelos de texto; las de vídeo van en cada petición");
            return 1;
        }
        return familia.video.empty() ? modo_imagen(hnf, familia.imagen) : modo_video(hnf, familia.video);
    }

    // El protocolo manda: por stdout SOLO JSONL. El loader y los kernels
    // imprimen diagnósticos con std::cout ("[MMAP] …", "CUDA Graph …"), así
    // que se desvía el buffer entero a stderr. Los eventos se escriben con
    // fputs directamente al descriptor, así que no les afecta.
    std::cout.rdbuf(std::cerr.rdbuf());

    Model::Config cfg;
    cfg.hnf_path = hnf;
    cfg.multimodal_hnf_path = multimodal;
    cfg.lora_paths = loras_sueltas;
    cfg.max_seq_len = ctx;
    cfg.auto_max_seq_len = ctx_auto;
    cfg.auto_max_seq_cap = ctx_max;
    cfg.temperature = temp;
    std::string err;
    auto pesos = Model::load(cfg, &err);
    if (!pesos) {
        // Las dos cosas: la línea de diagnóstico, que es la que leen los clientes de
        // antes, y el evento, para quien solo mira stdout.
        std::fprintf(stderr, "[runtime] no pude cargar el modelo: %s\n", err.c_str());
        emit_load_failed(err);
        return 1;
    }

    // Las sesiones se crean bajo demanda.
    Sesiones sesiones(pesos);
    const auto& info = pesos->info();
    const auto mib = [](uint64_t b) { return std::to_string(b / (1024ull * 1024)); };
    const auto& plan = info.memory;
    // Solo con --ctx auto: por qué la ventana es la que es, para poder revisarlo.
    const std::string memoria = !plan.automatic ? std::string() :
        ",\"memory\":{\"automatic\":true,\"total_mib\":" + mib(plan.total) +
        ",\"free_after_weights_mib\":" + mib(plan.free_after_weights) +
        ",\"reserve_mib\":" + mib(plan.reserve) + ",\"kv_mib\":" + mib(plan.kv) +
        ",\"model_limit\":" + std::to_string(plan.model_limit) +
        ",\"cap\":" + std::to_string(plan.cap) + "}";

    // Con todo cargado: lo que crezca desde aquí la memoria compartida es VRAM perdida.
    marcar_vram_base();
    emit("{\"type\":\"ready\",\"protocol\":2,\"model\":{\"kind\":\"text\",\"architecture\":\"" +
         json_escape(info.architecture) + "\",\"max_seq_len\":" +
         std::to_string(info.max_seq_len) +
         // Capacidad EFECTIVA: la sesión solo declara visión si logró crear
         // el adaptador, así que anunciarla ya no es una promesa vacía.
         ",\"multimodal\":" + (info.multimodal ? "true" : "false") +
         ",\"vision_dropped\":" + (info.vision_dropped ? "true" : "false") +
         ",\"vision_adapter\":" +
         (info.vision_adapter.empty()
              ? std::string("null")
              : "\"" + json_escape(info.vision_adapter) + "\"") +
         // Tamaño de la plantilla del HNF (0 si no trae): se pide con `chat_template`.
         ",\"chat_template_bytes\":" + std::to_string(info.chat_template.size()) +
         // Lo que el tokenizer del HNF declara, para quien aplique la plantilla.
         ",\"bos_token\":" + (info.bos_token.empty() ? std::string("null")
                                                    : "\"" + json_escape(info.bos_token) + "\"") +
         ",\"eos_token\":" + (info.eos_token.empty() ? std::string("null")
                                                    : "\"" + json_escape(info.eos_token) + "\"") +
         // Las marcas entre las que el modelo razona, o null si no razona.
         ",\"thinking\":" +
         (info.thinking_close.empty()
              ? std::string("null")
              : "{\"open\":" + (info.thinking_open.empty() ? std::string("null")
                                                             : "\"" + json_escape(info.thinking_open) + "\"") +
                    ",\"close\":\"" + json_escape(info.thinking_close) + "\"}") +
         // Cómo llama a herramientas, o null si no llama.
         ",\"tools\":" + herramientas(info) +
         // Las marcas con las que el motor formatea el chat (del HNF o de su familia).
         ",\"chat\":" + marcas_chat(info) +
         // Con qué se muestrea lo que el turno no fija.
         ",\"sampling\":" + muestreo(info) +
         ",\"loras\":" + loras(info) +
         memoria + "}}");

    // La sesión por defecto se abre DESPUÉS de `ready`: el protocolo exige que
    // `ready` sea el primer evento, y `session_opened` es un evento.
    if (!sesiones.abrir(kSesionPorDefecto)) {
        emit_error("", "session_unavailable", "no pude abrir la sesión por defecto", 0, 0, info.max_seq_len);
        return 1;
    }

    std::thread lector(hilo_lector);

    while (!g_cerrar.load()) {
        Peticion p;
        bool hay = false;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            if (!g_cola.empty()) { p = g_cola.front(); g_cola.pop_front(); hay = true; }
        }
        if (!hay) {
            if (g_stdin_cerrado.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        const auto sacada = std::chrono::steady_clock::now();
        // Apagado inmediato: lo que esperaba delante del `shutdown` no se atiende.
        if (g_apagar_ya.load() && p.tipo != "shutdown") {
            emit_error(p.id, "shutting_down", "el runtime se está apagando", 0, 0, info.max_seq_len);
            continue;
        }

        // A qué sesión va esto. Sin campo, la de siempre: el protocolo viejo
        // sigue valiendo palabra por palabra.
        std::string sid = kSesionPorDefecto;
        if (const auto* v = p.doc.get("session")) sid = v->str();
        uint32_t capacity = 0;
        if (p.tipo == "session_open") {
            if (const auto* v = p.doc.get("max_seq_len")) {
                const double n = v->num(0);
                if (!std::isfinite(n) || n < 1 || n > info.max_seq_len || n != static_cast<uint32_t>(n)) {
                    emit_error(p.id, "invalid_context", "max_seq_len fuera de rango", 0, 0, info.max_seq_len);
                    continue;
                }
                capacity = static_cast<uint32_t>(n);
            }
            InferenceSession* existing = sesiones.buscar(sid);
            if (capacity && existing && existing->info().max_seq_len != capacity) {
                emit_error(p.id, "session_exists", "la sesión ya tiene otra capacidad", 0, 0, info.max_seq_len);
                continue;
            }
        }
        // Solo `session_open` y `turn` abren una sesión que no existe. Preguntar
        // el estado, vaciar, cerrar o apagar no reserva un KV para contestar: en
        // 8 GB esa reserva puede fallar, y un `shutdown` que falla no apaga.
        const bool abre = p.tipo == "session_open" || p.tipo == "turn";
        InferenceSession* ses = abre ? sesiones.abrir(sid, capacity) : sesiones.buscar(sid);
        if (!ses && p.tipo == "shutdown") {
            emit_result(p.id, true, 0, 0, info.max_seq_len);
            g_cerrar.store(true);
            break;
        }
        if (!ses) {
            const bool conocido = p.tipo == "status" || p.tipo == "reset" ||
                                  p.tipo == "chat_template" || p.tipo == "session_close";
            if (abre) {
                emit_error(p.id, "session_unavailable",
                           "no pude abrir la sesión " + sid, 0, 0, info.max_seq_len);
            } else if (conocido) {
                emit_error(p.id, "unknown_session",
                           "la sesión " + sid + " no existe", 0, 0, info.max_seq_len);
            } else {
                emit_error(p.id, "unknown_request", "tipo no soportado: " + p.tipo,
                           0, 0, info.max_seq_len);
            }
            continue;
        }
        InferenceSession& session = *ses;
        const uint32_t session_capacity = session.info().max_seq_len;

        if (p.tipo == "session_close") {
            if (sid == kSesionPorDefecto) {
                emit_error(p.id, "session_undeletable",
                           "la sesión por defecto no se cierra", 0, 0,
                           session_capacity);
                continue;
            }
            const uint32_t pos = session.cache_position();
            sesiones.cerrar(sid);
            emit("{\"type\":\"session_closed\",\"session\":\"" +
                 json_escape(sid) + "\"}");
            emit_result(p.id, true, pos, 0, session_capacity);
            continue;
        }
        if (p.tipo == "session_open") {
            emit_result(p.id, true, session.cache_position(),
                        session.cache_position(), session_capacity);
            continue;
        }

        const uint32_t antes = session.cache_position();

        if (p.tipo == "shutdown") {
            emit_result(p.id, true, antes, antes, session_capacity);
            g_cerrar.store(true);
            break;
        }
        if (p.tipo == "status") {
            emit_result(p.id, true, antes, antes, session_capacity);
            continue;
        }
        if (p.tipo == "chat_template") {
            // La plantilla Jinja del HNF, sin tocar: el cliente formatea con ella.
            if (info.chat_template.empty()) {
                emit_error(p.id, "no_chat_template", "este HNF no trae plantilla de chat",
                           antes, antes, session_capacity);
            } else {
                emit("{\"type\":\"result\",\"request_id\":\"" + json_escape(p.id) +
                     "\",\"ok\":true,\"chat_template\":\"" + json_escape_exact(info.chat_template) +
                     "\"," + state_json(antes, antes, session_capacity) + "}");
            }
            continue;
        }
        if (p.tipo == "reset") {
            session.reset();
            emit_result(p.id, true, antes, session.cache_position(), session_capacity);
            continue;
        }
        if (p.tipo != "turn") {
            emit_error(p.id, "unknown_request", "tipo no soportado: " + p.tipo,
                       antes, antes, session_capacity);
            continue;
        }
        atender_turno(p, sid, session, sesiones, temp, antes, sacada);
    }

    g_cerrar.store(true);
    if (lector.joinable()) {
        // join, no detach: en las salidas normales el lector ya terminó tras
        // `shutdown` o EOF, y dejarlo suelto es una carrera gratis durante la
        // destrucción global.
        lector.join();
    }
    std::fprintf(stderr, "[runtime] fin\n");
    return 0;
}
