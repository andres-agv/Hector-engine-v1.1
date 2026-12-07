// helios_runtime — E1 del plan de evacuación cognitiva.
//
// Mismo motor que helios_chat, eventos tipados en vez de marcadores de
// terminal. NO tiene mente: ni identidad, ni memoria, ni actos, ni registro.
// Recibe mensajes con rol, aplica la plantilla del modelo y emite eventos.
//
// Protocolo: hexos-core/docs/E1_PROTOCOLO_RUNTIME.md
//   stdin  = una petición JSON por línea
//   stdout = un evento JSON por línea, y NADA más
//   stderr = log humano
//
// Un solo `turn` activo. `cancel` y `status` se atienden MIENTRAS genera, así
// que stdin se lee en un hilo aparte: si el bucle de decode leyera stdin, la
// cancelación no podría llegar nunca.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <map>
#include <memory>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/engine.hpp"
#include "../src/flux2_pipeline.hpp"
#include "../src/hnf_loader.hpp"
#include "../src/inference_session.hpp"
#include "kernels.hpp"
#include "../src/qimage21_pipeline.hpp"
#include "mini_json.hpp"
#include "../src/platform.hpp"

using helios::ChatMessage;
using helios::InferenceSession;
using helios::Model;
namespace mj = helios::mini_json;

namespace {

// --------------------------------------------------------------------------
// Escape de salida. El parseo lo hace mini_json, que respeta cadenas,
// escapes y pares surrogate: el anterior contaba llaves dentro de strings y
// bastaba pegarle código a Héctor para romperlo.
// --------------------------------------------------------------------------

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\t': o += "\\t";  break;
            case '\r': break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += static_cast<char>(c);
        }
    }
    return o;
}

// Como json_escape pero sin perder ningún byte: la plantilla tiene que llegar
// al cliente idéntica a la del HNF, retornos de carro incluidos.
std::string json_escape_exact(const std::string& s) {
    std::string o;
    o.reserve(s.size() + s.size() / 8);
    for (unsigned char c : s) {
        if (c == '\r') o += "\\r";
        else o += json_escape(std::string(1, static_cast<char>(c)));
    }
    return o;
}

// --------------------------------------------------------------------------
// Salida: una línea por evento, y solo por stdout.
// --------------------------------------------------------------------------

std::mutex g_out;

void emit(const std::string& line) {
    std::lock_guard<std::mutex> lock(g_out);
    std::fputs(line.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);   // el cliente lee en streaming: sin flush no hay UI
}

// El campo `tools` de `ready`: cómo llama el modelo a herramientas, o null.
template <class Info>
std::string herramientas(const Info& info) {
    if (info.tool_syntax.empty()) return "null";
    const auto par = [](const std::string& open, const std::string& close) {
        return "{\"open\":\"" + json_escape(open) + "\",\"close\":\"" + json_escape(close) + "\"}";
    };
    return "{\"syntax\":\"" + json_escape(info.tool_syntax) + "\",\"call\":" +
           par(info.tool_call_open, info.tool_call_close) + ",\"response\":" +
           (info.tool_response_open.empty() ? std::string("null")
                                            : par(info.tool_response_open, info.tool_response_close)) +
           "}";
}

std::string state_json(uint32_t before, uint32_t now, uint32_t max_seq) {
    return "\"model_state\":{\"cache_position_before\":" + std::to_string(before) +
           ",\"cache_position\":" + std::to_string(now) +
           ",\"max_seq_len\":" + std::to_string(max_seq) + "}";
}

void emit_result(const std::string& rid, bool ok, uint32_t before,
                 uint32_t now, uint32_t max_seq) {
    emit("{\"type\":\"result\",\"request_id\":\"" + json_escape(rid) +
         "\",\"ok\":" + (ok ? "true" : "false") + "," +
         state_json(before, now, max_seq) + "}");
}

void emit_error(const std::string& rid, const std::string& code,
                const std::string& msg, uint32_t before, uint32_t now,
                uint32_t max_seq) {
    emit("{\"type\":\"error\",\"request_id\":\"" + json_escape(rid) +
         "\",\"code\":\"" + json_escape(code) +
         "\",\"message\":\"" + json_escape(msg) + "\"," +
         state_json(before, now, max_seq) + "}");
}

// --------------------------------------------------------------------------
// Registro: una línea por turno en stderr, con el tiempo desglosado.
//
// El cliente recibe prefill_ms y decode_ms en `completed`, pero quien lo usa suele
// guardar solo la suma, y los turnos de las sesiones auxiliares no los guarda nadie.
// Sin esta línea, un turno lento no se puede explicar después: no se sabe si esperó
// detrás de otro, si releyó contexto o si generó despacio.
//   espera   en la cola del runtime, detrás de la petición anterior
//   cola     dentro de run_turn, hasta tener los buffers de trabajo
//   anillos  guardar y devolver el KV de la sesión principal (sesiones que lo toman prestado)
//   total    desde que se sacó de la cola hasta terminar
//   expertos_de_RAM  expertos que el decode leyó de la RAM por no estar en VRAM
// --------------------------------------------------------------------------

double ms_desde(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

void apuntar_peticion(const std::string& sesion, const std::string& id, const char* fin,
                      double espera_ms, double anillos_ms, double total_ms,
                      const InferenceSession::TurnStats& st, uint64_t expertos_de_ram) {
    char hora[16] = "";
    const std::time_t ahora = std::time(nullptr);
    std::tm local {};
#ifdef _WIN32
    if (localtime_s(&local, &ahora) == 0) std::strftime(hora, sizeof hora, "%H:%M:%S", &local);
#else
    if (localtime_r(&ahora, &local)) std::strftime(hora, sizeof hora, "%H:%M:%S", &local);
#endif
    std::fprintf(stderr,
                 "[petición] %s sesión=%s id=%.16s fin=%s espera=%.0f ms cola=%.0f ms anillos=%.0f ms "
                 "lectura=%u tok (%u reusados) %.0f ms generación=%u tok (%u pensando) %.0f ms %.1f tok/s "
                 "primer_token=%.0f ms total=%.0f ms expertos_de_RAM=%llu kv=%u->%u\n",
                 hora, sesion.c_str(), id.c_str(), fin, espera_ms, st.queue_ms, anillos_ms,
                 st.prefill_tokens, st.prefill_reused, st.prefill_ms,
                 st.generated_tokens, st.thinking_tokens, st.decode_ms,
                 st.decode_ms > 0 ? st.generated_tokens * 1000.0 / st.decode_ms : 0.0,
                 st.first_token_ms, total_ms, static_cast<unsigned long long>(expertos_de_ram),
                 st.cache_position_before, st.cache_position);
}

// --------------------------------------------------------------------------
// Cola de peticiones: el hilo lector nunca bloquea al de generación.
// --------------------------------------------------------------------------

struct Peticion {
    std::string tipo, id;
    mj::Value doc;
    std::chrono::steady_clock::time_point llegada;   // cuándo entró en la cola
};

// Tope de una imagen pedida: 4 megapíxeles (2048²). Más arriba, el VAE no cabe ni en 16 GB.
constexpr uint64_t kMaxPixeles = 4ull * 1024 * 1024;

std::mutex g_cola_mtx;
std::deque<Peticion> g_cola;
std::atomic<bool> g_cerrar{false};
std::atomic<bool> g_cancelar{false};
std::string g_turno_activo;          // protegido por g_cola_mtx
std::string g_sesion_generando;      // sesión del turno en vuelo; misma cerradura
std::string g_pausa_pendiente;       // sesión a la que hay que anunciar pausa

// ---------------------------------------------------------------------------
// SESIONES. Héctor ofrece sesiones GENÉRICAS sobre unos mismos pesos: no sabe
// que unas son chats y otras cualquier otra cosa. Quien llama decide.
//
// Solo una genera a la vez, y es a propósito: comparten los buffers de trabajo
// del grafo. Cuando llega un turno para otra sesión, la que estuviera
// generando se cancela en un límite seguro. Durante decode conserva lo
// generado; durante prefill vuelve al inicio efectivo o vacía el anillo si
// ya perdió esa ventana. El estado final indica si hace falta reenviar contexto.
//
// Una sesión pausada no consume GPU porque no ejecuta nada; lo que sí ocupa es
// la VRAM de su KV, y eso no lo arregla pausar. Es el techo real al número de
// chats abiertos, y conviene decirlo en vez de descubrirlo con un OOM.
// ---------------------------------------------------------------------------
constexpr const char* kSesionPorDefecto = "0";

// Solo el hilo dueño la llama, y solo cuando el turno ha terminado de verdad.
void anunciar_pausa(const std::string& sesion) {
    if (sesion.empty()) return;
    emit("{\"type\":\"session_paused\",\"session\":\"" +
         json_escape(sesion) + "\",\"reason\":\"switch\"}");
}
struct Adjunto {
    std::vector<unsigned char> pixels;   // RGB8 o RGBA8, o PCM float32 si audio
    uint32_t width = 0, height = 0;
    size_t stride = 0;
    bool audio = false;
    uint32_t sample_rate = 0, channels = 0;
    bool alfa = false;                   // rgba8: cuatro bytes por píxel
};

// Un adjunto RGBA8 en RGB8 compuesto sobre blanco (lo que hace convert_to_rgb de transformers),
// sin relleno de fila. Uno RGB8 se devuelve tal cual, también sin relleno.
std::vector<uint8_t> rgb_sobre_blanco(const Adjunto& a) {
    const uint32_t bpp = a.alfa ? 4 : 3;
    std::vector<uint8_t> rgb(size_t(a.width) * a.height * 3);
    for (uint32_t y = 0; y < a.height; ++y) {
        const unsigned char* fila = a.pixels.data() + size_t(y) * a.stride;
        for (uint32_t x = 0; x < a.width; ++x) {
            const unsigned char* px = fila + size_t(x) * bpp;
            const uint32_t al = a.alfa ? px[3] : 255;
            for (int c = 0; c < 3; ++c) {
                const uint32_t t = px[c] * al + 255 * (255 - al) + 128;
                rgb[(size_t(y) * a.width + x) * 3 + c] = uint8_t(((t >> 8) + t) >> 8);
            }
        }
    }
    return rgb;
}
std::map<std::string, Adjunto> g_adjuntos;   // protegido por g_cola_mtx

struct CancelPend { std::string id, objetivo; };
std::deque<CancelPend> g_cancel_pend;   // protegido por g_cola_mtx
std::atomic<bool> g_stdin_cerrado{false};

void hilo_lector() {
    std::string linea;
    while (helios::platform::read_line(std::cin, linea)) {
        if (linea.empty()) continue;
        Peticion p;
        std::string perr;
        if (!mj::Parser::parse(linea, &p.doc, &perr)) {
            // Un cliente que manda basura recibe un error explícito, no un
            // objeto a medias interpretado a ojo.
            emit("{\"type\":\"error\",\"request_id\":\"\",\"code\":"
                 "\"malformed_json\",\"message\":\"" + json_escape(perr) +
                 "\",\"model_state\":{\"cache_position_before\":0,"
                 "\"cache_position\":0,\"max_seq_len\":0}}");
            continue;
        }
        if (const auto* t = p.doc.get("type")) p.tipo = t->str();
        if (const auto* r = p.doc.get("request_id")) p.id = r->str();

        // `cancel` se atiende AQUÍ, no en la cola: si esperase su turno
        // llegaría después de que termine lo que pretende cancelar.
        // `cancel` no espera en la cola —llegaría después de lo que pretende
        // cancelar— pero TAMPOCO lo confirma este hilo: no conoce el estado
        // del KV y podría aceptar una cancelación cuando run_turn() ya
        // terminó y g_turno_activo aún no se ha limpiado. Aquí solo se señala;
        // el hilo dueño de la sesión responde con el estado real.
        // El payload binario va PEGADO a su cabecera: se lee del mismo flujo
        // con read(), no con getline, porque son bytes crudos que pueden
        // contener saltos de línea.
        if (p.tipo == "attachment") {
            const auto num = [&](const char* k) -> long long {
                const auto* v = p.doc.get(k);
                return v ? (long long)v->num(0) : 0;
            };
            const std::string kind = p.doc.get("kind")
                                   ? p.doc.get("kind")->str() : "";
            const long long w = num("width"), h = num("height"),
                            st = num("stride"), by = num("bytes"),
                            rate = num("sample_rate"), ch = num("channels");
            constexpr long long kTope = 300LL * 1024 * 1024;
            // rgb8 / rgba8: píxeles con su geometría. pcm_f32: audio mono en
            // float32; el adaptador comprueba que la frecuencia sea la del modelo.
            const bool audio = kind == "pcm_f32";
            const bool alfa = kind == "rgba8";
            const bool geo_ok = audio
                ? rate > 0 && ch == 1 && by > 0 && by % 4 == 0 && by <= kTope
                : (kind == "rgb8" || alfa) && w > 0 && h > 0 && st >= w * (alfa ? 4 : 3) && by == st * h && by <= kTope;
            std::vector<unsigned char> buf;
            if (by > 0 && by <= kTope) {
                buf.resize((size_t)by);
                std::cin.read(reinterpret_cast<char*>(buf.data()), by);
                // Sin peek(): esperaría el siguiente byte y, si el cliente no
                // pone salto tras el payload, el adjunto nunca se confirmaría.
                // El salto opcional llega como línea vacía y el bucle la salta.
            }
            if (!geo_ok || (long long)buf.size() != by) {
                emit_error(p.id, "invalid_attachment",
                           audio ? "audio PCM float32 mono incoherente o payload incompleto"
                                 : "geometría RGB8/RGBA8 incoherente o payload incompleto",
                           0, 0, 0);
                continue;
            }
            {
                std::lock_guard<std::mutex> l(g_cola_mtx);
                g_adjuntos[p.id] = Adjunto{std::move(buf), (uint32_t)w,
                                           (uint32_t)h, (size_t)st, audio,
                                           (uint32_t)rate, (uint32_t)ch, alfa};
            }
            emit_result(p.id, true, 0, 0, 0);
            continue;
        }

        if (p.tipo == "cancel") {
            std::string objetivo;
            if (const auto* t = p.doc.get("target")) objetivo = t->str();
            bool active = false;
            {
                std::lock_guard<std::mutex> l(g_cola_mtx);
                active = !g_turno_activo.empty() && objetivo == g_turno_activo;
                if (active) {
                    g_cancel_pend.push_back({p.id, objetivo});
                    g_cancelar.store(true);
                }
            }
            if (!active) emit_error(p.id, "not_active", "el turno objetivo no está activo", 0, 0, 0);
            continue;
        }
        if (p.tipo == "attachment_drop") {
            const auto* id = p.doc.get("attachment_id");
            { std::lock_guard<std::mutex> l(g_cola_mtx);
              if (id) g_adjuntos.erase(id->str()); }
            emit_result(p.id, true, 0, 0, 0);
            continue;
        }
        // CONMUTACIÓN. Si llega trabajo para otra sesión mientras una está
        // generando, se cancela la de ahora. La cancelación es la que ya
        // existe: para entre tandas de prefill o en un límite de token de decode.
        // El dueño de la sesión devuelve la posición real del KV tras cancelar.
        //
        // Se señala aquí, desde el lector, para que la espera del usuario sea
        // corta; quien manda de verdad es el hilo dueño, que confirma el
        // estado real cuando su turno termina.
        if (p.tipo == "turn" || p.tipo == "reset" || p.tipo == "session_close") {
            std::string destino = kSesionPorDefecto;
            if (const auto* v = p.doc.get("session")) destino = v->str();
            std::lock_guard<std::mutex> l(g_cola_mtx);
            if (!g_sesion_generando.empty() && g_sesion_generando != destino) {
                // Se APUNTA la pausa; la anuncia el hilo dueño cuando run_turn
                // haya vuelto de verdad. Anunciarla aquí diría "pausada"
                // mientras la sesión todavía está terminando su token, y quien
                // lea la traza deduciría que después de `session_paused` no
                // puede venir texto de A — que es justo lo que pasaría.
                // HELIOS_PAUSA_TEMPRANA es un GRIFO DE SABOTAJE: reproduce el
                // fallo causal —anunciar la pausa al PEDIRLA— para que la
                // batería pueda verse fallar. Sin la variable no cambia nada.
                if (getenv("HELIOS_PAUSA_TEMPRANA")) {
                    emit("{\"type\":\"session_paused\",\"session\":\"" +
                         json_escape(g_sesion_generando) +
                         "\",\"reason\":\"switch\"}");
                } else {
                    g_pausa_pendiente = g_sesion_generando;
                }
                g_cancelar.store(true);
            }
        }

        p.llegada = std::chrono::steady_clock::now();
        { std::lock_guard<std::mutex> l(g_cola_mtx); g_cola.push_back(p); }
        if (p.tipo == "shutdown") break;
    }
    g_stdin_cerrado.store(true);
}

// --------------------------------------------------------------------------
// MODO IMAGEN. Si el HNF declara `image_family` (FLUX.2, hex-image), el
// runtime no carga un modelo de chat: anuncia `ready` con `kind: "image"` y
// atiende peticiones `image`. Las fotos de referencia (editar) llegan con los
// mismos `attachment` de siempre; la imagen vuelve como su espejo: una línea
// `image_result` con la geometría y, pegados detrás, los bytes RGB8 y un salto.
// Los pesos se cargan con la primera imagen, no al arrancar: así `ready` sale
// en un segundo y la primera imagen paga la carga.
// --------------------------------------------------------------------------

std::string familia_de_imagen(const std::string& hnf) {
    helios::HnfLoader loader;
    if (!loader.open(hnf)) return {};
    return loader.config().get<std::string>("image_family", "");
}

// Un pipeline de imagen u otro, con la misma petición.
struct PipelineImagen {
    std::string familia;
    helios::Flux2Pipeline flux;
    helios::QImage21Pipeline qimage;
    helios::ModelConfig config;
};

std::string json_imagen_error(const std::string& rid, const std::string& code, const std::string& msg) {
    return "{\"type\":\"error\",\"request_id\":\"" + json_escape(rid) + "\",\"code\":\"" + json_escape(code) +
           "\",\"message\":\"" + json_escape(msg) + "\",\"model_state\":{\"cache_position_before\":0," +
           "\"cache_position\":0,\"max_seq_len\":0}}";
}

// La línea de cabecera y los píxeles van juntos, sin que otro evento se cuele en medio.
void emitir_imagen(const std::string& cabecera, const std::vector<uint8_t>& rgb) {
    std::lock_guard<std::mutex> lock(g_out);
    std::fputs(cabecera.c_str(), stdout);
    std::fputc('\n', stdout);
    if (!rgb.empty()) std::fwrite(rgb.data(), 1, rgb.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

int modo_imagen(const std::string& hnf, const std::string& familia) {
    using namespace helios;
    PipelineImagen p;
    p.familia = familia;
    EngineConfig engine_config;
    engine_config.scratch_pool.pool_size_bytes = 0;    // cada pieza reserva lo suyo y lo suelta
    engine_config.scratch_pool.auto_fraction = 0.0f;
    std::unique_ptr<Engine> engine;
    uint32_t multiplo = 16, pasos = 0;
    bool pasos_fijos = false;
    try {
        engine = std::make_unique<Engine>(engine_config);
        kernels::register_all_kernels(*engine);
        HnfLoader loader;
        if (!loader.open(hnf)) throw std::runtime_error("no abro " + hnf + ": " + loader.last_error());
        p.config = loader.config();
        if (familia == "flux2") {
            p.flux.open(*engine, hnf);
            pasos = uint32_t(p.config.get<int64_t>("image_default_steps", 4));
        } else if (familia == "qimage21") {
            p.qimage.open(*engine, hnf);
            multiplo = uint32_t(p.config.get<int64_t>("image_size_multiple", 32));
            pasos = uint32_t(QImage21Dit::sigmas(p.config).size() - 1);
            pasos_fijos = true;   // los sigmas del Turbo vienen fijos en el HNF
        } else {
            throw std::runtime_error("familia de imagen desconocida: " + familia);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[runtime] no pude abrir el modelo de imagen: %s\n", e.what());
        return 1;
    }
    const uint32_t lado = uint32_t(p.config.get<int64_t>("image_output_resolution", 1024));
    emit("{\"type\":\"ready\",\"protocol\":2,\"model\":{\"kind\":\"image\",\"architecture\":\"" + json_escape(familia) +
         "\",\"max_seq_len\":0,\"multimodal\":false,\"vision_dropped\":false,\"vision_adapter\":null,"
         "\"chat_template_bytes\":0,\"bos_token\":null,\"eos_token\":null,\"thinking\":null,\"tools\":null,"
         "\"image\":{\"default_width\":" + std::to_string(lado) + ",\"default_height\":" + std::to_string(lado) +
         ",\"size_multiple\":" + std::to_string(multiplo) + ",\"max_pixels\":" + std::to_string(kMaxPixeles) +
         ",\"default_steps\":" + std::to_string(pasos) + ",\"steps_fixed\":" + (pasos_fijos ? "true" : "false") +
         ",\"references\":true,\"alpha\":" + (familia == "qimage21" ? "true" : "false") + "}}}");

    std::thread lector(hilo_lector);
    while (!g_cerrar.load()) {
        Peticion q;
        bool hay = false;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            if (!g_cola.empty()) { q = g_cola.front(); g_cola.pop_front(); hay = true; }
        }
        if (!hay) {
            if (g_stdin_cerrado.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        if (q.tipo == "shutdown") {
            emit_result(q.id, true, 0, 0, 0);
            g_cerrar.store(true);
            break;
        }
        if (q.tipo == "status" || q.tipo == "reset") { emit_result(q.id, true, 0, 0, 0); continue; }
        if (q.tipo == "turn") {
            emit(json_imagen_error(q.id, "not_text_model", "este runtime tiene un modelo de imagen: pide `image`"));
            continue;
        }
        if (q.tipo == "chat_template") {
            emit(json_imagen_error(q.id, "no_chat_template", "un modelo de imagen no trae plantilla de chat"));
            continue;
        }
        if (q.tipo != "image") {
            emit(json_imagen_error(q.id, "unknown_request", "tipo no soportado: " + q.tipo));
            continue;
        }

        const auto num = [&](const char* k, double def) { const auto* v = q.doc.get(k); return v ? v->num(def) : def; };
        const std::string prompt = q.doc.get("prompt") ? q.doc.get("prompt")->str() : "";
        const double w = num("width", 0), h = num("height", 0), steps = num("steps", 0);
        if (w < 0 || h < 0 || steps < 0 || steps > 100 || w != std::floor(w) || h != std::floor(h)) {
            emit(json_imagen_error(q.id, "invalid_size", "ancho, alto o pasos fuera de rango"));
            continue;
        }
        const uint32_t ancho = uint32_t(w), alto = uint32_t(h);
        if ((ancho && ancho % multiplo) || (alto && alto % multiplo) || (ancho && ancho < 256) || (alto && alto < 256) ||
            uint64_t(ancho ? ancho : lado) * (alto ? alto : lado) > kMaxPixeles) {
            emit(json_imagen_error(q.id, "invalid_size", "el ancho y el alto van de 256 en adelante, en múltiplos de " +
                                                         std::to_string(multiplo) + " y hasta " +
                                                         std::to_string(kMaxPixeles / 1000000) + " megapíxeles"));
            continue;
        }
        // Sin semilla, una cualquiera: se devuelve para poder repetir la imagen.
        uint64_t semilla = 0;
        if (const auto* v = q.doc.get("seed")) semilla = uint64_t(v->num(0));
        else semilla = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) % 4294967296ull;

        std::vector<std::string> ids_usados;
        std::vector<Adjunto> fotos;
        bool adjunto_malo = false;
        if (const auto* arr = q.doc.get("attachment_ids"); arr && arr->is_array()) {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            for (const auto& v : *arr->array) {
                auto it = g_adjuntos.find(v.str());
                if (it == g_adjuntos.end() || it->second.audio) { adjunto_malo = true; break; }
                fotos.push_back(it->second);
                ids_usados.push_back(v.str());
            }
        }
        if (adjunto_malo) {
            emit(json_imagen_error(q.id, "unknown_attachment", "adjunto inexistente, ya consumido o que no es una imagen"));
            continue;
        }
        // Las referencias sin el relleno de fila (stride) que pueda traer el adjunto. RGBA8: hex-image
        // recibe el alfa aparte (su VAE lo lee); FLUX.2 se queda con los tres canales, como el
        // convert("RGB") de diffusers.
        const auto rgb_de = [](const Adjunto& a) {
            const uint32_t bpp = a.alfa ? 4 : 3;
            std::vector<uint8_t> rgb(size_t(a.width) * a.height * 3);
            for (uint32_t y = 0; y < a.height; ++y)
                for (uint32_t x = 0; x < a.width; ++x)
                    std::copy_n(a.pixels.data() + size_t(y) * a.stride + size_t(x) * bpp, 3, rgb.data() + (size_t(y) * a.width + x) * 3);
            return rgb;
        };
        const auto alfa_de = [](const Adjunto& a) {
            std::vector<uint8_t> alfa;
            if (!a.alfa) return alfa;
            alfa.resize(size_t(a.width) * a.height);
            for (uint32_t y = 0; y < a.height; ++y)
                for (uint32_t x = 0; x < a.width; ++x) alfa[size_t(y) * a.width + x] = a.pixels[size_t(y) * a.stride + size_t(x) * 4 + 3];
            return alfa;
        };
        // `alpha: true`: la imagen vuelve en RGBA8 (FLUX.2, opaca). Sin él, RGB8 como siempre.
        const bool con_alfa = q.doc.get("alpha") && q.doc.get("alpha")->boo(false);

        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            g_cancelar.store(false);
            g_turno_activo = q.id;
        }
        const auto progreso = [&](const char* fase, uint32_t hecho, uint32_t total) {
            emit("{\"type\":\"progress\",\"request_id\":\"" + json_escape(q.id) + "\",\"phase\":\"" + fase +
                 "\",\"step\":" + std::to_string(hecho) + ",\"steps\":" + std::to_string(total) + "}");
            return !g_cancelar.load();
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::string error_code, error_msg, cabecera;
        std::vector<uint8_t> rgb, alfa;
        bool cancelada = false, transparente = false;
        try {
            uint32_t iw = 0, ih = 0, ip = 0, cargas = 0;
            double enc = 0, ref = 0, den = 0, dec = 0;
            uint64_t desbordado = 0;
            if (familia == "flux2") {
                Flux2Request r;
                r.prompt = prompt;
                r.width = ancho;
                r.height = alto;
                r.steps = uint32_t(steps);
                r.seed = semilla;
                for (const Adjunto& a : fotos) r.references.push_back({a.width, a.height, rgb_de(a)});
                r.progress = progreso;
                Flux2Image img = p.flux.generate(*engine, r);
                iw = img.width; ih = img.height; ip = img.steps; cargas = img.loads;
                enc = img.encode_ms; ref = img.reference_ms; den = img.denoise_ms; dec = img.decode_ms;
                desbordado = img.spilled_bytes;
                rgb = std::move(img.rgb);
            } else {
                QImage21Request r;
                r.prompt = prompt;
                r.width = ancho;
                r.height = alto;
                r.seed = semilla;
                for (const Adjunto& a : fotos) r.references.push_back({a.width, a.height, rgb_de(a), alfa_de(a)});
                r.progress = progreso;
                QImage21Image img = p.qimage.generate(*engine, r);
                transparente = img.transparent;
                alfa = std::move(img.alpha);
                iw = img.width; ih = img.height; ip = img.steps; cargas = img.loads;
                enc = img.encode_ms; ref = img.reference_ms; den = img.denoise_ms; dec = img.decode_ms;
                desbordado = img.spilled_bytes;
                rgb = std::move(img.rgb);
            }
            if (con_alfa) {
                std::vector<uint8_t> rgba(size_t(iw) * ih * 4);
                for (size_t i = 0; i < size_t(iw) * ih; ++i) {
                    std::copy_n(rgb.data() + 3 * i, 3, rgba.data() + 4 * i);
                    rgba[4 * i + 3] = alfa.empty() ? 255 : alfa[i];
                }
                rgb.swap(rgba);
            }
            const double total = ms_desde(t0);
            cabecera = "{\"type\":\"image_result\",\"request_id\":\"" + json_escape(q.id) + "\",\"width\":" + std::to_string(iw) +
                       ",\"height\":" + std::to_string(ih) + ",\"kind\":\"" + (con_alfa ? "rgba8" : "rgb8") +
                       "\",\"stride\":" + std::to_string(size_t(iw) * (con_alfa ? 4 : 3)) +
                       ",\"transparent\":" + (transparente ? "true" : "false") +
                       ",\"bytes\":" + std::to_string(rgb.size()) + ",\"seed\":" + std::to_string(semilla) +
                       ",\"steps\":" + std::to_string(ip) + ",\"references\":" + std::to_string(fotos.size()) +
                       ",\"timings\":{\"encode_ms\":" + std::to_string(enc) + ",\"reference_ms\":" + std::to_string(ref) +
                       ",\"denoise_ms\":" + std::to_string(den) + ",\"decode_ms\":" + std::to_string(dec) +
                       ",\"total_ms\":" + std::to_string(total) + "},\"loads\":" + std::to_string(cargas) +
                       ",\"spilled_mib\":" + std::to_string(desbordado >> 20) + "}";
            std::fprintf(stderr, "[imagen] id=%.16s %ux%u pasos=%u semilla=%llu referencias=%zu total=%.0f ms (prompt %.0f, "
                         "referencias %.0f, DiT %.0f, VAE %.0f) cargas=%u desbordado=%llu MiB\n", q.id.c_str(), iw, ih, ip,
                         (unsigned long long)semilla, fotos.size(), total, enc, ref, den, dec, cargas,
                         (unsigned long long)(desbordado >> 20));
        } catch (const ImageCancelled&) {
            cancelada = true;
        } catch (const std::exception& e) {
            error_msg = e.what();
            error_code = error_msg.find("no cabe") != std::string::npos ? "insufficient_vram" : "image_failed";
            std::fprintf(stderr, "[imagen] id=%.16s error: %s\n", q.id.c_str(), e.what());
        }
        std::deque<CancelPend> pendientes;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            pendientes.swap(g_cancel_pend);
            g_turno_activo.clear();
            // Las referencias se consumen solo si la imagen salió: si no, se puede reintentar.
            if (!cancelada && error_code.empty())
                for (const auto& id : ids_usados) g_adjuntos.erase(id);
        }
        for (const auto& c : pendientes) emit_result(c.id, cancelada && c.objetivo == q.id, 0, 0, 0);
        if (cancelada) emit(json_imagen_error(q.id, "cancelled", "imagen cancelada"));
        else if (!error_code.empty()) emit(json_imagen_error(q.id, error_code, error_msg));
        else emitir_imagen(cabecera, rgb);
    }
    g_cerrar.store(true);
    if (lector.joinable()) lector.join();
    std::fprintf(stderr, "[runtime] fin\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    helios::platform::init_stdio();
    std::string hnf, multimodal;
    uint32_t ctx = 4096;
    bool ctx_auto = false;
    uint32_t ctx_max = 0;
    float temp = 0.7f;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) hnf = argv[++i];
        else if (a == "--multimodal" && i + 1 < argc) multimodal = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) {
            const std::string v = argv[++i];
            ctx_auto = v == "auto";
            if (!ctx_auto) ctx = (uint32_t)atoi(v.c_str());
        }
        else if (a == "--ctx-max" && i + 1 < argc) ctx_max = (uint32_t)atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else {
            std::fprintf(stderr, "uso: %s --model <hnf> [--multimodal <hnf>] "
                         "[--ctx N|auto] [--ctx-max N] [--temp T]\n", argv[0]);
            return 2;
        }
    }
    if (hnf.empty()) {
        std::fprintf(stderr, "falta --model\n");
        return 2;
    }

    // Un HNF de imagen va por su propio camino: no hay modelo de chat que cargar.
    if (const std::string familia = familia_de_imagen(hnf); !familia.empty()) {
        std::cout.rdbuf(std::cerr.rdbuf());
        return modo_imagen(hnf, familia);
    }

    // El protocolo manda: por stdout SOLO JSONL. El loader y los kernels
    // imprimen diagnósticos con std::cout ("[MMAP] …", "CUDA Graph …"), así
    // que se desvía el buffer entero a stderr. Los eventos se escriben con
    // fputs directamente al descriptor, así que no les afecta.
    std::cout.rdbuf(std::cerr.rdbuf());

    Model::Config cfg;
    cfg.hnf_path = hnf;
    cfg.multimodal_hnf_path = multimodal;
    cfg.max_seq_len = ctx;
    cfg.auto_max_seq_len = ctx_auto;
    cfg.auto_max_seq_cap = ctx_max;
    cfg.temperature = temp;
    std::string err;
    auto pesos = Model::load(cfg, &err);
    if (!pesos) {
        std::fprintf(stderr, "[runtime] no pude cargar el modelo: %s\n", err.c_str());
        return 1;
    }

    // Las sesiones se crean bajo demanda. `unique_ptr` porque InferenceSession
    // no es copiable y el mapa tiene que poder crecer sin invalidar nada.
    std::map<std::string, std::unique_ptr<InferenceSession>> sesiones;
    auto sesion_de = [&](const std::string& id, uint32_t capacity = 0) -> InferenceSession* {
        auto it = sesiones.find(id);
        if (it != sesiones.end()) return it->second.get();
        auto nueva = std::make_unique<InferenceSession>();
        std::string e;
        // Las sesiones secundarias se turnan los anillos con la principal.
        InferenceSession* dueno = nullptr;
        if (id != kSesionPorDefecto && !getenv("HELIOS_ANILLO_PROPIO")) {
            dueno = sesiones.at(kSesionPorDefecto).get();
        }
        if (!nueva->attach(pesos, &e, capacity, dueno)) {
            std::fprintf(stderr, "[runtime] no pude abrir la sesión %s: %s\n",
                         id.c_str(), e.c_str());
            return nullptr;
        }
        emit("{\"type\":\"session_opened\",\"session\":\"" +
             json_escape(id) + "\"}");
        auto* raw = nueva.get();
        sesiones.emplace(id, std::move(nueva));
        return raw;
    };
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
         memoria + "}}");

    // La sesión por defecto se abre DESPUÉS de `ready`: el protocolo exige que
    // `ready` sea el primer evento, y `session_opened` es un evento.
    if (!sesion_de(kSesionPorDefecto)) return 1;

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
            auto existing = sesiones.find(sid);
            if (capacity && existing != sesiones.end() && existing->second->info().max_seq_len != capacity) {
                emit_error(p.id, "session_exists", "la sesión ya tiene otra capacidad", 0, 0, info.max_seq_len);
                continue;
            }
        }
        InferenceSession* ses = sesion_de(sid, capacity);
        if (!ses) {
            emit_error(p.id, "session_unavailable",
                       "no pude abrir la sesión " + sid, 0, 0, info.max_seq_len);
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
            sesiones.erase(sid);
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

        std::vector<ChatMessage> messages;
        if (const auto* arr = p.doc.get("messages"); arr && arr->is_array()) {
            for (const auto& m : *arr->array) {
                ChatMessage cm;
                if (const auto* r = m.get("role")) cm.role = r->str();
                if (const auto* c = m.get("content")) cm.content = c->str();
                if (!cm.role.empty()) messages.push_back(cm);
            }
        }
        if (messages.empty()) {
            emit_error(p.id, "empty_turn", "el turno no trae mensajes",
                       antes, antes, session_capacity);
            continue;
        }

        // Por ÁMBITO: una "temperature" escrita dentro del texto del usuario
        // no puede cambiar el muestreo.
        std::vector<InferenceSession::ImageAttachment> adjuntos;
        std::vector<std::string> ids_usados;
        // Los RGBA8 pasan a RGB8 sobre blanco: los adaptadores de visión leen tres bytes por píxel.
        std::deque<std::vector<uint8_t>> aplanados;
        bool adjunto_malo = false;
        if (const auto* arr = p.doc.get("attachment_ids");
            arr && arr->is_array()) {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            for (const auto& v : *arr->array) {
                auto it = g_adjuntos.find(v.str());
                if (it == g_adjuntos.end()) { adjunto_malo = true; break; }
                if (it->second.alfa) {
                    const std::vector<uint8_t>& rgb = aplanados.emplace_back(rgb_sobre_blanco(it->second));
                    adjuntos.push_back({rgb.data(), rgb.size(), it->second.width, it->second.height,
                                        size_t(it->second.width) * 3, false, 0, 0});
                    ids_usados.push_back(v.str());
                    continue;
                }
                adjuntos.push_back({it->second.pixels.data(),
                                    it->second.pixels.size(),
                                    it->second.width, it->second.height,
                                    it->second.stride, it->second.audio,
                                    it->second.sample_rate, it->second.channels});
                ids_usados.push_back(v.str());
            }
        }
        if (adjunto_malo) {
            emit_error(p.id, "unknown_attachment",
                       "adjunto inexistente o ya consumido",
                       antes, antes, session_capacity);
            continue;
        }

        InferenceSession::GenConfig gen;
        gen.temperature = temp;
        bool progress_requested = false;
        if (const auto* g = p.doc.get("generation")) {
            if (const auto* v = g->get("temperature"))
                gen.temperature = (float)v->num(gen.temperature);
            if (const auto* v = g->get("max_visible_tokens"))
                gen.max_visible_tokens = (int)v->num(gen.max_visible_tokens);
            if (const auto* v = g->get("max_thinking_tokens"))
                gen.max_thinking_tokens = (int)v->num(gen.max_thinking_tokens);
            if (const auto* v = g->get("prefill_progress"))
                progress_requested = v->boo(false);
            if (const auto* v = g->get("preformatted"))
                gen.preformatted = v->boo(false);
            if (const auto* v = g->get("reuse_prefix"))
                gen.reuse_prefix = v->boo(false);
            if (const auto* v = g->get("close_turn"))
                gen.close_turn = v->boo(true);
            if (const auto* v = g->get("thinking_open"))
                gen.thinking_open = v->boo(false);
            if (const auto* arr = g->get("stop_tokens"); arr && arr->is_array())
                for (const auto& v : *arr->array) gen.stop_tokens.push_back(v.str());
            if (const auto* arr = g->get("greedy_after_tokens"); arr && arr->is_array())
                for (const auto& v : *arr->array) gen.greedy_after_tokens.push_back(v.str());
        }

        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            g_cancelar.store(false);
            g_turno_activo = p.id;
            g_sesion_generando = sid;
        }
        if (progress_requested) emit("{\"type\":\"turn_started\",\"request_id\":\"" +
                                     json_escape(p.id) + "\"}");

        std::string acumulado;
        InferenceSession::TurnStats st;
        InferenceSession::FinishReason reason;
        std::string code;

        auto on_text = [&](const std::string& chunk) {
            acumulado += chunk;
            emit("{\"type\":\"text_delta\",\"request_id\":\"" + json_escape(p.id) +
                 "\",\"text\":\"" + json_escape(chunk) + "\"}");
        };
        auto on_think = [&](uint32_t n) {
            emit("{\"type\":\"thinking\",\"request_id\":\"" + json_escape(p.id) +
                 "\",\"tokens\":" + std::to_string(n) + "}");
        };

        auto on_prefill = [&](uint32_t tokens, double ms) {
            emit("{\"type\":\"prefill\",\"request_id\":\"" + json_escape(p.id) +
                 "\",\"tokens\":" + std::to_string(tokens) +
                 ",\"ms\":" + std::to_string(ms) + "}");
        };

        std::string msg;
        InferenceSession::PrefillProgressCallback on_progress;
        if (progress_requested) on_progress = [&](uint32_t done, uint32_t total, double ms) {
            emit("{\"type\":\"prefill_progress\",\"request_id\":\"" + json_escape(p.id) +
                 "\",\"processed_tokens\":" + std::to_string(done) +
                 ",\"total_tokens\":" + std::to_string(total) +
                 ",\"ms\":" + std::to_string(ms) + "}");
        };
        InferenceSession* dueno = session.borrows_rings()
                                      ? sesiones.at(kSesionPorDefecto).get() : nullptr;
        bool ok = false;
        const uint64_t expertos_antes = session.expert_ram_reads();
        double anillos_ms = 0.0;
        const auto t_anillos = std::chrono::steady_clock::now();
        if (dueno && !dueno->save_rings()) {
            code = "engine_failure";
            msg = "no pude guardar el KV de la sesión principal";
        } else {
            // Quien toma prestado recupera los anillos de su turno anterior, que guardó
            // al acabarlo: con ellos su KV vuelve a valer y puede reaprovechar el prefijo
            // (las instrucciones del extractor de memoria de Hex, iguales cada vez). Antes
            // se vaciaba siempre, y con el Gemma 4 26B no se reaprovechaba nada. Sin
            // copia (primer turno, o no se pudo guardar), empieza vacía como antes.
            if (dueno && !session.restore_rings()) session.reset();
            anillos_ms += ms_desde(t_anillos);
            ok = session.run_turn(messages, adjuntos, gen, on_text,
                                  on_think, on_prefill, g_cancelar,
                                  &st, &reason, &code, &msg, on_progress);
            const auto t_devolver = std::chrono::steady_clock::now();
            // Los suyos, para su turno siguiente. Si no se pueden guardar, su KV no
            // sobrevivirá al turno del dueño: se vacía ya.
            if (dueno && !session.save_rings()) session.reset();
            // Sin los anillos el KV principal no sirve: se vacía y el adaptador
            // reenvía la conversación en su turno siguiente.
            if (dueno && !dueno->restore_rings()) dueno->reset();
            anillos_ms += ms_desde(t_devolver);
        }
        apuntar_peticion(sid, p.id, ok ? InferenceSession::finish_reason_name(reason) : "error",
                         std::chrono::duration<double, std::milli>(sacada - p.llegada).count(),
                         anillos_ms, ms_desde(sacada), st,
                         session.expert_ram_reads() - expertos_antes);
        if (ok && !(reason == InferenceSession::FinishReason::Cancelled &&
                    st.generated_tokens == 0)) {
            // Fallo/cancelación sin generación permiten reintentar el adjunto
            // sin volver a subir los píxeles.
            std::lock_guard<std::mutex> l(g_cola_mtx);
            for (const auto& id : ids_usados) g_adjuntos.erase(id);
        }
        // Las cancelaciones se confirman AQUÍ, con el estado real y ya sin
        // carrera: el turno ha terminado y sabemos si de verdad se canceló.
        std::deque<CancelPend> pendientes;
        std::string pausar;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            pendientes.swap(g_cancel_pend);
            g_turno_activo.clear();
            g_sesion_generando.clear();
            pausar.swap(g_pausa_pendiente);
        }
        for (const auto& c : pendientes) {
            const bool aplico = (c.objetivo == p.id) &&
                                reason == InferenceSession::FinishReason::Cancelled;
            emit_result(c.id, aplico, st.cache_position_before,
                        st.cache_position, session_capacity);
        }

        if (!ok) {
            // Si ya emitió, el error debe traer texto, uso y tiempos: el
            // cliente ya pintó ese texto y su propia prueba lo exige.
            const std::string extra = acumulado.empty() ? "" :
                ",\"visible_text\":\"" + json_escape(acumulado) +
                "\",\"usage\":{\"prefill_tokens\":" + std::to_string(st.prefill_tokens) +
                ",\"generated_tokens\":" + std::to_string(st.generated_tokens) +
                ",\"thinking_tokens\":" + std::to_string(st.thinking_tokens) +
                "},\"timings\":{\"prefill_ms\":" + std::to_string(st.prefill_ms) +
                ",\"decode_ms\":" + std::to_string(st.decode_ms) +
                ",\"tokens_per_second\":0.0}";
            emit("{\"type\":\"error\",\"request_id\":\"" + json_escape(p.id) +
                 "\",\"code\":\"" + json_escape(code) +
                 "\",\"message\":\"" + json_escape(msg) + "\"," +
                 state_json(st.cache_position_before, st.cache_position,
                            session_capacity) + extra + "}");
            anunciar_pausa(pausar);
            continue;
        }

        emit("{\"type\":\"completed\",\"request_id\":\"" + json_escape(p.id) +
             "\",\"visible_text\":\"" + json_escape(acumulado) +
             "\",\"finish_reason\":\"" +
             InferenceSession::finish_reason_name(reason) +
             "\",\"usage\":{\"prefill_tokens\":" + std::to_string(st.prefill_tokens) +
             ",\"prefill_reused\":" + std::to_string(st.prefill_reused) +
             ",\"generated_tokens\":" + std::to_string(st.generated_tokens) +
             ",\"thinking_tokens\":" + std::to_string(st.thinking_tokens) +
             "},\"timings\":{\"prefill_ms\":" + std::to_string(st.prefill_ms) +
             ",\"queue_ms\":" + std::to_string(st.queue_ms) +
             ",\"first_token_ms\":" + std::to_string(st.first_token_ms) +
             ",\"decode_ms\":" + std::to_string(st.decode_ms) +
             ",\"tokens_per_second\":" +
             std::to_string(st.decode_ms > 0
                 ? st.generated_tokens * 1000.0 / st.decode_ms : 0.0) +
             "}," + state_json(st.cache_position_before, st.cache_position,
                               session_capacity) + "}");

        // AHORA sí está pausada: run_turn ha vuelto y su terminal ya salió.
        // El orden que ve quien lee la traza es el orden de lo que pasó:
        //   ... text_delta A · completed A: cancelled · session_paused A ...
        anunciar_pausa(pausar);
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
