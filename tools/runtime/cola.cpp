#include "cola.hpp"

#include <cstdlib>
#include <iostream>

#include "platform.hpp"
#include "salida.hpp"

namespace helios::runtime {

std::mutex g_cola_mtx;
std::deque<Peticion> g_cola;
std::atomic<bool> g_cerrar{false};
std::atomic<bool> g_cancelar{false};
std::atomic<bool> g_apagar_ya{false};
std::string g_turno_activo;          // protegido por g_cola_mtx
std::string g_sesion_generando;      // sesión del turno en vuelo; misma cerradura
std::string g_pausa_pendiente;       // sesión a la que hay que anunciar pausa

// Solo el hilo dueño la llama, y solo cuando el turno ha terminado de verdad.
void anunciar_pausa(const std::string& sesion) {
    if (sesion.empty()) return;
    emit("{\"type\":\"session_paused\",\"session\":\"" +
         json_escape(sesion) + "\",\"reason\":\"switch\"}");
}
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
            bool entero = false;
            if (by > 0 && by <= kTope) {
                buf.resize((size_t)by);
                std::cin.read(reinterpret_cast<char*>(buf.data()), by);
                // Lo que de verdad llegó: si la entrada se cierra a medias, el
                // búfer ya tiene su tamaño y sin esto pasaría por entero,
                // relleno de ceros.
                entero = std::cin.gcount() == by;
                // Sin peek(): esperaría el siguiente byte y, si el cliente no
                // pone salto tras el payload, el adjunto nunca se confirmaría.
                // El salto opcional llega como línea vacía y el bucle la salta.
            } else if (by > kTope) {
                // Demasiado grande para guardarlo, pero sus bytes vienen igual
                // detrás de la cabecera: se tiran para que no se lean como
                // líneas JSON y el canal siga en su sitio.
                std::cin.ignore(by);
            }
            if (!geo_ok || !entero) {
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
                g_pausa_pendiente = g_sesion_generando;
                g_cancelar.store(true);
            }
        }

        // Un `shutdown` normal espera su turno en la cola: quien manda varias peticiones
        // seguidas y un `shutdown` al final quiere que se atiendan todas. Con `immediate`
        // se señala desde aquí, como `cancel`, para que el turno en curso pare ya.
        if (p.tipo == "shutdown" && p.doc.get("immediate") && p.doc.get("immediate")->boo(false)) {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            g_apagar_ya.store(true);
            if (!g_turno_activo.empty()) g_cancelar.store(true);
        }

        p.llegada = std::chrono::steady_clock::now();
        { std::lock_guard<std::mutex> l(g_cola_mtx); g_cola.push_back(p); }
        if (p.tipo == "shutdown") break;
    }
    g_stdin_cerrado.store(true);
}

}  // namespace helios::runtime
