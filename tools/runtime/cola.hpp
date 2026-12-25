// Cola de peticiones de helios_runtime y estado compartido con el hilo lector.
//
// El lector (hilo_lector) parsea stdin, guarda adjuntos y señala cancelaciones;
// el hilo dueño saca peticiones de g_cola y es el único que toca las sesiones.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "../../src/mini_json.hpp"

namespace helios::runtime {

namespace mj = helios::mini_json;

struct Peticion {
    std::string tipo, id;
    mj::Value doc;
    std::chrono::steady_clock::time_point llegada;   // cuándo entró en la cola
};

extern std::mutex g_cola_mtx;
extern std::deque<Peticion> g_cola;
extern std::atomic<bool> g_cerrar;
extern std::atomic<bool> g_cancelar;
// `shutdown` con `immediate: true`: el turno en curso se cancela y lo que quede en la cola
// se contesta con `shutting_down` sin atenderlo.
extern std::atomic<bool> g_apagar_ya;
extern std::string g_turno_activo;          // protegido por g_cola_mtx
extern std::string g_sesion_generando;      // sesión del turno en vuelo; misma cerradura
extern std::string g_pausa_pendiente;       // sesión a la que hay que anunciar pausa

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
void anunciar_pausa(const std::string& sesion);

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
std::vector<uint8_t> rgb_sobre_blanco(const Adjunto& a);

extern std::map<std::string, Adjunto> g_adjuntos;   // protegido por g_cola_mtx

struct CancelPend { std::string id, objetivo; };
extern std::deque<CancelPend> g_cancel_pend;   // protegido por g_cola_mtx
extern std::atomic<bool> g_stdin_cerrado;

// Lee stdin hasta `shutdown` o EOF. `attachment`, `attachment_drop` y `cancel`
// se atienden aquí; lo demás va a g_cola.
void hilo_lector();

}  // namespace helios::runtime
