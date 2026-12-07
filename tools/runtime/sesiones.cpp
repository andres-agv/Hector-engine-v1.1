#include "sesiones.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "cola.hpp"
#include "registro.hpp"
#include "salida.hpp"

namespace helios::runtime {

Sesiones::Sesiones(std::shared_ptr<Model> pesos) : pesos_(std::move(pesos)) {}

InferenceSession* Sesiones::abrir(const std::string& id, uint32_t capacity) {
    auto it = sesiones_.find(id);
    if (it != sesiones_.end()) return it->second.get();
    auto nueva = std::make_unique<InferenceSession>();
    std::string e;
    // Las sesiones secundarias se turnan los anillos con la principal.
    InferenceSession* dueno = nullptr;
    if (id != kSesionPorDefecto && !getenv("HELIOS_ANILLO_PROPIO")) {
        dueno = sesiones_.at(kSesionPorDefecto).get();
    }
    if (!nueva->attach(pesos_, &e, capacity, dueno)) {
        std::fprintf(stderr, "[runtime] no pude abrir la sesión %s: %s\n",
                     id.c_str(), e.c_str());
        return nullptr;
    }
    emit("{\"type\":\"session_opened\",\"session\":\"" +
         json_escape(id) + "\"}");
    auto* raw = nueva.get();
    sesiones_.emplace(id, std::move(nueva));
    return raw;
}

InferenceSession* Sesiones::buscar(const std::string& id) {
    auto it = sesiones_.find(id);
    return it == sesiones_.end() ? nullptr : it->second.get();
}

void Sesiones::cerrar(const std::string& id) { sesiones_.erase(id); }

bool Sesiones::turno_con_anillos(InferenceSession& session, const std::function<bool()>& turno,
                                 double* anillos_ms, std::string* code, std::string* msg) {
    InferenceSession* dueno = session.borrows_rings()
                                  ? sesiones_.at(kSesionPorDefecto).get() : nullptr;
    bool ok = false;
    const auto t_anillos = std::chrono::steady_clock::now();
    if (dueno && !dueno->save_rings()) {
        *code = "engine_failure";
        *msg = "no pude guardar el KV de la sesión principal";
    } else {
        // Quien toma prestado recupera los anillos de su turno anterior, que guardó
        // al acabarlo: con ellos su KV vuelve a valer y puede reaprovechar el prefijo
        // (las instrucciones del extractor de memoria de Hex, iguales cada vez). Antes
        // se vaciaba siempre, y con el Gemma 4 26B no se reaprovechaba nada. Sin
        // copia (primer turno, o no se pudo guardar), empieza vacía como antes.
        if (dueno && !session.restore_rings()) session.reset();
        *anillos_ms += ms_desde(t_anillos);
        ok = turno();
        const auto t_devolver = std::chrono::steady_clock::now();
        // Los suyos, para su turno siguiente. Si no se pueden guardar, su KV no
        // sobrevivirá al turno del dueño: se vacía ya.
        if (dueno && !session.save_rings()) session.reset();
        // Sin los anillos el KV principal no sirve: se vacía y el adaptador
        // reenvía la conversación en su turno siguiente.
        if (dueno && !dueno->restore_rings()) dueno->reset();
        *anillos_ms += ms_desde(t_devolver);
    }
    return ok;
}

}  // namespace helios::runtime
