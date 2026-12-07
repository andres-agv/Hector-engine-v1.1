// Sesiones de helios_runtime sobre unos mismos pesos.
//
// Héctor ofrece sesiones GENÉRICAS: no sabe que unas son chats y otras
// cualquier otra cosa. Las secundarias se turnan los anillos (el KV de las
// capas de ventana) con la principal: antes de su turno se guarda el de la
// principal y se recupera el suyo, y al acabar al revés.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "inference_session.hpp"

namespace helios::runtime {

class Sesiones {
public:
    explicit Sesiones(std::shared_ptr<Model> pesos);

    // La sesión `id`; si no existe la crea (y anuncia `session_opened`).
    // nullptr si no se pudo abrir.
    InferenceSession* abrir(const std::string& id, uint32_t capacity = 0);
    // La sesión `id` si ya existe, sin crearla.
    InferenceSession* buscar(const std::string& id);
    void cerrar(const std::string& id);

    // Ejecuta `turno` sobre `session`. Si la sesión toma prestados los anillos de
    // la principal, los cambia antes y los devuelve después; el tiempo que cuesta
    // va a `anillos_ms`. Devuelve lo que devuelva `turno`, o false con `code` y
    // `msg` si no pudo guardar el KV de la principal.
    bool turno_con_anillos(InferenceSession& session, const std::function<bool()>& turno,
                           double* anillos_ms, std::string* code, std::string* msg);

private:
    std::shared_ptr<Model> pesos_;
    // `unique_ptr` porque InferenceSession no es copiable y el mapa tiene que
    // poder crecer sin invalidar nada.
    std::map<std::string, std::unique_ptr<InferenceSession>> sesiones_;
};

}  // namespace helios::runtime
