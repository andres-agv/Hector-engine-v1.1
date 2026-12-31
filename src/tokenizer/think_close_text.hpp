// El cierre del razonamiento, buscado en el texto.
//
// El motor da el razonamiento por cerrado cuando el modelo saca el token de la marca (`</think>`).
// Pero en algunos tokenizers esa marca es un token añadido que no es especial (MiniCPM5), y el
// modelo puede escribirla también con trozos corrientes («</», «think», «>»). El cliente la ve en el
// texto y pasa a la respuesta; si el motor no la ve, sigue descontando la respuesta del presupuesto
// de razonamiento y, al agotarlo, mete su frase de cierre en mitad de lo que el usuario lee.
// Esto mira el texto de los tokens conforme salen y avisa cuando la marca acaba de completarse.
#pragma once

#include <string>

namespace helios {

class ThinkCloseText {
public:
    explicit ThinkCloseText(std::string mark) : mark_(std::move(mark)) {}

    // El texto de un token más. true si con él la marca queda escrita entera.
    bool feed(const std::string& piece) {
        if (mark_.empty()) return false;
        tail_ += piece;
        if (tail_.find(mark_) != std::string::npos) {
            tail_.clear();
            return true;
        }
        // Basta con guardar lo que aún puede ser el principio de la marca.
        if (tail_.size() >= mark_.size()) tail_.erase(0, tail_.size() - (mark_.size() - 1));
        return false;
    }

    void reset() { tail_.clear(); }

private:
    std::string mark_, tail_;
};

}  // namespace helios
