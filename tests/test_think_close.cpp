// ThinkCloseText: el cierre del razonamiento escrito con trozos corrientes en vez de con su token.
// Sin modelo. El caso es el de MiniCPM5 en un turno largo con herramientas (2026-12-20): el motor no
// veía el cierre, seguía descontando la respuesta del presupuesto de razonamiento y metía su frase
// de cierre en mitad de lo que el usuario leía.
#include "think_close_text.hpp"

#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// Devuelve en qué trozo (desde 0) se completa la marca, o -1.
int closes_at(helios::ThinkCloseText& watch, std::initializer_list<const char*> pieces) {
    int at = 0;
    for (const char* piece : pieces) {
        if (watch.feed(piece)) return at;
        ++at;
    }
    return -1;
}

}  // namespace

int main() {
    try {
        using helios::ThinkCloseText;
        {
            ThinkCloseText w("</think>");
            require(closes_at(w, {"Voy", " a", " mirar", ".\n", "</", "think", ">", "\n\n", "El"}) == 6,
                    "la marca en tres trozos se completa en el tercero");
        }
        {
            ThinkCloseText w("</think>");
            require(closes_at(w, {"listo.</th", "ink>\n\nEl proyecto"}) == 1, "la marca pegada a otro texto");
            require(closes_at(w, {"ink>"}) == -1, "tras cerrar no queda resto de la marca anterior");
        }
        {
            ThinkCloseText w("</think>");
            require(closes_at(w, {"</", "think", " sin cerrar", ">", "<", "/think>"}) == 5,
                    "un principio de marca que se rompe no cierra; la siguiente entera, sí");
            require(closes_at(w, {"<think>", "think>", "</thin", "k"}) == -1, "la apertura y los trozos sueltos no cierran");
        }
        {
            ThinkCloseText w("</think>");
            require(closes_at(w, {"</"}) == -1, "medio cierre");
            w.reset();
            require(closes_at(w, {"think>"}) == -1, "reset olvida lo que llevaba");
        }
        {
            ThinkCloseText none("");
            require(closes_at(none, {"</think>"}) == -1, "sin marca no cierra nada");
        }
        {
            // Texto largo antes de la marca: solo se guarda la cola.
            ThinkCloseText w("</think>");
            for (int i = 0; i < 10000; ++i) require(!w.feed("palabra "), "texto corriente");
            require(w.feed("</think>"), "la marca entera tras mucho texto");
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "PASS: el cierre del razonamiento se reconoce en el texto" << std::endl;
    return 0;
}
