// Las respuestas en varios mensajes, cada uno con su destinatario (Muse Glimmer).
//
// El modelo no abre y cierra el razonamiento con dos marcas: escribe mensajes enteros,
//
//     <|start|>assistant to=self<|message|>…<|eom|><|start|>assistant to=user<|message|>…<|eot|>
//
// y el destinatario dice qué es cada uno: `self` es razonamiento; `user`, `commentary` y los nombres de
// herramienta, lo que se entrega. Esto sigue las cabeceras token a token: dice cuáles no son texto y, al acabar una,
// a quién va el mensaje que empieza.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

struct ChannelTokens {
    int32_t start = -1, message = -1, end_message = -1;   // -1: el modelo no escribe así
    std::string reasoning;                                // el destinatario del razonamiento
    bool active() const { return start >= 0; }
};

class MessageChannels {
public:
    enum class Kind {
        Body,         // un token del mensaje
        Header,       // de una cabecera o de un cierre: entra al KV, pero no es texto
        ToSelf,       // el que acaba la cabecera de un razonamiento
        ToOthers,     // el que acaba la de cualquier otro mensaje
    };

    // `prompt`: el turno puede empezar a mitad de una cabecera (el prompt acaba en «<|start|>assistant»).
    MessageChannels(const ChannelTokens& tokens, const std::vector<int32_t>& prompt) : t_(tokens) {
        if (!t_.active()) return;
        for (size_t i = prompt.size(); i-- > 0;) {
            if (prompt[i] == t_.message) return;
            if (prompt[i] == t_.start) {
                header_ = true;
                return;
            }
        }
    }

    Kind feed(int32_t token, const std::string& piece) {
        if (!t_.active()) return Kind::Body;
        if (token == t_.start) {
            header_ = true;
            text_.clear();
            return Kind::Header;
        }
        if (token == t_.end_message) return Kind::Header;
        if (!header_) return Kind::Body;
        if (token != t_.message) {
            text_ += piece;
            return Kind::Header;
        }
        header_ = false;
        const size_t to = text_.find("to=");
        const std::string who = to == std::string::npos ? std::string() : text_.substr(to + 3);
        text_.clear();
        return who == t_.reasoning ? Kind::ToSelf : Kind::ToOthers;
    }

    bool in_header() const { return header_; }

private:
    ChannelTokens t_;
    bool header_ = false;
    std::string text_;
};

}  // namespace helios
