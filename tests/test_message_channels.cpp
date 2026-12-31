// MessageChannelsTest: los mensajes con destinatario de Muse Glimmer (message_channels.hpp), sin modelo.
#include "message_channels.hpp"

#include <cstdio>
#include <string>
#include <vector>

using helios::ChannelTokens;
using helios::MessageChannels;
using Kind = MessageChannels::Kind;

namespace {

constexpr int32_t START = 100, MESSAGE = 101, END = 102;
const ChannelTokens TOKENS{START, MESSAGE, END, "self"};
bool ok = true;

void expect(bool condition, const char* what) {
    std::printf("%s %s\n", condition ? "ok  " : "FAIL", what);
    ok = ok && condition;
}

struct Piece { int32_t id; const char* text; };

std::vector<Kind> run(MessageChannels& channels, const std::vector<Piece>& pieces) {
    std::vector<Kind> out;
    for (const Piece& p : pieces) out.push_back(channels.feed(p.id, p.text));
    return out;
}

}  // namespace

int main() {
    {
        // El turno normal: el prompt acaba en «<|start|>assistant», razona y contesta.
        MessageChannels c(TOKENS, {START, 1, MESSAGE, 2, START, 3});
        expect(c.in_header(), "el prompt acaba a mitad de una cabecera");
        const auto k = run(c, {{4, " to"}, {5, "=self"}, {MESSAGE, ""}, {6, "pienso"}, {END, ""}, {START, ""}, {3, "assistant"},
                               {4, " to"}, {7, "=user"}, {MESSAGE, ""}, {8, "Hola"}});
        expect(k == std::vector<Kind>{Kind::Header, Kind::Header, Kind::ToSelf, Kind::Body, Kind::Header, Kind::Header, Kind::Header,
                                      Kind::Header, Kind::Header, Kind::ToOthers, Kind::Body}, "razonar y contestar");
    }
    {
        // El prompt deja el mensaje abierto: lo que sale ya es texto.
        MessageChannels c(TOKENS, {START, 3, 4, 7, MESSAGE});
        expect(!c.in_header() && c.feed(8, "Hola") == Kind::Body, "mensaje abierto en el prompt");
    }
    {
        // Una herramienta que empieza como el razonamiento, y un nombre partido en trozos.
        MessageChannels c(TOKENS, {START, 3});
        expect(run(c, {{4, " to="}, {5, "self"}, {6, "_test.run"}, {MESSAGE, ""}}).back() == Kind::ToOthers, "self_test no es self");
        expect(run(c, {{START, ""}, {3, "assistant"}, {4, " to"}, {5, "=se"}, {6, "lf"}, {MESSAGE, ""}}).back() == Kind::ToSelf, "self en trozos");
        expect(run(c, {{START, ""}, {3, "assistant"}, {MESSAGE, ""}}).back() == Kind::ToOthers, "sin destinatario");
    }
    {
        MessageChannels c(ChannelTokens{}, {START, 3});
        expect(!c.in_header() && c.feed(START, "x") == Kind::Body, "los demás modelos no se enteran");
    }
    return ok ? 0 : 1;
}
