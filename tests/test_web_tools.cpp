// Herramientas web de helios_server: lo que se puede comprobar sin red.
//
// La parte delicada es qué direcciones se dejan alcanzar. La URL la escribe el
// modelo, a veces copiándola de una página: no puede servir para leer el router
// de casa ni un servicio de la propia máquina.

#include <cstdio>
#include <string>

#include "../tools/web_tools.hpp"

using namespace helios::web_tools;

namespace {

int fallos = 0;

void check(bool ok, const char* nombre, const std::string& detalle = {}) {
    std::printf("  %-58s %s%s\n", nombre, ok ? "OK" : "MAL",
                (ok || detalle.empty()) ? "" : ("  <- " + detalle).c_str());
    if (!ok) fallos++;
}

uint32_t v4(int a, int b, int c, int d) {
    return (uint32_t(a) << 24) | (uint32_t(b) << 16) | (uint32_t(c) << 8) | uint32_t(d);
}

bool v6_public(const char* text) {
    unsigned char raw[16] = {0};
    return inet_pton(AF_INET6, text, raw) == 1 && public_v6(raw);
}

bool url_ok(const std::string& raw, Url* url = nullptr) {
    Url local;
    std::string error;
    return parse_url(raw, url ? url : &local, &error);
}

}  // namespace

int main() {
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    std::printf("URL\n");
    Url url;
    check(url_ok("https://example.com/a/b?c=d#frag", &url) && url.text() == "https://example.com/a/b?c=d",
          "https normal, sin fragmento", url.text());
    check(url_ok("HTTP://Example.COM", &url) && url.text() == "http://example.com/", "esquema y host en minúsculas");
    check(url_ok("https://example.com:443/x", &url) && url.text() == "https://example.com/x", "puerto estándar");
    check(!url_ok("https://example.com:8443/"), "otro puerto, rechazado");
    check(!url_ok("ftp://example.com/"), "ftp, rechazado");
    check(!url_ok("file:///etc/passwd"), "file, rechazado");
    check(!url_ok("https://user:pass@example.com/"), "credenciales, rechazadas");
    check(!url_ok("https://example.com@127.0.0.1/"), "host disfrazado con @, rechazado");
    check(!url_ok("https://[::1]/"), "IPv6 literal, rechazada");
    check(!url_ok("https:///sin-host"), "sin host, rechazada");
    check(url_ok("https://example.com/a b\"c\\d{e}", &url) &&
          url.rest == "/a%20b%22c%5Cd%7Be%7D", "comillas, barras y llaves codificadas", url.rest);
    check(url_ok("https://es.wikipedia.org/wiki/Espa\xC3\xB1" "a", &url) &&
          url.rest == "/wiki/Espa%C3%B1" "a", "no ASCII codificado", url.rest);

    std::printf("Direcciones\n");
    check(public_v4(v4(93, 184, 216, 34)), "IPv4 pública");
    check(!public_v4(v4(127, 0, 0, 1)), "127.0.0.1");
    check(!public_v4(v4(10, 1, 2, 3)), "10/8");
    check(!public_v4(v4(172, 16, 0, 1)) && !public_v4(v4(172, 31, 255, 255)) && public_v4(v4(172, 32, 0, 1)), "172.16/12");
    check(!public_v4(v4(192, 168, 1, 1)), "192.168/16");
    check(!public_v4(v4(169, 254, 169, 254)), "169.254/16 (metadatos de nube)");
    check(!public_v4(v4(100, 64, 0, 1)), "100.64/10");
    check(!public_v4(v4(0, 0, 0, 0)) && !public_v4(v4(255, 255, 255, 255)) && !public_v4(v4(224, 0, 0, 1)), "0, difusión y multidifusión");
    check(v6_public("2606:4700::6810:84e5"), "IPv6 pública");
    check(!v6_public("::1") && !v6_public("::"), "::1 y ::");
    check(!v6_public("fe80::1") && !v6_public("fc00::1") && !v6_public("fd12:3456::1"), "enlace local y ULA");
    check(!v6_public("::ffff:127.0.0.1") && !v6_public("::ffff:192.168.1.1"), "IPv4 privada mapeada");
    check(v6_public("::ffff:93.184.216.34"), "IPv4 pública mapeada");
    check(!v6_public("64:ff9b::7f00:1"), "NAT64 hacia 127.0.0.1");

    std::printf("Resolución\n");
    std::string address, error;
    Url local;
    check(url_ok("http://localhost/", &local) && !resolve_public(local, &address, &error), "localhost, rechazado", error);
    check(url_ok("http://127.0.0.1/", &local) && !resolve_public(local, &address, &error), "127.0.0.1 literal, rechazada", error);
    check(url_ok("http://192.168.1.1/", &local) && !resolve_public(local, &address, &error), "192.168.1.1 literal, rechazada", error);
    check(url_ok("http://2130706433/", &local) && !resolve_public(local, &address, &error), "127.0.0.1 como entero, rechazada", error);

    std::printf("HTML\n");
    const std::string page =
        "<html><head><title>Uno &amp; dos</title><style>p{color:red}</style></head><body>"
        "<nav><a href='/'>Inicio</a></nav><script>var a = '<p>no</p>';</script>"
        "<h1>T&iacute;tulo</h1><p>Hola&nbsp;<b>mundo</b>, 2 &lt; 3 y &#8364; &#x41;.</p>"
        "<!-- <p>comentario</p> --><div title=\"a > b\">Otra   l&iacute;nea</div>"
        "<footer>pie</footer></body></html>";
    const std::string text = html_to_text(page);
    check(text == "T\xC3\xADtulo\n\nHola mundo, 2 < 3 y \xE2\x82\xAC A.\n\nOtra l\xC3\xADnea", "texto de una página", text);
    check(html_title(page) == "Uno & dos", "título", html_title(page));
    check(valid_utf8("a\xFF" "b\xC3") == "a\xEF\xBF\xBD" "b\xEF\xBF\xBD", "UTF-8 roto, sustituido");
    check(valid_utf8(std::string("a\0b\x01" "c", 5)) == "abc", "caracteres de control, fuera");
    check(latin1_to_utf8("a\xF1o \x80") == "a\xC3\xB1o \xE2\x82\xAC", "latin-1 y windows-1252");
    check(clipped("a\xC3\xB1o", 2) == "a", "corte sin partir un carácter");

    std::printf("Buscador\n");
    const std::string results =
        "<div class=\"result\"><a rel=\"nofollow\" class=\"result__a\" "
        "href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=x\">Primer <b>resultado</b></a>"
        "<a class=\"result__snippet\" href=\"x\">Un <b>resumen</b> corto</a></div>"
        "<div class=\"result\"><a class=\"result__a\" href=\"https://duckduckgo.com/y.js?ad=1\">Anuncio</a></div>"
        "<div class=\"result\"><a class=\"result__a\" href=\"https://example.org/\">Segundo</a></div>";
    const std::vector<SearchItem> items = parse_search(results);
    check(items.size() == 2, "dos resultados, sin el anuncio", std::to_string(items.size()));
    check(items.size() == 2 && items[0].title == "Primer resultado" && items[0].url == "https://example.com/a?b=1" &&
          items[0].snippet == "Un resumen corto", "redirector deshecho, título y resumen",
          items.empty() ? "" : items[0].url);
    check(items.size() == 2 && items[1].url == "https://example.org/" && items[1].snippet.empty(), "resultado sin resumen");

    std::printf("Configuración de curl\n");
    check(curl_quoted("a\"b\\c\nd") == "\"a\\\"b\\\\c d\"", "comillas, barras y saltos", curl_quoted("a\"b\\c\nd"));

    std::printf(fallos ? "\n%d fallos\n" : "\ntodo bien\n", fallos);
    return fallos ? 1 : 0;
}
