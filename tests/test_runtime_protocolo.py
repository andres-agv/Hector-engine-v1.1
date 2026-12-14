"""El protocolo de helios_runtime en lo que no depende del modelo: líneas rotas, adjuntos que no
cuadran y sesiones que no existen. Vale cualquier HNF de texto; no se genera ni un token.

    python tests/test_runtime_protocolo.py build/helios_runtime modelo.hnf

Lo que comprueba:
- Una línea que no es JSON recibe `malformed_json` y el runtime sigue atendiendo.
- Un adjunto mayor que el tope (300 MiB) se rechaza y sus bytes se tiran: la petición siguiente se
  contesta. Antes esos bytes se leían como líneas y el cliente se quedaba esperando.
- `status`, `reset`, `chat_template` y `session_close` sobre una sesión que no existe dan
  `unknown_session` sin abrirla (no llega `session_opened`). `session_open` sí la abre.
- `shutdown` con una sesión que no existe apaga igual.
- Un adjunto cuya entrada se corta a medias se rechaza; antes se daba por bueno, relleno de ceros.
"""
import json
import subprocess
import sys

TOPE = 300 * 1024 * 1024


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class Runtime:
    def __init__(self, exe, model):
        self.proc = subprocess.Popen([exe, "--model", model, "--ctx", "2048"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seen = []
        check(self.event()["type"] == "ready", "el primer evento no es ready")
        check(self.event()["type"] == "session_opened", "no se abrió la sesión por defecto")

    def event(self):
        raw = self.proc.stdout.readline()
        check(raw, "el runtime se cerró antes de contestar")
        event = json.loads(raw.decode("utf-8", "replace"))
        self.seen.append(event)
        return event

    def raw(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def ask(self, request):
        """Manda la petición y devuelve su evento terminal."""
        self.raw((json.dumps(request) + "\n").encode("utf-8"))
        while True:
            event = self.event()
            if event.get("request_id") == request["request_id"] and event["type"] in ("result", "error"):
                return event


def main():
    exe, model = sys.argv[1:3]

    rt = Runtime(exe, model)
    rt.raw(b"esto no es json\n")
    bad = rt.event()
    check(bad["type"] == "error" and bad["code"] == "malformed_json", f"línea rota: {bad}")
    check(rt.ask({"type": "status", "request_id": "s0"})["type"] == "result", "tras una línea rota no atiende")

    # Demasiado grande: cabecera y, detrás, todos sus bytes. Lleva saltos de línea dentro para
    # que, si se leyeran como texto, salieran miles de líneas rotas.
    size = TOPE + 4096
    rt.raw((json.dumps({"type": "attachment", "request_id": "big", "kind": "rgb8", "width": 1024,
                        "height": size // 3072, "stride": 3072, "bytes": size}) + "\n").encode())
    block = (b"\n{" + b"x" * 62) * 16384
    sent = 0
    while sent < size:
        part = block[:min(len(block), size - sent)]
        rt.proc.stdin.write(part)
        sent += len(part)
    rt.proc.stdin.write(b"\n")
    rt.proc.stdin.flush()
    big = rt.event()
    check(big.get("request_id") == "big" and big["type"] == "error" and big["code"] == "invalid_attachment",
          f"adjunto demasiado grande: {big}")
    after = rt.ask({"type": "status", "request_id": "s1"})
    check(after["type"] == "result", f"tras el adjunto grande no atiende: {after}")
    check(not any(e.get("code") == "malformed_json" for e in rt.seen[3:]),
          "los bytes del adjunto rechazado se leyeron como líneas")

    # Sesiones que no existen.
    opened = sum(e["type"] == "session_opened" for e in rt.seen)
    for kind in ("status", "reset", "chat_template", "session_close"):
        reply = rt.ask({"type": kind, "request_id": "u-" + kind, "session": "fantasma"})
        check(reply["type"] == "error" and reply["code"] == "unknown_session", f"{kind} en una sesión que no existe: {reply}")
    check(sum(e["type"] == "session_opened" for e in rt.seen) == opened, "una consulta abrió la sesión que no existía")
    check(rt.ask({"type": "nada", "request_id": "u-x", "session": "fantasma"})["code"] == "unknown_request",
          "un tipo desconocido no se llama unknown_request")
    check(rt.ask({"type": "session_open", "request_id": "o1", "session": "aux", "max_seq_len": 1024})["type"] == "result",
          "session_open no abre")
    check(rt.ask({"type": "status", "request_id": "s2", "session": "aux"})["model_state"]["max_seq_len"] == 1024,
          "la sesión abierta no informa su capacidad")
    check(rt.ask({"type": "session_close", "request_id": "c1", "session": "aux"})["type"] == "result", "session_close no cierra")
    check(rt.ask({"type": "status", "request_id": "s3", "session": "aux"})["code"] == "unknown_session",
          "la sesión cerrada sigue contestando")
    check(rt.ask({"type": "shutdown", "request_id": "fin", "session": "fantasma"})["type"] == "result",
          "shutdown con una sesión que no existe no contesta")
    check(rt.proc.wait(timeout=120) == 0, "shutdown con una sesión que no existe no apaga")

    # Entrada cortada a media carga.
    rt = Runtime(exe, model)
    rt.raw((json.dumps({"type": "attachment", "request_id": "half", "kind": "rgb8", "width": 4, "height": 4,
                        "stride": 12, "bytes": 48}) + "\n").encode() + b"\x01" * 10)
    rt.proc.stdin.close()
    half = rt.event()
    check(half.get("request_id") == "half" and half["type"] == "error" and half["code"] == "invalid_attachment",
          f"un adjunto cortado a medias se dio por bueno: {half}")
    rt.proc.wait(timeout=120)

    print("PASS RuntimeProtocolTest: línea rota, adjunto demasiado grande, sesiones que no existen, "
          "apagado y adjunto cortado")
    return 0


if __name__ == "__main__":
    sys.exit(main())
