"""El protocolo de helios_runtime en lo que no depende del modelo: líneas rotas, adjuntos que no
cuadran, sesiones que no existen, arranque fallido y apagado. Vale cualquier HNF de texto; solo
se genera en la parte del apagado, y ahí no se mira el texto.

    python tests/test_runtime_protocolo.py build/helios_runtime modelo.hnf

Lo que comprueba:
- Una línea que no es JSON recibe `malformed_json` y el runtime sigue atendiendo.
- Un adjunto mayor que el tope (300 MiB) se rechaza y sus bytes se tiran: la petición siguiente se
  contesta. Antes esos bytes se leían como líneas y el cliente se quedaba esperando.
- `status`, `reset`, `chat_template` y `session_close` sobre una sesión que no existe dan
  `unknown_session` sin abrirla (no llega `session_opened`). `session_open` sí la abre.
- `shutdown` con una sesión que no existe apaga igual.
- Un adjunto cuya entrada se corta a medias se rechaza; antes se daba por bueno, relleno de ceros.
- Un modelo que no carga deja una línea `load_failed` en stdout y sale con código 1.
- `shutdown` con `immediate` cancela el turno en curso, contesta `shutting_down` a lo que estaba
  en la cola y apaga; sin `immediate`, el turno se termina antes de apagar.
"""
import json
import subprocess
import sys
import time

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


def turno_largo(rid):
    return {"type": "turn", "request_id": rid,
            "messages": [{"role": "user", "content": "Cuenta del 1 al 400, un número por línea, sin saltarte ninguno."}],
            "generation": {"temperature": 0, "max_visible_tokens": 1200, "max_thinking_tokens": 0}}


def hasta_el_cierre(rt):
    """Los eventos que quedan hasta que el runtime cierra su salida."""
    events = []
    for raw in rt.proc.stdout:
        events.append(json.loads(raw.decode("utf-8", "replace")))
    return events


def apagado(exe, model):
    # Inmediato: el turno se corta, lo de la cola no se atiende.
    rt = Runtime(exe, model)
    rt.raw((json.dumps(turno_largo("largo")) + "\n").encode("utf-8"))
    while rt.event()["type"] != "text_delta":
        pass
    start = time.monotonic()
    rt.raw((json.dumps({"type": "status", "request_id": "cola"}) + "\n" +
            json.dumps({"type": "shutdown", "request_id": "ya", "immediate": True}) + "\n").encode("utf-8"))
    events = hasta_el_cierre(rt)
    check(rt.proc.wait(timeout=60) == 0, "el apagado inmediato no termina con código 0")
    took = time.monotonic() - start
    done = [e for e in events if e.get("request_id") == "largo" and e["type"] == "completed"]
    check(done and done[0]["finish_reason"] == "cancelled", f"el turno en curso no se canceló: {done}")
    check(done[0]["usage"]["generated_tokens"] < 1200, "el turno se generó entero antes de apagar")
    queued = [e for e in events if e.get("request_id") == "cola"]
    check(queued and queued[0]["type"] == "error" and queued[0]["code"] == "shutting_down",
          f"lo que estaba en la cola no se contestó con shutting_down: {queued}")
    check(events and events[-1].get("request_id") == "ya" and events[-1]["type"] == "result",
          f"el último evento no es el result del shutdown: {events[-1:]}")

    # Normal: el turno se termina y luego apaga. Corto, para no esperar.
    rt = Runtime(exe, model)
    short = turno_largo("corto")
    short["generation"]["max_visible_tokens"] = 24
    rt.raw((json.dumps(short) + "\n" + json.dumps({"type": "shutdown", "request_id": "fin"}) + "\n").encode("utf-8"))
    events = hasta_el_cierre(rt)
    check(rt.proc.wait(timeout=60) == 0, "el apagado normal no termina con código 0")
    done = [e for e in events if e.get("request_id") == "corto" and e["type"] == "completed"]
    check(done and done[0]["finish_reason"] != "cancelled", f"un shutdown normal cortó el turno: {done}")
    return took


def main():
    exe, model = sys.argv[1:3]

    # Un modelo que no existe: una línea `load_failed` y código 1.
    bad_load = subprocess.run([exe, "--model", model + ".no-existe"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=120)
    lines = [json.loads(line) for line in bad_load.stdout.decode("utf-8", "replace").splitlines() if line.strip()]
    check(bad_load.returncode == 1, f"un modelo que no carga sale con código {bad_load.returncode}")
    check(len(lines) == 1 and lines[0]["type"] == "load_failed" and lines[0]["message"],
          f"un modelo que no carga no deja un load_failed: {lines}")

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

    took = apagado(exe, model)

    print("PASS RuntimeProtocolTest: carga fallida, línea rota, adjunto demasiado grande, sesiones que no "
          f"existen, adjunto cortado y apagado (inmediato en {took:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
