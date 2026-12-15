"""Velocidad de decode de un modelo de texto, para compararla siempre igual.

    python tools/medir_velocidad.py <helios_runtime> <modelo.hnf> [--ctx auto] [--delante 0] [--tiradas 4] [--tokens 200]

Imprime los tok/s de cada tirada, la ventana y los tokens que el turno lleva delante. Cada tirada
vacía la sesión y repite el mismo turno a temperatura 0.

Cómo leerlo:
- Las dos primeras tiradas no valen: una gráfica de portátil arranca en ahorro de energía y tarda
  en subir de marcha (el Qwen 3.5 9B da 43-46 tok/s en ahorro y 64-65 en caliente). Se mira de la
  tercera en adelante, y si las cuatro salen bajas se repite.
- --delante N pone unas N palabras de contexto antes de la pregunta. Un cliente como Hex mete entre
  2000 y 4000 tokens (instrucciones, herramientas, memoria): para comparar con lo que ve un
  usuario hay que medir con contexto, no con la sesión vacía.
- Una respuesta corta marca menos tok/s que una larga: el arranque de cada turno pesa más. Por eso
  se generan 200 tokens.
- Para comparar dos motores, alternarlos (uno, otro, uno, otro), no medir uno entero y luego otro.
"""
import argparse
import json
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motor")
    parser.add_argument("modelo")
    parser.add_argument("--ctx", default="auto")
    parser.add_argument("--delante", type=int, default=0, help="palabras de contexto antes de la pregunta")
    parser.add_argument("--tiradas", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=200)
    args = parser.parse_args()

    proceso = subprocess.Popen([args.motor, "--model", args.modelo, "--ctx", args.ctx], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    listo = json.loads(proceso.stdout.readline())
    if listo.get("type") != "ready":
        print("no carga:", listo.get("message", listo))
        return 1

    def pedir(peticion, finales):
        proceso.stdin.write((json.dumps(peticion) + "\n").encode("utf-8"))
        proceso.stdin.flush()
        while True:
            evento = json.loads(proceso.stdout.readline())
            if evento.get("request_id") == peticion["request_id"] and evento["type"] in finales:
                return evento

    relleno = " ".join(f"La regla {i} del asistente dice que hay que contestar con calma y sin inventar nada."
                       for i in range(args.delante // 15))
    pregunta = "Escribe una historia larga sobre un zorro que aprende a programar."
    velocidades, delante = [], 0
    for tirada in range(args.tiradas):
        pedir({"type": "reset", "request_id": f"z{tirada}"}, ("result", "error"))
        fin = pedir({"type": "turn", "request_id": f"t{tirada}",
                     "messages": [{"role": "user", "content": (relleno + "\n\n" if relleno else "") + pregunta}],
                     "generation": {"temperature": 0, "max_visible_tokens": args.tokens, "max_thinking_tokens": 0}},
                    ("completed", "error"))
        if fin["type"] == "error":
            print("falla:", fin.get("code"), fin.get("message"))
            return 1
        velocidades.append(fin["timings"]["tokens_per_second"])
        delante = fin["usage"]["prefill_tokens"] + fin["usage"].get("prefill_reused", 0)
    pedir({"type": "shutdown", "request_id": "fin"}, ("result",))
    proceso.wait(timeout=120)
    print(f"ventana {listo['model']['max_seq_len']}, {delante} tokens delante: "
          + " ".join(f"{v:.1f}" for v in velocidades) + " tok/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
