"""Batería de regresión: el mismo texto a temperatura 0 en cada modelo que haya en el equipo.

Antes de fusionar un cambio del motor se pasa con --guardar usando el motor de main, y después
con --comparar usando el motor nuevo. Cada modelo arranca en un proceso aparte, genera unos
tokens con dos indicaciones fijas y se compara con lo guardado. Un cambio en el orden de las
sumas puede desviar el texto al cabo de muchos tokens; eso sale como «se aparta en el carácter
N» para juzgarlo a mano. Un fallo de carga o un texto distinto desde el principio es una regresión.

    python tools/regresion_modelos.py --guardar  <helios_runtime> <carpeta_referencias>
    python tools/regresion_modelos.py --comparar <helios_runtime> <carpeta_referencias>

Si un modelo sale distinto, se repite hasta --intentos veces: si alguna repetición da el texto
guardado, el motor sigue sabiendo escribirlo y cuenta como igual. Hace falta con los motores
anteriores al 2026-12-14: sus hq3 elegían la geometría del GEMV midiendo tiempos al arrancar y
cada una sumaba en otro orden (el MiniCPM5 hq31e alternaba entre dos textos). Desde esa fecha
las geometrías suman igual y un modelo que varía de una ejecución a otra es algo que mirar.

Opciones: --modelos <carpeta> (por defecto %APPDATA%/Hex-core/models), --tokens N (200),
--solo <texto> (solo los modelos cuyo nombre lo contenga), --intentos N (3). Los modelos de imagen se saltan:
la imagen como entrada la prueba tools/prueba_release.py.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

INDICACIONES = [
    ("historia", "Escribe una historia larga sobre un zorro que aprende a programar."),
    ("tecnico", "Explain step by step how a hash table handles collisions, with a short C example."),
]
SALTAR = ("image", "flux")
ESPERA_CARGA_S = 900
ESPERA_TURNO_S = 900


def leer_linea(proceso, espera):
    """Una línea de la salida del motor, o None si se cierra o tarda más de la cuenta."""
    resultado = []
    hilo = threading.Thread(target=lambda: resultado.append(proceso.stdout.readline()), daemon=True)
    hilo.start()
    hilo.join(espera)
    if not resultado or not resultado[0]:
        return None
    return json.loads(resultado[0])


def generar(motor, modelo, tokens, registro):
    """Textos de cada indicación y tok/s, o (None, motivo) si el modelo no llega a responder."""
    with open(registro, "w", encoding="utf-8") as errores:
        proceso = subprocess.Popen([motor, "--model", str(modelo), "--ctx", "4096"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=errores)
        try:
            if leer_linea(proceso, ESPERA_CARGA_S) is None:
                return None, "no carga (mira " + str(registro) + ")"
            textos = {}
            for nombre, texto in INDICACIONES:
                peticion = {"type": "turn", "request_id": nombre, "session": nombre,
                            "messages": [{"role": "user", "content": texto}],
                            "generation": {"temperature": 0, "max_visible_tokens": tokens, "max_thinking_tokens": 0}}
                proceso.stdin.write((json.dumps(peticion) + "\n").encode())
                proceso.stdin.flush()
                while True:
                    evento = leer_linea(proceso, ESPERA_TURNO_S)
                    if evento is None:
                        return None, f"se corta en «{nombre}» (mira {registro})"
                    if evento.get("request_id") == nombre and evento.get("type") in ("completed", "error", "result"):
                        break
                if evento.get("type") == "error":
                    return None, f"error en «{nombre}»: {evento.get('message', evento)}"
                textos[nombre] = {"texto": evento.get("visible_text", ""),
                                  "tok_s": round(evento.get("timings", {}).get("tokens_per_second", 0.0), 2)}
            proceso.stdin.write(b'{"type": "shutdown", "request_id": "fin"}\n')
            proceso.stdin.flush()
            proceso.wait(timeout=60)
            return textos, None
        finally:
            if proceso.poll() is None:
                proceso.kill()


def primera_diferencia(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modo = p.add_mutually_exclusive_group(required=True)
    modo.add_argument("--guardar", action="store_true")
    modo.add_argument("--comparar", action="store_true")
    p.add_argument("motor")
    p.add_argument("referencias")
    p.add_argument("--modelos", default=str(Path(os.environ.get("APPDATA", "")) / "Hex-core" / "models"))
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--solo", default="")
    p.add_argument("--intentos", type=int, default=3)
    args = p.parse_args()

    referencias = Path(args.referencias)
    referencias.mkdir(parents=True, exist_ok=True)
    modelos = sorted(m for m in Path(args.modelos).glob("*.hnf")
                     if not any(s in m.name.lower() for s in SALTAR) and args.solo in m.name)
    if not modelos:
        print("no hay modelos de texto en", args.modelos)
        return 2

    fallos = 0
    for modelo in modelos:
        inicio = time.time()
        guardado = referencias / (modelo.stem + ".json")
        textos, problema = generar(args.motor, modelo, args.tokens, referencias / (modelo.stem + ".err"))
        segundos = time.time() - inicio
        if problema:
            fallos += 1
            print(f"FALLA     {modelo.name}: {problema}")
            continue
        velocidad = ", ".join(f"{n} {t['tok_s']} tok/s" for n, t in textos.items())
        if args.guardar:
            guardado.write_text(json.dumps({"tokens": args.tokens, "textos": textos}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
            print(f"GUARDADO  {modelo.name} ({velocidad}; {segundos:.0f} s)")
            continue
        if not guardado.exists():
            print(f"SIN REF   {modelo.name}: pasa antes --guardar")
            fallos += 1
            continue
        antes = json.loads(guardado.read_text(encoding="utf-8"))["textos"]

        def iguales(t):
            return all(antes.get(n, {}).get("texto", "") == v["texto"] for n, v in t.items())

        intento = 1
        while not iguales(textos) and intento < args.intentos:
            intento += 1
            otra, problema = generar(args.motor, modelo, args.tokens, referencias / (modelo.stem + ".err"))
            if problema:
                break
            if iguales(otra):
                textos = otra
        partes = []
        for nombre, ahora in textos.items():
            viejo = antes.get(nombre, {}).get("texto", "")
            i = primera_diferencia(viejo, ahora["texto"])
            partes.append(f"{nombre} igual" if i is None else f"{nombre} se aparta en el carácter {i} de {len(viejo)}")
        if iguales(textos):
            estado = "IGUAL    "
            if intento > 1:
                partes.append(f"al intento {intento}: este modelo varía de una ejecución a otra")
        else:
            estado = "DISTINTO "
            fallos += 1
            partes.append(f"en {intento} intentos")
        print(f"{estado} {modelo.name}: {'; '.join(partes)} ({velocidad}; {segundos:.0f} s)")
        if estado.startswith("DISTINTO"):
            for nombre, ahora in textos.items():
                viejo = antes.get(nombre, {}).get("texto", "")
                i = primera_diferencia(viejo, ahora["texto"])
                if i is not None:
                    print(f"    antes: {viejo[max(0, i - 60):i + 60]!r}")
                    print(f"    ahora: {ahora['texto'][max(0, i - 60):i + 60]!r}")
    print("regresiones:", fallos)
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
