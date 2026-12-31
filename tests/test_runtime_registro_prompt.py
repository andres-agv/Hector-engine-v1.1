"""La línea [prompt] del registro de helios_runtime (RuntimePromptLogTest): cuando el cliente cambia algo de
en medio del prompt y el motor tiene que releer, dice dónde y con qué texto.

    python3 tests/test_runtime_registro_prompt.py <helios_runtime> <modelo.hnf>
"""
import json
import os
import re
import subprocess
import sys

REGLAS = "".join(f"Regla {i}: el barco número {i * 7} sale del puerto a las {i % 24} horas.\n" for i in range(30))


def prompt(tool, end=""):
    return f"Herramientas: {tool}.\n{REGLAS}Pregunta: ¿qué barco sale primero?\nRespuesta:{end}"


def run(exe, model, turns, **extra):
    """Los turnos, en la misma sesión; los eventos `completed` y las líneas [prompt] por petición."""
    requests = [{"type": "turn", "request_id": rid, "messages": [{"role": "user", "content": content}],
                 "generation": {"temperature": 0, "max_visible_tokens": 4, "max_thinking_tokens": 0,
                                "preformatted": True, "reuse_prefix": True, "close_turn": False}}
                for rid, content in turns] + [{"type": "shutdown", "request_id": "fin"}]
    done = subprocess.run([exe, "--model", model, "--ctx", "4096"], env=dict(os.environ, **extra),
                          input="".join(json.dumps(r) + "\n" for r in requests).encode(),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    events = [json.loads(line) for line in done.stdout.decode("utf-8", "replace").splitlines()]
    completed = {e["request_id"]: e for e in events if e["type"] == "completed"}
    assert len(completed) == len(turns), [e for e in events if e["type"] == "error"]
    lines = {}
    for line in done.stderr.decode("utf-8").splitlines():   # estricto: la línea no puede traer UTF-8 roto
        if line.startswith("[prompt]"):
            print(line)
            lines[re.search(r" id=(\S+)", line)[1]] = line
    return completed, lines


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # las líneas llevan un emoji y la consola de Windows va en cp1252
    exe, model = sys.argv[1:3]
    turns = [("primero", prompt("mesa, web, lector")),
             ("igual", prompt("mesa, web, lector")),              # solo cambia la respuesta
             ("otra", prompt("mesa, lector, ñandú 🦤")),          # cambia al principio
             ("corto", "Herramientas: mesa"),                     # el prompt nuevo se acaba antes
             ("distinto", "Zumo de naranja.")]
    completed, lines = run(exe, model, turns)
    assert {"otra", "corto"} <= set(lines), sorted(lines)
    if "igual" in lines:   # con capas lineales el motor no puede volver a cualquier puesto: coincide todo y aun así relee
        same, had, reused = map(int, re.search(r"coincide hasta (\d+) de (\d+) .* reaprovecha (\d+)$", lines["igual"]).groups())
        assert had - same <= 8 and reused < same, lines["igual"]
    where = re.search(r"coincide hasta (\d+) de (\d+) tras «(.*)»: antes «(.*)», ahora «(.*)», reaprovecha (\d+)$", lines["otra"])
    assert where, lines["otra"]
    same, had, _, before, now, reused = where.groups()
    assert 0 < int(same) < 30 < int(had) and int(reused) <= int(same), lines["otra"]
    assert "web" in before and "lector" in now and "Regla 0" in before + now, lines["otra"]
    assert int(reused) == completed["otra"]["usage"]["prefill_reused"], (lines["otra"], completed["otra"])
    assert "ahora «(fin)»" in lines["corto"], lines["corto"]

    _, lines = run(exe, model, turns[:1] + turns[2:3], HELIOS_REGISTRO_PROMPT="0")
    assert not lines, "HELIOS_REGISTRO_PROMPT=0 no quita la línea"
    print("PASS registro del prompt: dice dónde cambia, y se puede quitar")


if __name__ == "__main__":
    main()
