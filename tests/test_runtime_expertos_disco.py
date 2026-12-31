"""Expertos de un MoE que no caben ni en VRAM ni en RAM (modo disco, src/experts/expert_cache_disk.hpp): con la
RAM mínima, leyendo del fichero lo que falta y echando lo que lleva más tiempo sin usarse, el texto
tiene que ser el mismo que con la reserva entera en RAM.

Uso: python3 tests/test_runtime_expertos_disco.py build/helios_runtime moe.hnf [huecos] [una]

Vale el sintético de MiniCPM5 (12 huecos de 32 expertos, top-k 8). Se simula 1 MiB de RAM; si
no basta (un modelo de verdad), el error dice cuánta es la mínima y se carga con ella. También repartido, con los dos motores en
la misma GPU: cada uno lleva su parte de la RAM (con `una`, no: el Qwen4 sintético no se puede repartir).

En Linux mira además que, con el modelo cargado, el proceso no tenga el fichero mapeado ni abierto con
caché: en Windows cualquiera de las dos cosas deja la lectura directa en la cuarta parte. Para eso pide
la tabla de n-gramas por lectura directa, que en Windows es lo normal en este modo y en Linux no.
"""
import json
import os
import re
import subprocess
import sys

LONG = " ".join(f"La regla {i} dice que el barco número {i * 7} sale del puerto a las {i % 24} horas." for i in range(40))
PROMPTS = ["Escribe un párrafo sobre la historia de la navegación a vela.",
           "Resume estas reglas y di cuál te parece más rara: " + LONG,
           "Explain in detail how a CPU cache hierarchy works."]


def run(exe, model, slots, mode, **extra):
    env = dict(os.environ, HELIOS_EXPERTOS_CACHE=str(slots), HELIOS_EXPERTOS_RAM=mode, **extra)
    requests = []
    for i, prompt in enumerate(PROMPTS):
        requests.append({"type": "turn", "request_id": f"t{i}", "messages": [{"role": "user", "content": prompt}],
                         "generation": {"temperature": 0, "max_visible_tokens": 48, "max_thinking_tokens": 0}})
    requests.append({"type": "shutdown", "request_id": "end"})
    done = subprocess.run([exe, "--model", model, "--ctx", "4096", "--temp", "0"],
                          input="".join(json.dumps(r) + "\n" for r in requests).encode("utf-8"),
                          capture_output=True, env=env, timeout=1200)
    texts, error = [], None
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        event = json.loads(line)
        if event["type"] == "completed":
            texts.append(event["visible_text"])
        elif event["type"] in ("error", "load_failed"):
            error = event.get("message", str(event))
    return texts, error, done.stderr.decode("utf-8", "replace")


def check_only_direct(exe, model, slots, **extra):
    """Con el modelo listo, todo lo abierto sobre el HNF es O_DIRECT."""
    env = dict(os.environ, HELIOS_EXPERTOS_CACHE=str(slots), HELIOS_EXPERTOS_RAM="disco", **extra)
    process = subprocess.Popen([exe, "--model", model, "--ctx", "4096"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    try:
        ready = json.loads(process.stdout.readline())
        if ready["type"] != "ready":
            raise AssertionError(f"no cargó: {ready}")
        path, proc = os.path.realpath(model), f"/proc/{process.pid}"
        with open(proc + "/maps") as maps:
            if any(line.rstrip().endswith(path) for line in maps):
                raise AssertionError("el fichero del modelo sigue mapeado")
        direct = 0
        for fd in os.listdir(proc + "/fd"):
            if os.path.realpath(f"{proc}/fd/{fd}") != path:
                continue
            with open(f"{proc}/fdinfo/{fd}") as info:
                flags = int(re.search(r"flags:\s*(\d+)", info.read()).group(1), 8)
            if not flags & os.O_DIRECT:
                raise AssertionError("el fichero del modelo sigue abierto con caché")
            direct += 1
        if not direct:
            raise AssertionError("nadie tiene el fichero abierto para leer los expertos")
    finally:
        process.stdin.close()
        process.wait(timeout=120)


def main():
    exe, model = sys.argv[1], sys.argv[2]
    slots = sys.argv[3] if len(sys.argv) > 3 else "12"
    cases = [("en una GPU", {}), ("repartido", {"HELIOS_REPARTO_FORZADO": "2"})]
    for name, extra in cases[:1] if sys.argv[4:] == ["una"] else cases:
        if extra:
            extra["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        reference, error, _ = run(exe, model, slots, "reserva", **extra)
        # Un modelo de verdad elige más expertos por token que el sintético: se dobla hasta que cargue.
        while error and "más huecos de caché" in error and int(slots) < 96:
            slots = str(int(slots) * 2)
            reference, error, _ = run(exe, model, slots, "reserva", **extra)
        if error or len(reference) != len(PROMPTS):
            raise AssertionError(f"{name}, reserva: {error}")
        ram = {"HELIOS_RAM_RESERVA_MB": "0", "HELIOS_RAM_DISPONIBLE_MB": "1", "HELIOS_PLE_TABLA": "directa"}
        texts, error, log = run(exe, model, slots, "disco", **ram, **extra)
        needed = re.search(r"hacen falta (\d+) MiB", error or "")
        if needed:
            ram["HELIOS_RAM_DISPONIBLE_MB"] = str(int(needed.group(1)) + 1)
            texts, error, log = run(exe, model, slots, "disco", **ram, **extra)
        if error:
            raise AssertionError(f"{name}, disco: {error}")
        room = re.findall(r"sitio en RAM para (\d+) de los (\d+)", log)
        read = [int(n) for n in re.findall(r"disco: (\d+) expertos leídos", log)]
        if not room or not any(int(a) < int(b) for a, b in room):
            raise AssertionError(f"{name}: en la RAM caben todos y la prueba no prueba nada: {room}")
        # Más lecturas que expertos fuera de VRAM: alguno salió de la RAM y hubo que volver a leerlo.
        if sum(read) <= max(int(b) for _, b in room):
            raise AssertionError(f"{name}: ningún experto salió de la RAM ({read} lecturas, sitios {room})")
        for i, (a, b) in enumerate(zip(texts, reference)):
            if a != b:
                raise AssertionError(f"{name}, texto distinto en el turno {i}:\n{a!r}\n{b!r}")
        if len(texts) != len(reference):
            raise AssertionError(f"{name}: {len(texts)} respuestas de {len(reference)}")
        if sys.platform.startswith("linux") and "lectura directa" in log:
            check_only_direct(exe, model, slots, **ram, **extra)
        print(f"{name}: mismo texto; sitios {room}, {read} lecturas")
    print("PASS expertos en disco: mismo texto que con la reserva entera")
    return 0


if __name__ == "__main__":
    sys.exit(main())
