"""MiniCPM5 MoE por helios_runtime (RuntimeMiniCPM5Test), sin dependencias de Python.

Uso: python3 tests/test_runtime_minicpm5.py build/helios_runtime minicpm5.hnf

Vale el sintético de tools/minicpm5/minicpm5_sintetico.py (HELIOS_TEST_MINICPM5_HNF): su texto no
significa nada, así que se comprueba la estructura y que dos caminos que tienen que dar lo mismo lo den.
Que las cuentas coincidan con transformers lo mira qwen35_dump contra tools/minicpm5/minicpm5_ref.py.

- ready anuncia `<s>`, ChatML, las marcas del razonamiento y las herramientas (`minicpm_xml`), sin visión.
- ready anuncia el muestreo de los turnos que no fijan el suyo, y `--temp` manda sobre el del HNF.
- El formato del motor empieza por `<s>` (chat_begin): da el mismo texto y los mismos tokens que el
  prompt preformateado con él, y uno más que sin él.
- Reenviar la conversación entera reaprovecha lo que ya está en la caché.
- Con la caché de expertos forzada (HELIOS_EXPERTOS_CACHE, menos huecos que expertos; la capa 0 es
  densa y no tiene), el mismo texto que con todos en VRAM.
- Perfil de expertos (src/experts/expert_cache_profile.cpp): se guarda al cerrar (HELIOS_PERFIL_EXPERTOS_GUARDAR)
  con una línea por capa MoE, y cargándolo (HELIOS_PERFIL_EXPERTOS) la VRAM empieza con otros expertos
  y el texto es el mismo en la copia completa, la reserva y el mapeo (cada uno coloca de otra forma los
  que no van a VRAM).
- Repartido (HELIOS_REPARTO_FORZADO=2) con los dos motores en la misma GPU, el mismo texto que sin
  repartir. Cada motor solo tiene sus capas: el motor tomaba las de la otra tarjeta por densas y se
  saltaba sus expertos (2026-12-10). Como también pasa en una sola GPU, la prueba lo coge en cualquier
  equipo.
- Con dos GPUs, además repartido entre ellas. Si son de la misma generación, el mismo texto; si no, solo
  que no salga roto (el fallo daba `<s><s><s>…`): dos tarjetas de distinta generación redondean distinto
  y a temperatura 0 algún token puede cambiar sin que haya nada mal (el Qwen4 en 4070 Ti + 2080 Ti).
"""
import json
import os
import re
import subprocess
import sys
import tempfile


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class Runtime:
    def __init__(self, exe, model, env=None):
        self.proc = subprocess.Popen([exe, "--model", model, "--ctx", "2048", "--temp", "0"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.ready = self.until("ready")
        self.until("session_opened")

    def send(self, value):
        self.proc.stdin.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def until(self, kind, rid=None):
        for raw in self.proc.stdout:
            # El texto del sintético no tiene por qué ser UTF-8 válido.
            event = json.loads(raw.decode("utf-8", "replace"))
            if event["type"] == "error":
                raise AssertionError(f"error inesperado: {event}")
            if event["type"] == kind and (rid is None or event.get("request_id") == rid):
                return event
        raise AssertionError(f"el runtime se cerró esperando {kind}")

    def turn(self, rid, content, preformatted, reuse=False):
        gen = {"temperature": 0, "max_visible_tokens": 12, "max_thinking_tokens": 0,
               "preformatted": preformatted, "reuse_prefix": reuse}
        self.send({"type": "turn", "request_id": rid, "messages": [{"role": "user", "content": content}],
                   "generation": gen})
        return self.until("completed", rid)

    def reset(self, rid):
        self.send({"type": "reset", "request_id": rid})
        self.until("result", rid)

    def close(self):
        try:
            self.send({"type": "shutdown", "request_id": "end"})
            self.until("result", "end")
        finally:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.wait(timeout=120)


def visible_gpus():
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed is not None:
        return len([d for d in listed.split(",") if d.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return len([l for l in out.splitlines() if l.startswith("GPU ")])
    except Exception:
        return 1


def compute_capabilities():
    """Las generaciones de las GPUs visibles, o None si no se sabe cuáles son (nvidia-smi no sigue
    CUDA_VISIBLE_DEVICES y numera distinto que CUDA)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
    except Exception:
        return None
    if not out:
        return None
    # Si se ven todas, son esas; si CUDA_VISIBLE_DEVICES deja menos, solo vale si todas son iguales.
    if len(out) == visible_gpus() or len(set(out)) == 1:
        return set(out)
    return None


def first_visible_gpu():
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    return listed.split(",")[0].strip() if listed and listed.strip() else "0"


def broken(text):
    """Lo que dejaba el fallo del reparto: un mismo token repetido (`<s><s><s>…`) o nada."""
    pieces = re.findall(r"<[^>]+>|\S", text)
    return len(set(pieces)) <= 1


def main():
    exe, model = sys.argv[1], sys.argv[2]
    turn_open, turn_close = "<|im_start|>", "<|im_end|>"
    plain = f"{turn_open}user\nhola{turn_close}\n{turn_open}assistant\n<think>\n\n</think>\n\n"
    rt = Runtime(exe, model)
    try:
        m = rt.ready["model"]
        check(not m["multimodal"], "el sintético de MiniCPM5 no tiene visión")
        check(m["bos_token"] == "<s>", f"bos inesperado: {m['bos_token']!r}")
        check(m["chat"]["turn_open"] == turn_open and m["chat"]["turn_close"] == turn_close, f"marcas: {m['chat']}")
        check(m["thinking"] == {"open": "<think>", "close": "</think>"}, f"razonamiento: {m['thinking']}")
        tools = m["tools"]
        check(tools is not None and tools["syntax"] == "minicpm_xml" and tools["call"] == {"open": "<function", "close": "</function>"}
              and tools["response"] == {"open": "<tool_response>", "close": "</tool_response>"}, f"herramientas: {tools}")
        sampling = m["sampling"]
        values = {"temperature", "top_k", "top_p", "repetition_penalty"}
        check(set(sampling) == values | {"from_model", "no_thinking"} and set(sampling["no_thinking"]) == values,
              f"muestreo: {sampling}")
        check(sampling["temperature"] == 0 and sampling["no_thinking"]["temperature"] == 0,
              f"--temp 0 no manda: {sampling}")

        engine = rt.turn("e", "hola", False)
        rt.reset("r1")
        pre = rt.turn("p", "<s>" + plain, True)
        check(engine["visible_text"] == pre["visible_text"],
              f"formato del motor y preformateado difieren: {engine['visible_text']!r} / {pre['visible_text']!r}")
        check(engine["usage"]["prefill_tokens"] == pre["usage"]["prefill_tokens"], "otro número de tokens")
        rt.reset("r2")
        sin = rt.turn("s", plain, True)
        check(sin["usage"]["prefill_tokens"] + 1 == pre["usage"]["prefill_tokens"], "el formato del motor no pone el <s>")

        rt.reset("r3")
        first = rt.turn("f", "<s>" + plain, True, reuse=True)
        follow = "<s>" + plain + first["visible_text"] + f"{turn_close}\n{turn_open}user\notra vez{turn_close}\n" \
            f"{turn_open}assistant\n<think>\n\n</think>\n\n"
        again = rt.turn("g", follow, True, reuse=True)
        check(again["usage"]["prefill_reused"] >= first["model_state"]["cache_position"] - 16,
              f"no reaprovechó el prefijo: {again['usage']}")
        rt.reset("r4")
        reference = rt.turn("t", follow, True)
    finally:
        rt.close()

    # Menos huecos que expertos y al menos top-k: 12 le valen al sintético (32 expertos, top-k 8).
    # El modelo real elige más expertos por token y con 12 no arranca: se dobla hasta que cargue.
    rt = None
    for slots in (12, 24, 48, 96):
        try:
            rt = Runtime(exe, model, dict(os.environ, HELIOS_EXPERTOS_CACHE=str(slots)))
            break
        except AssertionError:
            continue
    check(rt is not None, "el runtime no arranca con la caché de expertos forzada a 12, 24, 48 ni 96 huecos")
    try:
        cached = rt.turn("c", follow, True)
        check(cached["visible_text"] == reference["visible_text"],
              f"con caché de expertos otro texto: {cached['visible_text']!r} / {reference['visible_text']!r}")
    finally:
        rt.close()

    # Perfil: se guarda con la caché forzada y se carga en los tres modos de RAM.
    with tempfile.TemporaryDirectory() as folder:
        profile = os.path.join(folder, "perfil.prof")
        cache = dict(os.environ, HELIOS_EXPERTOS_CACHE=str(slots))
        rt = Runtime(exe, model, dict(cache, HELIOS_PERFIL_EXPERTOS_GUARDAR=profile))
        try:
            rt.turn("p", follow, True)
        finally:
            rt.close()
        rt.proc.wait(timeout=60)
        with open(profile, encoding="utf-8") as f:
            lines = f.read().split("\n")
        check(lines[0] == "perfil-expertos-helios 1", f"cabecera del perfil: {lines[0]!r}")
        experts = int(lines[1].split()[3])
        rows = [l.split() for l in lines[2:] if l.strip()]
        check(rows and all(len(r) == experts + 1 for r in rows), "perfil: cada capa lleva su índice y un número por experto")
        check(sum(int(v) for r in rows for v in r[1:]) > 0, "perfil: no apuntó ningún uso")
        for mode in ("completa", "reserva", "mapeo"):
            rt = Runtime(exe, model, dict(cache, HELIOS_PERFIL_EXPERTOS=profile, HELIOS_EXPERTOS_RAM=mode))
            try:
                with_profile = rt.turn("q", follow, True)
                check(with_profile["visible_text"] == reference["visible_text"],
                      f"con perfil en {mode} otro texto: {with_profile['visible_text']!r} / {reference['visible_text']!r}")
            finally:
                rt.close()

    # Los dos motores en la misma GPU: mismas cuentas que sin repartir, mismo texto en cualquier equipo. Sin
    # repartir, la suma residual y la norma siguiente van en un kernel y redondean distinto que en dos: la
    # referencia de aquí las lleva separadas, y entonces los logits son iguales bit a bit.
    rt = Runtime(exe, model, dict(os.environ, HELIOS_FUSE_NEXT_NORM="0"))
    try:
        reference = rt.turn("u", follow, True)
    finally:
        rt.close()
    one = dict(os.environ, HELIOS_REPARTO_FORZADO="2", CUDA_VISIBLE_DEVICES=first_visible_gpu())
    rt = Runtime(exe, model, one)
    try:
        same = rt.turn("d", follow, True)
        check(same["visible_text"] == reference["visible_text"],
              f"repartido en una GPU otro texto: {same['visible_text']!r} / {reference['visible_text']!r}")
    finally:
        rt.close()
    split = "y repartido en una GPU (dos motores en ella)"
    if visible_gpus() >= 2:
        rt = Runtime(exe, model, dict(os.environ, HELIOS_REPARTO_FORZADO="2"))
        try:
            both = rt.turn("e", follow, True)
            check(both["usage"]["prefill_tokens"] == reference["usage"]["prefill_tokens"], "repartido: otro prefill")
            check(not broken(both["visible_text"]), f"repartido en dos GPUs sale roto: {both['visible_text']!r}")
            caps = compute_capabilities()
            if caps is not None and len(caps) == 1:
                check(both["visible_text"] == reference["visible_text"],
                      f"repartido en dos GPUs iguales otro texto: {both['visible_text']!r} / {reference['visible_text']!r}")
                split += " y en dos GPUs iguales"
            else:
                split += " y en dos GPUs de distinta generación (sin exigir el mismo texto)"
        finally:
            rt.close()
    print(f"PASS runtime MiniCPM5: marcas, <s>, formato del motor, reaprovechar, caché de expertos, perfil de expertos {split}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
