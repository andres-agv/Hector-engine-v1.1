"""MiniCPM5 MoE por helios_runtime (RuntimeMiniCPM5Test), sin dependencias de Python.

Uso: python3 tests/test_runtime_minicpm5.py build/helios_runtime minicpm5.hnf

Vale el sintético de tools/minicpm5/minicpm5_sintetico.py (HELIOS_TEST_MINICPM5_HNF): su texto no
significa nada, así que se comprueba la estructura y que dos caminos que tienen que dar lo mismo lo den.
Que las cuentas coincidan con transformers lo mira qwen35_dump contra tools/minicpm5/minicpm5_ref.py.

- ready anuncia `<s>`, ChatML, las marcas del razonamiento y las herramientas (`minicpm_xml`), sin visión.
- El formato del motor empieza por `<s>` (chat_begin): da el mismo texto y los mismos tokens que el
  prompt preformateado con él, y uno más que sin él.
- Reenviar la conversación entera reaprovecha lo que ya está en la caché.
- Con la caché de expertos forzada (HELIOS_EXPERTOS_CACHE, menos huecos que expertos; la capa 0 es
  densa y no tiene), el mismo texto que con todos en VRAM.
- Repartido (HELIOS_REPARTO_FORZADO=2), el mismo texto que sin repartir: entre dos GPUs si las hay y, si
  no, con los dos motores en la misma. Cada motor solo tiene sus capas: el motor tomaba las de la otra
  tarjeta por densas y se saltaba sus expertos (2026-12-10). Como también pasa en una sola GPU, la prueba
  lo coge en cualquier equipo.
"""
import json
import os
import subprocess
import sys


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

    env = dict(os.environ, HELIOS_EXPERTOS_CACHE="12")
    rt = Runtime(exe, model, env)
    try:
        cached = rt.turn("c", follow, True)
        check(cached["visible_text"] == reference["visible_text"],
              f"con caché de expertos otro texto: {cached['visible_text']!r} / {reference['visible_text']!r}")
    finally:
        rt.close()

    split = "y repartido en dos GPUs" if visible_gpus() >= 2 else "y repartido en una GPU (dos motores en ella)"
    rt = Runtime(exe, model, dict(os.environ, HELIOS_REPARTO_FORZADO="2"))
    try:
        both = rt.turn("d", follow, True)
        check(both["visible_text"] == reference["visible_text"],
              f"repartido otro texto: {both['visible_text']!r} / {reference['visible_text']!r}")
    finally:
        rt.close()
    print(f"PASS runtime MiniCPM5: marcas, <s>, formato del motor, reaprovechar, caché de expertos {split}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
