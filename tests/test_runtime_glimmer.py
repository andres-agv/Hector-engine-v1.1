"""Muse Glimmer por helios_runtime (RuntimeGlimmerTest), sin dependencias de Python.

Uso: python3 tests/test_runtime_glimmer.py build/helios_runtime glimmer.hnf

Vale el sintético (HELIOS_TEST_GLIMMER_HNF, tools/glimmer/glimmer_sintetico.py): su texto no significa nada, así que se
comprueba la estructura y que dos caminos que tienen que dar lo mismo lo den.

- ready anuncia las marcas del razonamiento (la de apertura es una cabecera entera) y las herramientas `atem_xml`.
- El formato del motor da los mismos tokens y el mismo texto que el prompt equivalente ya formateado.
- Reenviar la conversación reaprovecha lo que ya está en la caché.
- Un prompt más largo que el anillo de las capas de ventana: volver un poco atrás se reaprovecha; volver más atrás de lo
  que el anillo guarda, no, y da lo mismo que desde cero.
- El razonamiento abierto en el prompt se corta al agotar su presupuesto, con la marca de cierre en el texto.
- Repartido entre dos motores (HELIOS_REPARTO_FORZADO, vale con una GPU), el mismo texto.
- Con las capas globales en 8 bits (HELIOS_KV=kv8), vaciar por el anillo da lo mismo que desde cero.
- Con el borrador (si el HNF lo lleva), unas propuestas se aceptan y otras no, repetir un turno da el mismo texto, otra
  sesión de por medio no lo cambia y el turno llega hasta el último puesto del contexto. Con HELIOS_BORRADOR=no no se usa.
"""
import json
import os
import subprocess
import sys

SYSTEM = ("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence "
          "Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.\n\nUse the appropriate recipient for each message:\n\n"
          '- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant '
          "will continue working, including messages sent to the user before or between tool calls.\n"
          '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the '
          "user's reply; do not use for pre-tool updates or partial responses.\n\n"
          '# Valid recipients: "self", "commentary", "user".<|eot|>')
ANSWER = "<|start|>assistant to=user<|message|>"


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class Runtime:
    def __init__(self, ctx=8192, **env):
        self.proc = subprocess.Popen([sys.argv[1], "--model", sys.argv[2], "--ctx", str(ctx), "--temp", "0"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=dict(os.environ, **env))
        self.count = 0
        self.model = self.until("ready")["model"]
        self.until("session_opened")

    def send(self, value):
        self.proc.stdin.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def until(self, kind):
        for raw in self.proc.stdout:
            event = json.loads(raw.decode("utf-8", "replace"))
            if event["type"] == "error":
                raise AssertionError(f"error inesperado: {event}")
            if event["type"] == kind:
                return event
        raise AssertionError(f"el runtime se cerró esperando {kind}")

    def turn(self, content, session="0", **generation):
        self.count += 1
        self.send({"type": "turn", "request_id": f"t{self.count}", "session": session, "messages": [{"role": "user", "content": content}],
                   "generation": dict({"temperature": 0, "max_visible_tokens": 12, "max_thinking_tokens": 0}, **generation)})
        return self.until("completed")

    def raw(self, content, **generation):
        return self.turn(content, preformatted=True, reuse_prefix=True, **generation)

    def reset(self):
        self.count += 1
        self.send({"type": "reset", "request_id": f"r{self.count}"})
        self.until("result")

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def ask(text):
    return "<|start|>user<|message|>" + text + "<|eot|>"


def with_draft(prompt):
    runtime = Runtime(ctx=512)
    try:
        first = runtime.raw(prompt, max_visible_tokens=100)
        if "draft" not in first:
            return False
        draft, made = first["draft"], first["usage"]["generated_tokens"]
        check(draft["ahead"] > 0 and draft["steps"] > 1, f"el borrador no acertó o no falló nada: {draft}")
        check(made <= draft["steps"] + draft["ahead"] <= made + 1, f"los contadores no cuadran con los {made} tokens: {draft}")
        # Hasta llenar el contexto: los últimos puestos ya no admiten un bloque entero.
        runtime.reset()
        full = runtime.raw(prompt, max_visible_tokens=2000)
        check(full["finish_reason"] == "context_full" or full["usage"]["generated_tokens"] < 512, f"final del contexto: {full['usage']}")
        check(full["visible_text"].startswith(first["visible_text"].rstrip("\ufffd")), "el mismo turno da otro texto")
        runtime.reset()
        check(runtime.raw(prompt, max_visible_tokens=100)["visible_text"] == first["visible_text"], "tras llenar el contexto, otro texto")
        # Una conversación de dos turnos, sola y con otra sesión entre los dos.
        follow = prompt + first["visible_text"] + "<|eot|>" + ask("sigue") + ANSWER
        alone = runtime.raw(follow, max_visible_tokens=60)
        runtime.reset()
        runtime.raw(prompt, max_visible_tokens=100)
        runtime.raw(SYSTEM + ask("otra cosa muy distinta") + ANSWER, session="1", max_visible_tokens=60)
        mixed = runtime.raw(follow, max_visible_tokens=60)
        check(mixed["usage"]["prefill_reused"] == alone["usage"]["prefill_reused"] > 0, f"reaprovechó otra cosa: {mixed['usage']} / {alone['usage']}")
        check(mixed["visible_text"] == alone["visible_text"], "con otra sesión de por medio, otro texto")
        # Cancelar a media respuesta y seguir.
        runtime.reset()
        runtime.send({"type": "turn", "request_id": "largo", "messages": [{"role": "user", "content": prompt}],
                      "generation": {"temperature": 0, "max_visible_tokens": 300, "max_thinking_tokens": 0, "preformatted": True}})
        runtime.until("text_delta")
        runtime.send({"type": "cancel", "request_id": "para", "target": "largo"})
        runtime.until("completed")
        runtime.reset()
        check(runtime.raw(prompt, max_visible_tokens=100)["visible_text"] == first["visible_text"], "tras cancelar, otro texto")
    finally:
        runtime.close()
    plain = Runtime(ctx=512, HELIOS_BORRADOR="no")
    try:
        check("draft" not in plain.raw(prompt), "HELIOS_BORRADOR=no no apaga el borrador")
    finally:
        plain.close()
    return True


def main():
    runtime = Runtime()
    try:
        model = runtime.model
        check(model["architecture"] == "muse_glimmer", f"arquitectura {model['architecture']}")
        check(model["thinking"] == {"open": " to=self<|message|>", "close": "<|eom|>"}, f"razonamiento: {model['thinking']}")
        check(model["tools"]["syntax"] == "atem_xml", f"herramientas: {model['tools']}")

        engine = runtime.turn("hola")
        runtime.reset()
        prompt = SYSTEM + ask("hola") + ANSWER
        pre = runtime.raw(prompt)
        check(engine["usage"]["prefill_tokens"] == pre["usage"]["prefill_tokens"], f"otros tokens: {engine['usage']} / {pre['usage']}")
        check(engine["visible_text"] == pre["visible_text"],
              f"formato del motor y preformateado difieren: {engine['visible_text']!r} / {pre['visible_text']!r}")

        again = runtime.raw(SYSTEM + ask("hola") + ask("otra vez") + ANSWER)
        common = pre["usage"]["prefill_tokens"] - 8
        check(again["usage"]["prefill_reused"] >= common, f"no reaprovechó el principio: {again['usage']}")

        # Más de un anillo (ventana 64 + tanda 1024 + 4096 para rebobinar) dentro de los 8192.
        words = [f"palabra{i}" for i in range(2200)]
        long_prompt = SYSTEM + ask(" ".join(words)) + ANSWER
        runtime.reset()
        whole = runtime.raw(long_prompt)
        total = whole["usage"]["prefill_tokens"]
        check(5300 < total < 8100, f"el prompt largo tiene {total} tokens y no prueba el anillo")
        back = runtime.raw(SYSTEM + ask(" ".join(words[:1700])) + ANSWER)
        check(back["usage"]["prefill_reused"] > 3000, f"volver un poco atrás no se reaprovechó: {back['usage']}")
        far = SYSTEM + ask(" ".join(words[:60]) + " fin") + ANSWER
        lost = runtime.raw(far)
        check(lost["usage"]["prefill_reused"] == 0, f"reaprovechó lo que el anillo ya había pisado: {lost['usage']}")
        runtime.reset()
        check(runtime.raw(far)["visible_text"] == lost["visible_text"], "tras vaciar por el anillo, otro texto que desde cero")

        runtime.reset()
        cut = runtime.raw(SYSTEM + ask("hola") + "<|start|>assistant to=self<|message|>", thinking_open=True, max_thinking_tokens=8)
        check(cut["usage"]["thinking_tokens"] == 9 and "thinking limit" in cut["visible_text"] and "<|eom|>" in cut["visible_text"],
              f"el razonamiento no se cortó: {cut['usage']} {cut['visible_text']!r}")
    finally:
        runtime.close()

    split = Runtime(HELIOS_REPARTO_FORZADO="2", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    try:
        two = split.raw(prompt)
        check(two["visible_text"] == pre["visible_text"], f"repartido, otro texto: {two['visible_text']!r} / {pre['visible_text']!r}")
    finally:
        split.close()

    small = Runtime(HELIOS_KV="kv8")
    try:
        small.raw(long_prompt)
        lost = small.raw(far)
        check(lost["usage"]["prefill_reused"] == 0, f"en 8 bits reaprovechó lo que el anillo ya había pisado: {lost['usage']}")
        small.reset()
        check(small.raw(far)["visible_text"] == lost["visible_text"], "en 8 bits, otro texto que desde cero")
    finally:
        small.close()
    draft = with_draft(prompt)
    print("ok: formato, reaprovechar, anillo, razonamiento, reparto y K/V de 8 bits" + (" y borrador" if draft else "; el HNF no lleva borrador"))


if __name__ == "__main__":
    main()
