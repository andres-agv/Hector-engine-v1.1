"""Inkling 2 por helios_runtime (RuntimeInkling2Test): texto e imagen, sin dependencias de Python.

Uso: python3 tests/test_runtime_inkling2.py build/helios_runtime inkling2.hnf

Vale el sintético con torre de visión (HELIOS_TEST_INKLING2_HNF): su texto no significa nada, así que
se comprueba la estructura y que dos caminos que tienen que dar lo mismo lo den.

- ready anuncia la visión y la marca de imagen del modelo.
- Un turno de texto repetido después de vaciar la sesión da lo mismo (las convoluciones se vacían).
- Reenviar la conversación entera reaprovecha lo que ya está en la caché, imagen incluida.
- Una imagen de 120x80 son 3x2 tokens de 40x40: el prefill cuenta 6 por el marcador.
- El formato del motor (sin preformatear) da el mismo texto que el prompt equivalente preformateado:
  el esfuerzo en un system y la imagen en su propio mensaje, como en la plantilla.
- Un marcador sin adjunto es image_marker_mismatch.
- Rebobinar a un ancla que el anillo de las capas locales ya ha pisado (un turno de más de un anillo en
  medio) recupera su ventana guardada: reaprovecha lo mismo y da el mismo texto que sin ese turno.
"""
import json
import subprocess
import sys


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def main():
    proc = subprocess.Popen([sys.argv[1], "--model", sys.argv[2], "--ctx", "4096", "--temp", "0"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(value):
        proc.stdin.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
        proc.stdin.flush()

    def until(kind, rid=None):
        for raw in proc.stdout:
            # El texto del sintético no tiene por qué ser UTF-8 válido.
            event = json.loads(raw.decode("utf-8", "replace"))
            if event["type"] == "error" and kind != "error":
                raise AssertionError(f"error inesperado: {event}")
            if event["type"] == kind and (rid is None or event.get("request_id") == rid):
                return event
        raise AssertionError(f"el runtime se cerró esperando {kind}")

    gen = {"temperature": 0, "max_visible_tokens": 12, "max_thinking_tokens": 0}

    def turn(rid, content, preformatted, attachments=(), reuse=False):
        send({"type": "turn", "request_id": rid, "attachment_ids": list(attachments),
              "messages": [{"role": "user", "content": content}],
              "generation": dict(gen, preformatted=preformatted, reuse_prefix=reuse)})
        return until("completed", rid)

    def image(rid, width, height):
        pixels = bytes((x * 7 + y * 3) % 256 for y in range(height) for x in range(width) for _ in range(3))
        send({"type": "attachment", "request_id": rid, "kind": "rgb8", "width": width, "height": height,
              "stride": width * 3, "bytes": len(pixels)})
        proc.stdin.write(pixels + b"\n")
        proc.stdin.flush()
        until("result", rid)

    def reset(rid):
        send({"type": "reset", "request_id": rid})
        until("result", rid)

    try:
        ready = until("ready")
        until("session_opened")
        model = ready["model"]
        check(model["multimodal"], "el runtime no anuncia la visión de Inkling 2")
        marker = model["chat"]["image"]
        check(marker == "<|unused_200054|>", f"marca de imagen inesperada: {marker!r}")
        effort = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"

        # Texto: lo mismo dos veces desde cero.
        a = turn("a", "hola", False)
        reset("r1")
        b = turn("b", "hola", False)
        check(a["visible_text"] == b["visible_text"], "el mismo turno desde cero dio otro texto")
        check(a["usage"]["prefill_tokens"] == b["usage"]["prefill_tokens"], "otro número de tokens")

        # Imagen por el formato del motor y por el prompt equivalente preformateado.
        reset("r2")
        image("i1", 120, 80)
        engine = turn("e", "describe", False, ["i1"])
        reset("r3")
        image("i2", 120, 80)
        prompt = (effort + "<|message_user|><|content_image|>" + marker + "<|end_message|>"
                  "<|message_user|><|content_text|>describe<|end_message|>")
        pre = turn("p", prompt, True, ["i2"])
        check(engine["visible_text"] == pre["visible_text"],
              f"formato del motor y preformateado difieren: {engine['visible_text']!r} / {pre['visible_text']!r}")
        check(engine["usage"]["prefill_tokens"] == pre["usage"]["prefill_tokens"], "otro número de tokens")
        reset("r4")
        plain = turn("t", prompt.replace(marker, ""), True)
        grid = pre["usage"]["prefill_tokens"] - plain["usage"]["prefill_tokens"]
        check(grid == 6, f"una imagen de 120x80 tendría que ocupar 6 puestos y ocupa {grid}")

        # Reenviar la conversación: la imagen ya está en la caché y no se manda otra vez.
        reset("r5")
        image("i3", 120, 80)
        first = turn("f", prompt, True, ["i3"], reuse=True)
        follow = prompt + first["visible_text"] + "<|end_message|><|content_model_end_sampling|>" \
            "<|message_user|><|content_text|>otra vez<|end_message|>"
        again = turn("g", follow, True, [], reuse=True)
        # Lo que tiene que reaprovechar es el prompt con su imagen. La respuesta, no siempre: el
        # modelo real abre un razonamiento aunque el esfuerzo sea 0, el motor se lo corta, y en
        # la caché quedan esos tokens, que el texto visible reenviado no trae.
        check(again["usage"]["prefill_reused"] >= first["usage"]["prefill_tokens"],
              f"no reaprovechó la imagen: {again['usage']} tras un prompt de {first['usage']['prefill_tokens']}")

        # Un marcador que no está en la caché y sin adjunto.
        reset("r6")
        send({"type": "turn", "request_id": "x", "messages": [{"role": "user", "content": prompt}],
              "generation": dict(gen, preformatted=True, reuse_prefix=False)})
        lost = until("error", "x")
        check(lost["code"] == "image_marker_mismatch", f"un marcador sin imagen dio {lost['code']}")

        # El anillo: con --ctx 4096 y tandas de 1024, las capas locales del sintético (ventana 16)
        # guardan 1040 puestos. B mete más que eso después del ancla del final de A; C vuelve a ella.
        start = effort + "<|message_user|><|content_text|>hola<|end_message|>"
        filler = " ".join(f"palabra{i}" for i in range(700))
        later = start + "<|message_user|><|content_text|>otra cosa<|end_message|>"

        def path(with_long):
            reset("r" + str(with_long))
            turn("A", start, True, reuse=True)
            if with_long:
                long_turn = turn("B", start + "<|message_user|><|content_text|>" + filler + "<|end_message|>", True,
                                 reuse=True)
                check(long_turn["usage"]["prefill_tokens"] > 1100, f"B no da la vuelta al anillo: {long_turn['usage']}")
            return turn("C", later, True, reuse=True)

        short = path(False)
        wrapped = path(True)
        check(short["usage"]["prefill_reused"] > 0, f"C no reaprovechó nada: {short['usage']}")
        check(wrapped["usage"]["prefill_reused"] == short["usage"]["prefill_reused"],
              f"tras dar la vuelta al anillo reaprovecha {wrapped['usage']['prefill_reused']} en vez de "
              f"{short['usage']['prefill_reused']}")
        check(wrapped["visible_text"] == short["visible_text"],
              f"tras dar la vuelta al anillo, otro texto: {wrapped['visible_text']!r} / {short['visible_text']!r}")

        send({"type": "shutdown", "request_id": "end"})
        until("result", "end")
        print("PASS runtime Inkling 2: texto, formato con imagen, rejilla, reaprovechar, marcador sin imagen y anillo")
        return 0
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=120)


if __name__ == "__main__":
    sys.exit(main())
