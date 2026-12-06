"""helios_runtime en modo imagen con hex-image (RuntimeImageTest); sin dependencias de fuera.

    python3 tests/test_runtime_image.py <helios_runtime> <hex-image.hnf>

Comprueba, en un solo proceso:
  1. `ready` con kind "image" y `image.alpha` true;
  2. una imagen opaca sin `alpha`: RGB8 y `transparent` false;
  3. la misma semilla con `alpha: true`: RGBA8 con los mismos colores y el alfa a 255;
  4. una pegatina con fondo transparente: RGBA8, `transparent` true y el fondo con alfa 0 exacto;
  5. esa pegatina como adjunto `rgba8` para editarla: la edición sigue siendo transparente;
  6. un adjunto `rgba8` con el stride de RGB8 se rechaza.
"""
import json
import subprocess
import sys


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class Runtime:
    def __init__(self, exe, model):
        self.proc = subprocess.Popen([exe, "--model", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(self, obj, payload=b""):
        self.proc.stdin.write(json.dumps(obj).encode() + b"\n" + payload + (b"\n" if payload else b""))
        self.proc.stdin.flush()

    def event(self):
        line = self.proc.stdout.readline()
        check(line, "el runtime se cerró")
        return json.loads(line)

    def until(self, request_id):
        """El evento final de `request_id` (se salta el progreso) y, si es una imagen, sus bytes."""
        while True:
            ev = self.event()
            if ev.get("request_id") != request_id or ev.get("type") == "progress":
                continue
            if ev["type"] == "image_result":
                data = self.proc.stdout.read(ev["bytes"])
                check(len(data) == ev["bytes"] and self.proc.stdout.read(1) == b"\n", "bytes de la imagen incompletos")
                return ev, data
            return ev, None


def alpha_of(data, width, height):
    return data[3::4][: width * height]


def main():
    rt = Runtime(sys.argv[1], sys.argv[2])
    ready = rt.event()
    check(ready["type"] == "ready" and ready["model"]["kind"] == "image", f"ready inesperado: {ready}")
    check(ready["model"]["image"].get("alpha") is True, "hex-image debe anunciar alpha")
    print("PASS ready: modo imagen con alfa")

    fox = {"type": "image", "prompt": "A red fox sitting in a snowy forest at sunrise, photograph",
           "width": 512, "height": 512, "seed": 1}
    rt.send(dict(fox, request_id="rgb"))
    ev, rgb = rt.until("rgb")
    check(ev["type"] == "image_result" and ev["kind"] == "rgb8" and ev["stride"] == 512 * 3, f"sin alpha: {ev}")
    check(ev["transparent"] is False, "una foto opaca no es transparente")
    rt.send(dict(fox, request_id="rgba", alpha=True))
    ev, rgba = rt.until("rgba")
    check(ev["kind"] == "rgba8" and ev["stride"] == 512 * 4 and len(rgba) == 512 * 512 * 4, f"con alpha: {ev}")
    check(ev["transparent"] is False, "una foto opaca no es transparente, aunque se pida el alfa")
    colors = bytes(b for i, b in enumerate(rgba) if i % 4 != 3)
    check(colors == rgb, "con alpha, los colores cambian")
    opaque = alpha_of(rgba, 512, 512)
    full = sum(1 for a in opaque if a == 255) / len(opaque)
    check(full > 0.999, f"el alfa de una foto opaca debería ser 255 ({full:.2%})")
    print("PASS opaca: RGB8 sin alpha; con alpha, RGBA8 con los mismos colores")

    rt.send({"type": "image", "request_id": "sticker", "prompt": "A cute cartoon cat sticker, isolated on a transparent background",
             "width": 512, "height": 512, "seed": 1, "alpha": True})
    ev, sticker = rt.until("sticker")
    alpha = alpha_of(sticker, 512, 512)
    clear = sum(1 for a in alpha if a == 0) / len(alpha)
    check(ev["kind"] == "rgba8" and ev["transparent"] is True, f"pegatina: {ev}")
    check(clear > 0.2, f"la pegatina apenas tiene fondo con alfa 0 ({clear:.0%})")
    check(min(a for a in alpha if a > 0) > 3, "alfa casi vacío que no se ha redondeado a 0")
    print(f"PASS pegatina: {clear:.0%} del alfa a 0")

    rt.send({"type": "attachment", "request_id": "foto", "kind": "rgba8", "width": 512, "height": 512, "stride": 2048,
             "bytes": len(sticker)}, sticker)
    ev, _ = rt.until("foto")
    check(ev["type"] == "result" and ev.get("ok", True), f"adjunto rgba8: {ev}")
    rt.send({"type": "image", "request_id": "azul", "prompt": "Make the cat blue, keep the transparent background",
             "attachment_ids": ["foto"], "seed": 1, "alpha": True})
    ev, blue = rt.until("azul")
    check(ev["type"] == "image_result" and ev["references"] == 1 and ev["kind"] == "rgba8", f"edición: {ev}")
    alpha = alpha_of(blue, ev["width"], ev["height"])
    clear = sum(1 for a in alpha if a < 8) / len(alpha)
    check(ev["transparent"] is True and clear > 0.2, f"la edición pierde la transparencia ({clear:.0%})")
    print(f"PASS edición de un adjunto RGBA8: {ev['width']}x{ev['height']}, {clear:.0%} transparente")

    rt.send({"type": "attachment", "request_id": "mal", "kind": "rgba8", "width": 4, "height": 4, "stride": 12, "bytes": 48},
            bytes(48))
    ev, _ = rt.until("mal")
    check(ev["type"] == "error" and ev["code"] == "invalid_attachment", f"stride de RGB8 en rgba8: {ev}")
    print("PASS adjunto rgba8 mal formado rechazado")

    rt.send({"type": "shutdown", "request_id": "fin"})
    rt.until("fin")
    rt.proc.wait(timeout=60)
    print("PASS: helios_runtime en modo imagen")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
