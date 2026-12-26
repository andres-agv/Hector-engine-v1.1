"""helios_runtime en modo vídeo con Wan 2.2 (RuntimeVideoTest); sin dependencias de fuera.

    python3 tests/test_runtime_video.py <helios_runtime> <wan2.2.hnf>

Vale el T2V y el I2V (RuntimePhotoVideoTest): con el segundo cada vídeo lleva su foto, y se prueba que se
consume al salir el vídeo y no al cancelar.

Comprueba, en un solo proceso y en pequeño (320×192, 17 cuadros):
  1. `ready` con kind "video" y lo que admite;
  2. las peticiones mal hechas se rechazan con su código, sin cargar nada;
  3. un vídeo: MP4 entero, con su progreso en orden;
  4. cancelar a mitad de un paso, y el siguiente vídeo sale igual, byte a byte;
  5. una LoRA sintética cambia el vídeo, y al quitarla vuelve el de antes;
  6. `shutdown` con `immediate` corta el vídeo en curso.
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class Runtime:
    def __init__(self, exe, model):
        self.proc = subprocess.Popen([exe, "--model", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(self, payload=b"", **obj):
        self.proc.stdin.write(json.dumps(obj).encode() + b"\n" + payload)
        self.proc.stdin.flush()

    def event(self):
        line = self.proc.stdout.readline()
        check(line, "el runtime se cerró")
        ev = json.loads(line)
        if ev["type"] == "video_result":
            ev["data"] = self.proc.stdout.read(ev["bytes"])
            check(len(ev["data"]) == ev["bytes"] and self.proc.stdout.read(1) == b"\n", "bytes del vídeo incompletos")
        return ev

    def until(self, request_id, progress=None):
        """El evento final de `request_id`; el progreso se guarda en `progress`."""
        while True:
            ev = self.event()
            if ev.get("request_id") != request_id:
                continue
            if ev["type"] != "progress":
                return ev
            if progress is not None:
                progress.append(ev)

    def ask(self, request_id, progress=None, **fields):
        self.send(type="video", request_id=request_id, **fields)
        return self.until(request_id, progress)


def send_photo(rt, name, width=640, height=384):
    """Un prado con un cuadrado naranja, como adjunto RGB8."""
    pixels = bytearray()
    for y in range(height):
        for x in range(width):
            pixels += bytes((250, 150, 40)) if 200 < x < 300 and 60 < y < 160 else bytes((90, 140, 210) if y < 240 else (60, 150, 50))
    rt.send(bytes(pixels), type="attachment", request_id=name, kind="rgb8", width=width, height=height, stride=width * 3, bytes=len(pixels))
    check(rt.until(name)["type"] == "result", "la foto no entra")


def boxes(data):
    """Los átomos de primer nivel de un MP4; falla si no cuadran con el tamaño."""
    out, at = [], 0
    while at < len(data):
        size, name = struct.unpack(">I4s", data[at:at + 8])
        check(size >= 8 and at + size <= len(data), "átomo MP4 roto")
        out.append(name)
        at += size
    return out


def fake_lora(path):
    """Una LoRA de rango 4 al azar para los dos modelos, en un fichero con los nombres de diffusers."""
    rng, head, data = random.Random(7), {}, bytearray()

    def add(name, shape):
        begin = len(data)
        data.extend(struct.pack(f"<{shape[0] * shape[1]}f", *(rng.gauss(0, 0.02) for _ in range(shape[0] * shape[1]))))
        head[name] = {"dtype": "F32", "shape": shape, "data_offsets": [begin, len(data)]}

    for model in ("transformer.", "transformer_2."):
        for block in (3, 21):
            for name in ("attn1.to_v", "attn2.to_q"):
                add(f"{model}blocks.{block}.{name}.lora_A.weight", [4, 5120])
                add(f"{model}blocks.{block}.{name}.lora_B.weight", [5120, 4])
    text = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + data)


def main():
    rt = Runtime(sys.argv[1], sys.argv[2])
    ready = rt.event()
    check(ready["type"] == "ready" and ready["model"]["kind"] == "video", f"ready inesperado: {ready}")
    video = ready["model"]["video"]
    check(video["loras"] is True and video["references"] is video["photo_required"] and video["max_frames"] % video["frames_multiple"] == 1, f"ready: {video}")
    print("PASS ready: modo vídeo")

    small = {"prompt": "A red fox walking through a snowy forest at sunrise", "width": 320, "height": 192, "frames": 17, "seed": 1}
    photo = video["photo_required"]
    if photo:
        send_photo(rt, "foto")
        small["attachment_ids"] = ["foto"]

    def video_of(request_id, progress=None, **fields):
        ev = rt.ask(request_id, progress, **fields)
        if photo and ev["type"] == "video_result":
            check(rt.ask(request_id + "-otra", **fields).get("code") == "unknown_attachment", "la foto no se consumió")
            send_photo(rt, "foto")
        return ev
    bad = [("invalid_size", {"width": 321}), ("invalid_size", {"width": 64}), ("invalid_size", {"width": 1280, "height": 1280}),
           ("invalid_size", {"frames": 18}), ("invalid_size", {"frames": 85}), ("invalid_size", {"width": "320"}),
           ("invalid_request", {"prompt": " "}), ("invalid_request", {"seed": -1}), ("invalid_request", {"quality": 52}),
           ("invalid_request", {"quality": -1}), ("invalid_lora", {"loras": "x"}), ("invalid_lora", {"loras": [{}]}),
           ("invalid_lora", {"loras": [{"high": "/no/existe.safetensors", "low": "-"}]}),
           ("invalid_lora", {"loras": [{"high": sys.argv[2], "low": "-"}]}),
           ("invalid_lora", {"loras": [{"high": "-", "low": "-"}]})]
    if photo:
        bad += [("photo_required", {"attachment_ids": []}), ("photo_required", {"attachment_ids": ["foto", "foto"]}),
                ("unknown_attachment", {"attachment_ids": ["otra"]})]
    else:
        bad += [("references_unsupported", {"attachment_ids": ["foto"]})]
    for i, (code, fields) in enumerate(bad):
        ev = rt.ask(f"mal{i}", **dict(small, **fields))
        check(ev["type"] == "error" and ev["code"] == code, f"{fields}: esperaba {code} y llegó {ev}")
    rt.send(type="turn", request_id="t", messages=[])
    check(rt.until("t")["code"] == "not_text_model", "un turno de texto se tiene que rechazar")
    rt.send(type="image", request_id="i", prompt="x")
    check(rt.until("i")["code"] == "unknown_request", "`image` se tiene que rechazar")
    print(f"PASS {len(bad) + 2} peticiones mal hechas, rechazadas")

    progress = []
    first = video_of("v1", progress, **small)
    check(first["type"] == "video_result" and first["kind"] == "mp4", f"vídeo: {first}")
    check([first[k] for k in ("width", "height", "frames", "seed", "steps", "loras")] == [320, 192, 17, 1, 4, 0], f"vídeo: {first}")
    check({b"ftyp", b"moov", b"mdat"} <= set(boxes(first["data"])), "no es un MP4 entero")
    phases = []
    for ev in progress:
        if not phases or phases[-1] != ev["phase"]:
            phases.append(ev["phase"])
    before = ["photo", "encode"] if photo else ["encode"]
    check(phases[:len(before)] == before and phases[-1] == "decode" and set(phases) == {*before, "load", "denoise", "decode"}, f"fases: {phases}")
    for phase in ("denoise", "decode"):
        done = [ev["fraction"] for ev in progress if ev["phase"] == phase]
        check(done == sorted(done) and done[0] == 0 and done[-1] == 1 and len(done) > 16, f"progreso de {phase}: {done}")
    print(f"PASS vídeo de {first['bytes']} bytes, con {len(progress)} avisos de progreso")

    # A mitad de un paso: con un vídeo mayor, para que un paso dure bastante más que un bloque.
    rt.send(type="video", request_id="largo", **dict(small, width=832, height=480, frames=33))
    while True:
        ev = rt.event()
        check(ev["type"] == "progress", f"antes de cancelar: {ev}")
        if ev["phase"] == "denoise" and 0 < ev["fraction"] < 0.2:
            break
    asked = time.time()
    rt.send(type="cancel", request_id="para", target="largo")
    ack = rt.until("para")
    end = rt.until("largo")
    check(ack["type"] == "result" and ack["ok"] and end["type"] == "error" and end["code"] == "cancelled", f"cancelar: {ack} {end}")
    print(f"PASS cancelado a mitad de un paso en {time.time() - asked:.1f} s")
    again = video_of("v2", **small)
    check(again.get("data") == first["data"], "tras cancelar, la misma semilla da otro vídeo")
    print("PASS tras cancelar, el mismo vídeo byte a byte")

    with tempfile.TemporaryDirectory() as folder:
        lora = os.path.join(folder, "prueba ñ.safetensors")
        fake_lora(lora)
        styled = video_of("lora", **dict(small, loras=[{"high": lora, "strength": 1}]))
        check(styled["type"] == "video_result" and styled["loras"] == 1 and styled["data"] != first["data"], "la LoRA no cambia el vídeo")
        check(video_of("sin", **small).get("data") == first["data"], "al quitar la LoRA no vuelve el vídeo de antes")
    print("PASS LoRA puesta y quitada")

    rt.send(type="video", request_id="ultimo", **small)
    while rt.event().get("request_id") != "ultimo":
        pass
    rt.send(type="shutdown", request_id="fin", immediate=True)
    check(rt.until("ultimo").get("code") == "cancelled", "`shutdown` inmediato no corta el vídeo")
    check(rt.until("fin")["ok"], "shutdown")
    check(rt.proc.wait(timeout=60) == 0, "el runtime no acaba bien")
    print("PASS: helios_runtime en modo vídeo")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
