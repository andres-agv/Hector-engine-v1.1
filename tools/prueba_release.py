"""Prueba de un helios_runtime antes de publicarlo: --ctx auto, un turno de texto y uno con imagen.

uso: prueba_release.py <helios_runtime.exe> <modelo.hnf> <foto.png>
"""
import json, subprocess, sys
from PIL import Image

exe, hnf, foto = sys.argv[1:4]
p = subprocess.Popen([exe, "--model", hnf, "--ctx", "auto"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL)

def send(obj, payload=b""):
    p.stdin.write((json.dumps(obj) + "\n").encode() + payload)
    p.stdin.flush()

def until(rid):
    text = ""
    while True:
        line = p.stdout.readline()
        if not line:
            raise SystemExit("el runtime se cerró")
        ev = json.loads(line)
        if ev.get("request_id") != rid:
            continue
        if ev.get("type") == "text_delta":
            text += ev.get("text", "")
        if ev.get("type") in ("result", "error", "completed"):
            return ev, text

ready = json.loads(p.stdout.readline())
print("ready:", ready["model"].get("architecture"), "ctx", ready["model"].get("max_seq_len"), "visión", ready["model"].get("multimodal"))
gen = {"temperature": 0, "max_visible_tokens": 60, "max_thinking_tokens": 0}
send({"type": "turn", "request_id": "t1", "session": "0",
      "messages": [{"role": "user", "content": "¿Cuál es la capital de Francia? Responde en una frase."}], "generation": gen})
ev, text = until("t1")
print("texto:", ev.get("type"), ev.get("ok"), repr(text[:200]))
img = Image.open(foto).convert("RGB").resize((512, 512))
raw = img.tobytes()
send({"type": "attachment", "request_id": "a1", "kind": "rgb8", "width": 512, "height": 512, "stride": 512 * 3, "bytes": len(raw)}, raw)
ev, _ = until("a1")
print("adjunto:", ev.get("type"), ev.get("ok"))
send({"type": "turn", "request_id": "t2", "session": "0", "attachment_ids": ["a1"],
      "messages": [{"role": "user", "content": "¿Qué animal hay en la foto y qué pone en el cartel? Responde en una frase."}],
      "generation": gen})
ev, text = until("t2")
print("imagen:", ev.get("type"), ev.get("ok"), repr(text[:300]))
send({"type": "shutdown", "request_id": "s"})
p.wait(timeout=60)
