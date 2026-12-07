"""MoE experts kept in the pinned RAM reserve: swapping a missing expert into VRAM
before each layer computes (HELIOS_RESERVA_PREVIA) must give the same text as
reading it from RAM and swapping after the token (HELIOS_RESERVA_DIRECTA).

Usage: python3 tests/test_runtime_reserva.py build/helios_runtime moe-model.hnf
Prints SALTADA: when the model fits in VRAM and there is no reserve to test.
"""
import json
import os
import subprocess
import sys

PROMPTS = [
    "Escribe un párrafo sobre la historia de la navegación a vela.",
    "Explain in detail how a CPU cache hierarchy works.",
]


def run(exe, model, mode):
    env = dict(os.environ)
    env["HELIOS_EXPERTOS_RAM"] = "reserva"
    env.pop("HELIOS_RESERVA_PREVIA", None)
    env.pop("HELIOS_RESERVA_DIRECTA", None)
    env["HELIOS_RESERVA_" + mode] = "1"
    requests = [{"type": "reset", "request_id": "r0", "session": "0"}]
    for i, prompt in enumerate(PROMPTS):
        requests.append({"type": "reset", "request_id": f"z{i}", "session": "0"})
        requests.append({"type": "turn", "request_id": f"t{i}", "session": "0",
                         "messages": [{"role": "user", "content": prompt}],
                         "generation": {"temperature": 0, "max_visible_tokens": 48, "max_thinking_tokens": 0}})
    requests.append({"type": "shutdown", "request_id": "end"})
    stdin = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    done = subprocess.run([exe, "--model", model, "--ctx", "2048", "--temp", "0"], input=stdin,
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=1200)
    texts = {}
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "completed":
            texts[event["request_id"]] = event["visible_text"]
        if event.get("type") == "error" and event.get("request_id") != "end":
            raise AssertionError(f"{mode}: {event}")
    return [texts.get(f"t{i}") for i in range(len(PROMPTS))], done.stderr


def main():
    exe, model = sys.argv[1], sys.argv[2]
    before, log_before = run(exe, model, "PREVIA")
    if "uno de los huecos libre" not in log_before:
        print("SALTADA: el modelo no usa la reserva de expertos en esta tarjeta")
        return 0
    after, log_after = run(exe, model, "DIRECTA")
    if "[caché de expertos] reserva:" not in log_before:
        raise AssertionError("PREVIA no intercambió antes de calcular")
    if "[caché de expertos] reserva:" in log_after:
        raise AssertionError("DIRECTA intercambió antes de calcular")
    for i, (a, b) in enumerate(zip(before, after)):
        if not a or a != b:
            raise AssertionError(f"texto distinto en el turno {i}:\n{a!r}\n{b!r}")
    print("PASS reserva: mismo texto intercambiando antes de cada capa y después del token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
