"""LoRA sueltas de la cabeza por helios_runtime (--lora, src/inference/peft_lora.cpp).

Uso: python3 tests/test_runtime_lora.py build/helios_runtime modelo.hnf

Fabrica adaptadores PEFT para el modelo. Una LoRA cambia el texto; con otra igual y de signo contrario
encima, vuelve a ser el de siempre: así se ve que se suman de verdad. Mira también que `ready` las anuncie
y que se niegue, con su motivo, la que no se sabe aplicar. Si el HNF trae la suya, va siempre la primera.
"""
import array
import json
import os
import random
import re
import subprocess
import sys
import tempfile

DOWN, UP = "base_model.model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_B.weight"


def adapter(folder, tensors, **config):
    os.makedirs(folder)
    with open(os.path.join(folder, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "r": 2, "lora_alpha": 1, "bias": "none", "modules_to_save": None, **config}, f)
    entries, data = {}, b""
    for name, (shape, values) in tensors.items():
        raw = values.tobytes()
        entries[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    header = json.dumps(entries).encode()
    with open(os.path.join(folder, "adapter_model.safetensors"), "wb") as f:
        f.write(len(header).to_bytes(8, "little") + header + data)
    return folder


def run(exe, model, *loras):
    requests = [{"type": "turn", "request_id": f"t{i}", "messages": [{"role": "user", "content": text}],
                 "generation": {"temperature": 0, "max_visible_tokens": 32, "max_thinking_tokens": 0}}
                for i, text in enumerate(["Hola, ¿qué tal?", "Cuenta hasta diez."])]
    requests.append({"type": "shutdown", "request_id": "fin"})
    command = [exe, "--model", model, "--ctx", "2048"]
    for lora in loras:
        command += ["--lora", lora]
    done = subprocess.run(command, input="".join(json.dumps(r) + "\n" for r in requests).encode(), capture_output=True, timeout=600)
    ready, texts, failed = None, [], None
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        event = json.loads(line)
        if event["type"] == "ready":
            ready = event["model"]["loras"]
        elif event["type"] == "completed":
            texts.append((event["visible_text"], event.get("generated_tokens")))
        elif event["type"] == "load_failed":
            failed = event["message"]
        elif event["type"] == "error":
            raise AssertionError(event)
    return ready, texts, failed


def main():
    exe, model = sys.argv[1:3]
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as root:
        def path(name):
            return os.path.join(root, name)

        def noise(n, scale):
            return array.array("f", (rng.gauss(0, scale) for _ in range(n)))

        # De otro modelo: se niega antes de cargar y dice la forma de la cabeza, que aquí hace falta.
        small = {DOWN: ([2, 4], noise(8, 1)), UP: ([5, 2], noise(10, 1))}
        _, _, failed = run(exe, model, adapter(path("ajena"), small))
        assert failed and "no es de este modelo" in failed, failed
        vocab, width = map(int, re.search(r"la suya es de (\d+)x(\d+)", failed).groups())

        down, up = noise(2 * width, 1), noise(2 * vocab, 1)
        good = {DOWN: ([2, width], down), UP: ([vocab, 2], up)}
        opposite = {DOWN: ([2, width], down), UP: ([vocab, 2], array.array("f", (-v for v in up)))}
        one, other = adapter(path("una"), good), adapter(path("contraria"), opposite)

        base_loras, base, failed = run(exe, model)
        assert failed is None and len(base) == 2 and any(text for text, _ in base), (failed, base)
        assert all(l["from_model"] for l in base_loras), base_loras
        loras, texts, _ = run(exe, model, one)
        assert loras == base_loras + [{"name": "una", "from_model": False, "rank": 2}], loras
        assert texts != base, "la LoRA no cambia nada"
        loras, texts, _ = run(exe, model, one, other)
        assert [l["name"] for l in loras[len(base_loras):]] == ["una", "contraria"], loras
        assert texts == base, ("dos LoRA opuestas no se anulan", base, texts)

        layer = {**small, "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ([2, 4], noise(8, 1))}
        for name, tensors, config, why in [("capas", layer, {}, "solo se admiten LoRA de la cabeza"),
                                           ("dora", small, {"use_dora": True}, "use_dora"),
                                           ("rango", small, {"r": 3}, "rango")]:
            _, _, failed = run(exe, model, adapter(path(name), tensors, **config))
            assert failed and why in failed, (name, failed)
        _, _, failed = run(exe, model, path("no-existe"))
        assert failed and "no es una carpeta" in failed, failed
    print("bien: se suman, se anuncian y se rechazan las que no valen")


if __name__ == "__main__":
    main()
