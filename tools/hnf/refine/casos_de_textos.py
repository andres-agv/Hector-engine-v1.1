# casos_de_textos.py <checkpoint/> <textos/> <salida/> [--tokens N] [--doc 512]
#
# Prepara la calibración de hnf_refine a partir de ficheros .txt: los tokeniza con el
# tokenizer.json del checkpoint y los corta en casos de `--doc` tokens (hnf_refine lee como
# mucho 512 por caso), escritos como <salida>/<texto>_<n>.forcing.ids (int32 little-endian).
# Los textos se reparten por turnos, uno de cada fichero (en orden), hasta `--tokens`, igual
# que qwen35_refine con --calibration: así cada tipo de texto pesa lo mismo.
import argparse, os, sys
import numpy as np
from tokenizers import Tokenizer

a = argparse.ArgumentParser()
a.add_argument("checkpoint"); a.add_argument("textos"); a.add_argument("salida")
a.add_argument("--tokens", type=int, default=163840); a.add_argument("--doc", type=int, default=512)
o = a.parse_args()
if o.doc > 512: sys.exit("hnf_refine corta cada caso a 512 tokens")
tok = Tokenizer.from_file(os.path.join(o.checkpoint, "tokenizer.json"))
fuentes = []
for nombre in sorted(f for f in os.listdir(o.textos) if f.endswith(".txt")):
    ids = tok.encode(open(os.path.join(o.textos, nombre), encoding="utf-8").read(), add_special_tokens=False).ids
    trozos = [ids[i:i + o.doc] for i in range(0, len(ids) - o.doc + 1, o.doc)]
    if trozos: fuentes.append((nombre[:-4], trozos))
os.makedirs(o.salida, exist_ok=True)
total, n, ronda = 0, 0, 0
while total < o.tokens and any(ronda < len(t) for _, t in fuentes):
    for nombre, trozos in fuentes:
        if ronda >= len(trozos) or total >= o.tokens: continue
        np.asarray(trozos[ronda], np.int32).tofile(os.path.join(o.salida, f"{nombre}_{ronda:04d}.forcing.ids"))
        total += o.doc; n += 1
    ronda += 1
print(f"{n} casos, {total} tokens de {len(fuentes)} textos en {o.salida}")
