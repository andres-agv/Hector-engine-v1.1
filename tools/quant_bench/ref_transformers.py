#!/usr/bin/env python3
"""Referencia con transformers de verdad, para arbitrar entre implementaciones.

Nuestra referencia numpy (`ref_gemma4.py`) y Hector son codigos distintos, pero
los dos salen de LEER `modeling_gemma4.py`. Si el error estuviera en la lectura,
seria un error compartido y ninguna de las dos lo veria. Esto ejecuta la
implementacion oficial y zanja la discusion.

Vuelca un argmax int32 por posicion, en el mismo formato que
`argmax_all_positions_gemma4.cu` y que el modo REF_ALL_POSITIONS de
`ref_gemma4.py`.

Uso:  ref_transformers.py MODEL_DIR IDS_CSV SALIDA.bin

Con REF_BF16_ALMACEN=1 los pesos de las capas se guardan en bf16 (que es como vienen: no se
pierde nada) y cada capa pasa a fp32 solo mientras calcula; el resto del modelo va en fp32.
El calculo sigue siendo fp32 y cabe un modelo que en fp32 entero no cabria (el Qwen3.5 9B:
unos 22 GB en vez de 36).
"""
import os
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM

modelo_dir, ids_csv, salida = sys.argv[1], sys.argv[2], sys.argv[3]
ids = [int(x) for x in open(ids_csv).read().strip().split(',')]
print(f'  {len(ids)} tokens', file=sys.stderr)

# fp32: es la referencia, no queremos que el redondeo de bf16 entre en la ecuacion
almacen_bf16 = os.environ.get('REF_BF16_ALMACEN') == '1'
modelo = AutoModelForCausalLM.from_pretrained(
    modelo_dir, dtype=torch.bfloat16 if almacen_bf16 else torch.float32, attn_implementation='eager')
modelo.eval()
if almacen_bf16:
    n_capas = modelo.config.get_text_config().num_hidden_layers
    capas = next(m for m in modelo.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n_capas)
    dentro = {id(p) for p in capas.parameters()} | {id(b) for b in capas.buffers()}
    # Lo que no es de las capas (embedding, norma final, cabeza), a fp32 ya.
    for p in modelo.parameters():
        if id(p) not in dentro:
            p.data = p.data.float()
    for m in modelo.modules():
        for nombre, b in list(m._buffers.items()):
            if b is not None and id(b) not in dentro and b.is_floating_point():
                m._buffers[nombre] = b.float()
    for capa in capas:
        capa.register_forward_pre_hook(lambda m, e: m.float() and None)
        capa.register_forward_hook(lambda m, e, s: m.to(torch.bfloat16) and None)
print(f'  clase: {type(modelo).__name__}', file=sys.stderr)

with torch.no_grad():
    out = modelo(input_ids=torch.tensor([ids], dtype=torch.long))
    lg = out.logits[0]                      # [S, vocab]
    arg = lg.argmax(dim=-1).to(torch.int32).numpy()

arg.astype(np.int32).tofile(salida)
print(f'  argmax de {arg.size} posiciones -> {salida}', file=sys.stderr)
print(f'  ultima posicion: top1={int(arg[-1])}', file=sys.stderr)
