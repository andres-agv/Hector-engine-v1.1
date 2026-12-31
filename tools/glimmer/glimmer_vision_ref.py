#!/usr/bin/env python3
"""Referencia de la visión de Muse Glimmer 1.5 con transformers, en la CPU y en FP32, para glimmer_vision_dump.

    glimmer_vision_ref.py <carpeta del checkpoint INT4> <carpeta de volcados> --imagen foto.png

La imagen pasa por el procesador de transformers y por la torre, con los pesos como los reconstruye el fabricante
(redondeados a BF16). Vuelca en .npy: `vision_rejilla` (filas y columnas de parches), `vision_parches` (lo que entra),
`vision_entrada` (tras la norma previa), `vision_capa{N}` y `imagen_vectores` (lo que sustituye a los embebidos, ya
normalizado). Las capas van con los parches por filas, no en el orden de las ventanas.

glimmer_ref.py --imagen hace esto y sigue con el texto.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerVisionAdapter, MuseGlimmerVisionModel, MuseGlimmerVisionRotaryEmbedding)
from transformers.vision_utils import get_vision_window_index


def matriz(pesos, nombre):
    """Peso FP32 de un módulo de la torre: 4 bits con mínimo, 8 bits simétricos o BF16."""
    if nombre + '.weight_packed' in pesos.donde:
        codigos = pesos.tensor(nombre + '.weight_packed')
        q = torch.stack([codigos & 15, codigos >> 4], -1).reshape(codigos.shape[0], -1, 32).float()
        w = q * pesos.tensor(nombre + '.weight_scale').float()[..., None] + pesos.tensor(nombre + '.weight_min').float()[..., None]
    elif nombre + '.weight_scale' in pesos.donde:
        q = pesos.tensor(nombre + '.weight')
        w = q.reshape(q.shape[0], -1, 32).float() * pesos.tensor(nombre + '.weight_scale').float()[..., None]
    else:
        return pesos.tensor(nombre + '.weight').float()
    return w.reshape(w.shape[0], -1).bfloat16().float()


@torch.no_grad()
def vectores(modelo, pesos, volcados, imagen):
    """Los vectores de la imagen, [tokens, ancho del texto], y cuántos son."""
    datos = json.loads((modelo / 'config.json').read_text())
    datos.pop('quantization_config', None)
    config = MuseGlimmerConfig(**datos)
    config.vision_config._attn_implementation = 'sdpa'
    procesador = MuseGlimmerImageProcessor(**{k: v for k, v in json.loads((modelo / 'processor_config.json').read_text())['image_processor'].items()
                                              if k != 'image_processor_type'})
    entrada = procesador(images=[Image.open(imagen).convert('RGB')], return_tensors='pt')
    parches, rejilla = entrada['pixel_values'], entrada['image_grid_thw']
    with torch.device('meta'):
        torre = MuseGlimmerVisionModel(config.vision_config).eval()
        adaptador = MuseGlimmerVisionAdapter(config).eval()
    for base, raiz in (('model.vision_tower', torre), ('model.vision_adapter', adaptador)):
        for nombre, modulo in raiz.named_modules():
            if getattr(modulo, 'weight', None) is not None:
                modulo.weight = torch.nn.Parameter(matriz(pesos, f'{base}.{nombre}'), requires_grad=False)
            if getattr(modulo, 'bias', None) is not None:
                modulo.bias = torch.nn.Parameter(pesos.tensor(f'{base}.{nombre}.bias').float(), requires_grad=False)
    torre.rotary_emb = MuseGlimmerVisionRotaryEmbedding(config.vision_config)

    guardar = lambda nombre, t: np.save(volcados / f'{nombre}.npy', np.ascontiguousarray(t.numpy()))
    orden, _ = get_vision_window_index(rejilla, 1, torre.window_size, torre.patch_size)
    vuelta = torch.argsort(orden)
    guardar('vision_rejilla', rejilla[0, 1:].to(torch.int64))
    guardar('vision_parches', parches.float())
    torre.ln_pre.register_forward_hook(lambda _, x, y: guardar('vision_entrada', y))
    mayor = [0.0]

    def salida(n):
        def anota(_, x, y):
            y = y[0] if isinstance(y, tuple) else y
            mayor[0] = max(mayor[0], y.abs().max().item())
            guardar(f'vision_capa{n}', y[vuelta])
        return anota
    for n, capa in enumerate(torre.layers):
        capa.register_forward_hook(salida(n))
    h = adaptador(torre(parches.float(), rejilla).last_hidden_state) @ matriz(pesos, 'model.vision_projection').T
    h = MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)(h)
    guardar('imagen_vectores', h)
    print(f'imagen: {tuple(rejilla[0, 1:].tolist())} parches, {len(h)} tokens; el residuo llega a {mayor[0]:.0f}', flush=True)
    return h


def con_marcadores(texto, tokens):
    """El prompt con el marcador de la plantilla expandido, como el procesador de transformers."""
    assert len(re.findall(re.escape('<|patch|>'), texto)) == 1, 'el texto tiene que llevar un <|patch|>'
    return texto.replace('<|patch|>', '<|image_start|>' + '<|patch|>' * tokens + '<|image_end|>')


if __name__ == '__main__':
    from glimmer_ref import Checkpoint
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--imagen', type=Path, required=True)
    args = ap.parse_args()
    args.volcados.mkdir(parents=True, exist_ok=True)
    vectores(args.modelo, Checkpoint(args.modelo), args.volcados, args.imagen)
