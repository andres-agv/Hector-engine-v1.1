#!/usr/bin/env python3
"""Referencia de Muse Glimmer 1.5 con las clases de transformers, en la CPU y en FP32, para glimmer_dump.

    glimmer_ref.py <carpeta del checkpoint INT4> <carpeta de volcados> --texto FICHERO [--tokens N] [--kv4] [--fp16]
                   [--imagen FOTO]

El modelo entero no cabe en la RAM en FP32 (120 GB), así que corre capa a capa: cada una se lee del checkpoint, se
descuantiza exacta y se suelta. Las entradas de las matrices se pasan a INT8 por token, como en el entrenamiento
(qat_quantization_spec.json); con --kv4, también la K/V de las capas globales a 4 bits, que el motor aún no hace.
Con --fp16, lo que entra y sale de cada matriz se redondea a FP16, como en el motor: comparada con la referencia
normal dice cuánto se mueve el modelo solo por eso (un redondeo mínimo cambia algún código INT8).

Texto forzado, de una sola pasada. Vuelca en .npy: `input_ids`, `embebido`, `capa{N}` (la salida de cada capa) y
`logits` de todos los puestos. Con --imagen, el texto lleva un `<|patch|>` donde va la foto, y se vuelca también lo de
glimmer_vision_ref.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding)

TEXTO = 'model.language_model.'


class Checkpoint:
    def __init__(self, carpeta):
        self.carpeta = carpeta
        self.donde = json.loads((carpeta / 'model.safetensors.index.json').read_text())['weight_map']
        self.abiertos = {}

    def tensor(self, nombre):
        fichero = self.donde[nombre]
        if fichero not in self.abiertos:
            self.abiertos[fichero] = safe_open(str(self.carpeta / fichero), 'pt')
        return self.abiertos[fichero].get_tensor(nombre)

    def matriz(self, nombre, filas=None):
        """Peso FP32 [N, K] de un módulo en fractional_q4; con `filas`, solo esas (el embebido)."""
        codigos, escala, despl = (self.tensor(f'{nombre}.weight_{x}') for x in ('packed', 'scale', 'offset'))
        if filas is not None:
            codigos, escala, despl = codigos[filas], escala[filas], despl[filas]
        n = codigos.shape[0]
        q = torch.stack([codigos & 15, codigos >> 4], -1).reshape(n, -1, 256).float()
        return q.add_(despl.float()[..., None]).mul_(escala.float()[..., None]).reshape(n, -1)


def int8_por_token(x):
    escala = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(2.0 ** -24).half().float()
    return torch.round(x / escala).clamp(-127, 127) * escala


def q4_por_grupos(x, grupo=32):
    forma = x.shape
    g = x.reshape(-1, grupo)
    bajo, alto = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    tramo = torch.where(alto - bajo > 0, alto - bajo, alto.abs())
    escala = (tramo / 15.0).clamp_min(2.0 ** -24).half().float()
    despl = (bajo / escala).half().float()
    return ((torch.round(g / escala - despl).clamp(0, 15) + despl) * escala).reshape(forma)


class CacheQ4:
    """Hace de caché de transformers: devuelve la K/V de la pasada, a 4 bits."""
    def update(self, k, v, *_, **__):
        return q4_por_grupos(k), q4_por_grupos(v)


def guardar(carpeta, nombre, t, tipo=torch.float32):
    np.save(carpeta / f'{nombre}.npy', np.ascontiguousarray(t.detach().to(tipo).numpy()))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--texto', type=Path, required=True)
    ap.add_argument('--tokens', type=int, default=512)
    ap.add_argument('--kv4', action='store_true')
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--imagen', type=Path)
    args = ap.parse_args()
    args.volcados.mkdir(parents=True, exist_ok=True)

    medio = (lambda x: x.half().float()) if args.fp16 else (lambda x: x)
    config = MuseGlimmerTextConfig(**{k: v for k, v in json.loads((args.modelo / 'config.json').read_text())['text_config'].items()
                                      if k != 'model_type'})
    config._attn_implementation = 'eager'
    pesos = Checkpoint(args.modelo)
    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    texto, imagen = args.texto.read_text(), None
    if args.imagen:
        from glimmer_vision_ref import con_marcadores, vectores
        imagen = vectores(args.modelo, pesos, args.volcados, args.imagen)
        texto = con_marcadores(texto, len(imagen))
    ids = tokenizer.encode(texto, add_special_tokens=False)
    if ids[0] != config.bos_token_id:
        ids = [config.bos_token_id] + ids
    ids = torch.tensor(ids[:args.tokens])
    guardar(args.volcados, 'input_ids', ids, torch.int64)
    print(f'{len(ids)} tokens', flush=True)

    sin_peso = MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
    h = sin_peso(pesos.matriz(TEXTO + 'embed_tokens', ids))[None]
    if imagen is not None:
        h[0, ids == tokenizer.convert_tokens_to_ids('<|patch|>')] = imagen
    guardar(args.volcados, 'embebido', h[0])
    puestos = torch.arange(len(ids))[None]
    mascara = dict(config=config, inputs_embeds=h, attention_mask=None, position_ids=puestos)
    mascara['past_key_values' if 'past_key_values' in create_causal_mask.__code__.co_varnames else 'cache'] = None
    mascaras = {'full_attention': create_causal_mask(**mascara), 'sliding_attention': create_sliding_window_causal_mask(**mascara)}
    rope = MuseGlimmerTextRotaryEmbedding(config)(h, puestos)

    inicio = time.time()
    for n in range(config.num_hidden_layers):
        with torch.device('meta'):
            capa = MuseGlimmerTextDecoderLayer(config, n).eval()
        for nombre, modulo in capa.named_modules():
            base = f'{TEXTO}layers.{n}.{nombre}'
            if isinstance(modulo, torch.nn.Linear):
                modulo.weight = torch.nn.Parameter(pesos.matriz(base), requires_grad=False)
                modulo.register_forward_pre_hook(lambda _, x: (int8_por_token(medio(x[0])),))
                modulo.register_forward_hook(lambda _, x, y: medio(y))
            elif getattr(modulo, 'weight', None) is not None:
                modulo.weight = torch.nn.Parameter(pesos.tensor(base + '.weight').float(), requires_grad=False)
        tipo = config.layer_types[n]
        h = capa(h, position_embeddings=rope if config.layer_rope_theta[n] else None, attention_mask=mascaras[tipo],
                 cache=CacheQ4() if args.kv4 and tipo == 'full_attention' else None)
        guardar(args.volcados, f'capa{n}', h[0])
        print(f'capa {n} ({tipo}) a los {time.time() - inicio:.0f} s', flush=True)

    final = MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    final.weight = torch.nn.Parameter(pesos.tensor(TEXTO + 'norm.weight').float())
    logits = int8_por_token(medio(final(h[0]))) @ pesos.matriz('lm_head').T * config.output_multiplier
    logits = torch.tanh(logits / config.final_logit_softcapping) * config.final_logit_softcapping
    guardar(args.volcados, 'logits', logits)
    siguiente = logits.argmax(-1)
    print('acierta el token siguiente del texto en', f'{(siguiente[:-1] == ids[1:]).float().mean():.1%}')
    print('tras el último:', repr(tokenizer.decode(siguiente[-1:])))


if __name__ == '__main__':
    main()
