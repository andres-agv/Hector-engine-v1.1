#!/usr/bin/env python3
"""Referencia del borrador DFlash-2 de Muse Glimmer 1.5, en la CPU y en FP32, para glimmer_draft_dump.

    glimmer_draft_ref.py <checkpoint INT4 con assistant/> <volcados de glimmer_ref.py> [--cada N] [--desde N] [--int8] [--antes]

Escrito desde el código de Meta (executorch 1.7.0, examples/models/muse_glimmer, BSD-3). El borrador propone 15 tokens en
una pasada: su entrada es el último token bueno y 15 máscaras, que se ven entre sí en los dos sentidos, y su contexto,
lo que sale de cinco capas del modelo grande en los puestos anteriores. Después, un selector recorre los 16 mejores
de cada puesto.

Toma las capas del volcado y prueba un bloque cada N puestos del texto. Vuelca en `borrador/`: `anclas`, `contexto` (tras
`fc` y su norma), `capa{N}` y `final` [bloques, 16, H], `candidatos` y `puntos` [bloques, 15, 16] y `propuestas`.
Con --int8 las entradas de las matrices de 4 bits van en INT8 por token, como en el motor (el borrador se entrenó sin eso).
Con --antes toma lo que ENTRA en las capas del modelo grande en vez de lo que sale, para ver cuál es la buena.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glimmer_ref import TEXTO, Checkpoint, guardar, int8_por_token


def rms(x, peso, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * peso


def girar(x, puestos, theta):
    """RoPE por mitades: x [..., puestos, cabezas, D]."""
    d = x.shape[-1]
    angulos = puestos[..., None].float() / theta ** (torch.arange(0, d, 2).float() / d)
    cos, sin = angulos.cos()[..., None, :], angulos.sin()[..., None, :]
    a, b = x[..., :d // 2], x[..., d // 2:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def convolucion(x, delta, base, grupo):
    """x [B, T, H]; delta [B, T, taps, H/grupo]; base [taps, H]. El puesto anterior se busca dentro del bloque."""
    salida = 0
    for tap in range(base.shape[0]):
        antes = F.pad(x, (0, 0, tap, 0))[:, :x.shape[1]]
        salida = salida + (base[tap] + delta[:, :, tap].repeat_interleave(grupo, -1)) * antes
    return salida


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--cada', type=int, default=8)
    ap.add_argument('--desde', type=int, default=0, help='la primera ancla: donde empieza la respuesta del modelo')
    ap.add_argument('--int8', action='store_true')
    ap.add_argument('--antes', action='store_true')
    args = ap.parse_args()
    c = json.loads((args.modelo / 'assistant/config.json').read_text())
    d, eps, H = c['dflash_config'], c['rms_norm_eps'], c['hidden_size']
    T, cabezas, kv, D = d['block_size'], c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
    theta = c['rope_parameters']['rope_theta']
    grande, pesos = Checkpoint(args.modelo), Checkpoint(args.modelo / 'assistant')
    entrada = int8_por_token if args.int8 else (lambda x: x)
    lineal = lambda x, nombre: entrada(x) @ pesos.matriz(nombre).T
    plano = lambda nombre: pesos.tensor(nombre).float()

    ids = torch.from_numpy(np.load(args.volcados / 'input_ids.npy'))
    logits = torch.from_numpy(np.load(args.volcados / 'logits.npy'))
    capturas = [torch.from_numpy(np.load(args.volcados / f'capa{n - args.antes}.npy')) for n in d['target_layer_ids']]
    N = len(ids)
    contexto = rms(lineal(torch.cat(capturas, -1), 'fc'), plano('hidden_norm.weight'), eps)
    anclas = torch.arange(args.desde or args.cada, N - T, args.cada)
    B = len(anclas)
    bloque = torch.full((B, T), d['mask_token_id'])
    bloque[:, 0] = ids[anclas]
    unicos, donde = bloque.unique(return_inverse=True)
    x = grande.matriz(TEXTO + 'embed_tokens', unicos)[donde]   # el embebido, sin la norma del modelo grande
    puestos = anclas[:, None] + torch.arange(T)
    # Cada bloque ve el contexto anterior a su ancla y el bloque entero, dentro de la ventana.
    claves = torch.cat([torch.arange(N).expand(B, N), puestos], 1)
    visible = (puestos[:, :, None] - claves[:, None]).abs() < c['sliding_window']
    visible[:, :, :N] &= torch.arange(N) < anclas[:, None, None]

    destino = args.volcados / 'borrador'
    destino.mkdir(exist_ok=True)
    guardar(destino, 'anclas', anclas, torch.int64)
    guardar(destino, 'contexto', contexto)
    for n in range(c['num_hidden_layers']):
        p = f'layers.{n}.'

        def con_convolucion(x, nombre, subcapa):
            delta = (x @ plano(f'{p}{nombre}.kernel_projection.weight').T).unflatten(-1, (2, d['conv_kernel_size'], -1))
            base = plano(f'{p}{nombre}.base_kernel')
            y = subcapa(convolucion(x, delta[:, :, 0], base[0], d['conv_group_size']))
            return convolucion(y, delta[:, :, 1], base[1], d['conv_group_size'])

        def atencion(x):
            a = p + 'self_attn.'
            q = girar(rms(lineal(x, a + 'q_proj').unflatten(-1, (cabezas, D)), plano(a + 'q_norm.weight'), eps), puestos, theta)
            clave = lambda y, donde: girar(rms(lineal(y, a + 'k_proj').unflatten(-1, (kv, D)), plano(a + 'k_norm.weight'), eps), donde, theta)
            valor = lambda y: lineal(y, a + 'v_proj').unflatten(-1, (kv, D))
            k = torch.cat([clave(contexto, torch.arange(N)).expand(B, N, kv, D), clave(x, puestos)], 1)
            v = torch.cat([valor(contexto).expand(B, N, kv, D), valor(x)], 1)
            junta = lambda y: y.transpose(1, 2).repeat_interleave(cabezas // kv, 1)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), junta(k), junta(v), attn_mask=visible[:, None])
            return lineal(y.transpose(1, 2).flatten(-2), a + 'o_proj')

        def mlp(x):
            return lineal(F.silu(lineal(x, p + 'mlp.gate_proj')) * lineal(x, p + 'mlp.up_proj'), p + 'mlp.down_proj')

        x = x + con_convolucion(rms(x, plano(p + 'input_layernorm.weight'), eps), 'attention_conv', atencion)
        x = x + con_convolucion(rms(x, plano(p + 'post_attention_layernorm.weight'), eps), 'mlp_conv', mlp)
        guardar(destino, f'capa{n}', x)
        print(f'capa {n}', flush=True)
    x = rms(x, plano('norm.weight'), eps)
    guardar(destino, 'final', x)

    # La cabeza del modelo grande, sin multiplicador ni límite; los 16 mejores de cada puesto y el recorrido.
    h = x[:, 1:]
    puntos, candidatos = (entrada(h) @ grande.matriz('lm_head').T).topk(d['selector_top_k'], -1)
    estado = h @ plano('candidate_selector.hidden_projection.weight').T
    antes, despues = plano('candidate_selector.predecessor_codebook'), plano('candidate_selector.successor_codebook')
    ultimo, camino = ids[anclas], []
    for t in range(T - 1):
        nota = puntos[:, t] + ((antes[ultimo] * estado[:, t])[:, None] * despues[candidatos[:, t]]).sum(-1)
        ultimo = candidatos[:, t].gather(1, nota.argmax(-1, keepdim=True))[:, 0]
        camino.append(ultimo)
    camino = torch.stack(camino, 1)
    for nombre, t in (('candidatos', candidatos), ('propuestas', camino)):
        guardar(destino, nombre, t, torch.int64)
    guardar(destino, 'puntos', puntos)

    # Cuántas seguidas aciertan lo que elegiría el modelo grande. Solo se sabe mientras el texto siga su elección.
    elige = logits.argmax(-1)
    seguidas, cortadas = [], 0
    for b, a in enumerate(anclas.tolist()):
        n = 0
        while n < T - 1 and camino[b, n] == elige[a + n]:
            n += 1
            if ids[a + n] != elige[a + n - 1]:
                cortadas += 1
                break
        seguidas.append(n)
    print(f'{B} bloques: la primera propuesta acierta en {np.mean([n > 0 for n in seguidas]):.1%}; '
          f'{np.mean(seguidas):.2f} seguidas de media ({cortadas} cortadas porque el texto se aparta del modelo)')


if __name__ == '__main__':
    main()
