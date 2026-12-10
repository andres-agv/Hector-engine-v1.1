#!/usr/bin/env python3
"""Referencia de MiniCPM5 MoE con transformers, en la CPU y en FP32, capa a capa.

    minicpm5_ref.py <carpeta del checkpoint> <carpeta de volcados> (--ids 1 2 3 | --ids-fichero F | --texto T)
                    [--solo-logits]

Usa las clases de `models/minicpm5_moe` de transformers (la implementación oficial), pero no carga el
modelo entero: el real son 30 GB en BF16 y no cabe con el cálculo en FP32. Cada capa se crea, se
llena con sus pesos del checkpoint (con los nombres originales: `q_proj` pasa a `q_gate_proj` y los
expertos sueltos se juntan, como hace su conversion_mapping.py), corre sobre la secuencia entera y se
suelta. Al ser una pasada sin caché sobre todo el texto, la fila i de cada volcado es lo que el modelo
da en el puesto i con el texto forzado.

Vuelca, como tools/qwen35/qwen35_ref.py y en el formato de qwen35_dump: `ids`, `emb`, `attnNN` (lo que
suma la atención), `rutaNN` (los expertos elegidos, ordenados), `capaNN`, `final` (tras la norma) y
`logits` [puestos, vocabulario]. Con --solo-logits, solo `ids` y `logits` (para compare_forced.py con
un texto largo).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask  # noqa: F401  (comprueba la versión)
from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig
from transformers.models.minicpm5_moe.modeling_minicpm5_moe import (MiniCPM5MoeDecoderLayer, MiniCPM5MoeRMSNorm,
                                                                    MiniCPM5MoeRotaryEmbedding)


class Pesos:
    """Los tensores del checkpoint por nombre, leídos cuando se piden, en FP32."""
    def __init__(self, carpeta):
        self.donde = {}
        for ruta in sorted(Path(carpeta).glob('*.safetensors')):
            with safe_open(str(ruta), framework='pt') as f:
                for nombre in f.keys():
                    self.donde[nombre] = ruta

    def __call__(self, nombre):
        with safe_open(str(self.donde[nombre]), framework='pt') as f:
            return f.get_tensor(nombre).float()

    def __contains__(self, nombre):
        return nombre in self.donde


def llenar_capa(capa, pesos, l, config):
    """Los pesos de la capa l con los nombres de transformers."""
    p = 'model.layers.%d.' % l
    estado = {}
    for nombre, _ in capa.named_parameters():
        original = p + nombre.replace('self_attn.q_gate_proj', 'self_attn.q_proj')
        if nombre == 'mlp.experts.gate_up_proj':
            if original in pesos:
                estado[nombre] = pesos(original)
            else:
                estado[nombre] = torch.stack([torch.cat([pesos(p + 'mlp.experts.%d.gate_proj.weight' % e),
                                                         pesos(p + 'mlp.experts.%d.up_proj.weight' % e)])
                                              for e in range(config.n_routed_experts)])
        elif nombre == 'mlp.experts.down_proj':
            estado[nombre] = pesos(original) if original in pesos else torch.stack(
                [pesos(p + 'mlp.experts.%d.down_proj.weight' % e) for e in range(config.n_routed_experts)])
        else:
            estado[nombre] = pesos(original)
    for nombre, _ in capa.named_buffers():
        if nombre.endswith('e_score_correction_bias'):
            estado[nombre] = pesos(p + nombre)
    faltan = capa.load_state_dict(estado, strict=False)
    if faltan.missing_keys or faltan.unexpected_keys:
        raise SystemExit('capa %d: %s' % (l, faltan))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('salida')
    ap.add_argument('--ids', type=int, nargs='*')
    ap.add_argument('--ids-fichero')
    ap.add_argument('--texto')
    ap.add_argument('--solo-logits', action='store_true')
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.ids:
        ids = args.ids
    elif args.ids_fichero:
        ids = [int(x) for x in open(args.ids_fichero).read().replace(',', ' ').split()]
    elif args.texto:
        from transformers import AutoTokenizer
        ids = AutoTokenizer.from_pretrained(args.modelo)(args.texto, add_special_tokens=False)['input_ids']
    else:
        raise SystemExit('Hace falta --ids, --ids-fichero o --texto')

    datos = json.loads((Path(args.modelo) / 'config.json').read_text())
    config = MiniCPM5MoeConfig(**{k: v for k, v in datos.items() if k not in ('architectures', 'torch_dtype', 'dtype')})
    config._attn_implementation = 'eager'
    pesos = Pesos(args.modelo)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    S = len(ids)
    print('  %d tokens, %d capas' % (S, config.num_hidden_layers), file=sys.stderr)
    volcar = {}

    def guardar(nombre, x):
        if not args.solo_logits:
            volcar[nombre] = x.reshape(S, -1).float().numpy()

    x = pesos('model.embed_tokens.weight')[torch.tensor(ids)].unsqueeze(0)
    guardar('emb', x[0])
    posiciones = torch.arange(S).unsqueeze(0)
    cos, sin = MiniCPM5MoeRotaryEmbedding(config)(x, posiciones)
    mascara = torch.full((S, S), float('-inf')).triu(1)[None, None]
    inicio = time.time()
    for l in range(config.num_hidden_layers):
        capa = MiniCPM5MoeDecoderLayer(config, l).float()
        llenar_capa(capa, pesos, l, config)
        capa.eval()
        visto = {}
        h1 = capa.self_attn.register_forward_hook(lambda m, e, s: visto.__setitem__('attn', s[0]))
        h2 = None
        if hasattr(capa.mlp, 'gate'):
            h2 = capa.mlp.gate.register_forward_hook(lambda m, e, s: visto.__setitem__('ruta', s[2]))
        x = capa(x, attention_mask=mascara, position_ids=posiciones, position_embeddings=(cos, sin))
        x = x[0] if isinstance(x, tuple) else x
        h1.remove()
        if h2:
            h2.remove()
            guardar('ruta%02d' % l, visto['ruta'].sort(dim=-1).values.float())
        guardar('attn%02d' % l, visto['attn'][0])
        guardar('capa%02d' % l, x[0])
        del capa
        print('  capa %d (%.0f s)' % (l, time.time() - inicio), file=sys.stderr, flush=True)
    norma = MiniCPM5MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
    norma.weight.data = pesos('model.norm.weight')
    final = norma(x)[0]
    guardar('final', final)
    cabeza = pesos('lm_head.weight') if 'lm_head.weight' in pesos else pesos('model.embed_tokens.weight')
    logits = final @ cabeza.T
    np.save(salida / 'ids.npy', np.array(ids, dtype=np.int32))
    np.save(salida / 'logits.npy', logits.numpy().astype(np.float32))
    for nombre, valores in volcar.items():
        np.save(salida / (nombre + '.npy'), valores.astype(np.float32))
    print('volcado en %s (%d tensores, %d tokens); último más probable: %d' % (
        salida, len(volcar) + 1, S, int(logits[-1].argmax())), file=sys.stderr)


if __name__ == '__main__':
    main()
