#!/usr/bin/env python3
"""Importancia por columna de MiniCPM5 MoE para `hnf10 convert --importance`, capa a capa.

    minicpm5_importancia.py <checkpoint/> <textos/> <salida/> [--tokens 8192] [--doc 1024]

Lo mismo que `scripts/importancia.py` del conversor (la media del cuadrado de la entrada de cada
matriz, por columna: lo que mide la imatrix de llama.cpp), pero sin cargar el modelo entero, que
no cabe (30 GB en BF16), y con la de cada experto por separado. Va como minicpm5_ref.py: cada capa
se crea con las clases de transformers, se llena del checkpoint, pasa todos los documentos y se suelta.

Escribe `<salida>/<nombre del peso en el checkpoint>.f32`, un f32 por columna, para cada matriz de
las capas y la cabeza; y para los expertos de cada capa, con los nombres de transformers que espera
el conversor, `model.layers.N.mlp.experts.gate_up_proj.f32` `[E, ancho]` y `…down_proj.f32`
`[E, intermedio]`: cada experto con la media de los tokens que lo eligieron. Un experto que ningún
token eligió lleva la media de la capa. Cada documento empieza por `<s>`, como en el uso real. Los
textos no deben salir del corpus con que se evalúa el resultado.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from minicpm5_ref import Pesos, llenar_capa  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig  # noqa: E402
from transformers.models.minicpm5_moe.modeling_minicpm5_moe import (MiniCPM5MoeDecoderLayer,  # noqa: E402
                                                                    MiniCPM5MoeRMSNorm, MiniCPM5MoeRotaryEmbedding)


class Acumulador:
    """Suma de x² por columna y cuántas filas, por nombre."""
    def __init__(self):
        self.sumas, self.filas = {}, {}

    def sumar(self, nombre, x):
        x = x.detach().double().reshape(-1, x.shape[-1])
        self.sumas[nombre] = self.sumas.get(nombre, 0) + (x * x).sum(0)
        self.filas[nombre] = self.filas.get(nombre, 0) + x.shape[0]

    def media(self, nombre):
        return (self.sumas[nombre] / self.filas[nombre]).float().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('textos')
    ap.add_argument('salida')
    ap.add_argument('--tokens', type=int, default=8192)
    ap.add_argument('--doc', type=int, default=1024)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    ids = []
    for fichero in sorted(Path(args.textos).glob('*.txt')):
        ids += tokenizer.encode(fichero.read_text(), add_special_tokens=False)
    ids = ids[:args.tokens]
    documentos = [[tokenizer.bos_token_id] + ids[i:i + args.doc] for i in range(0, len(ids), args.doc)]

    datos = json.loads((Path(args.modelo) / 'config.json').read_text())
    config = MiniCPM5MoeConfig(**{k: v for k, v in datos.items() if k not in ('architectures', 'torch_dtype', 'dtype')})
    config._attn_implementation = 'eager'
    pesos = Pesos(args.modelo)
    print('  %d documentos, %d tokens' % (len(documentos), sum(map(len, documentos))), file=sys.stderr)
    emb = pesos('model.embed_tokens.weight')
    estados = [emb[torch.tensor(d)].unsqueeze(0) for d in documentos]
    rotacion = MiniCPM5MoeRotaryEmbedding(config)
    escritos = 0
    inicio = time.time()
    for l in range(config.num_hidden_layers):
        capa = MiniCPM5MoeDecoderLayer(config, l).float()
        llenar_capa(capa, pesos, l, config)
        capa.eval()
        acc = Acumulador()
        ganchos = []
        # Las lineales de la capa, con el nombre del peso en el checkpoint.
        for nombre, modulo in capa.named_modules():
            if isinstance(modulo, torch.nn.Linear):
                original = 'model.layers.%d.%s.weight' % (l, nombre.replace('q_gate_proj', 'q_proj'))
                ganchos.append(modulo.register_forward_hook(lambda m, e, s, n=original: acc.sumar(n, e[0])))
        expertos = getattr(capa.mlp, 'experts', None)
        E = config.n_routed_experts
        if expertos is not None:
            def por_experto(m, entrada, _salida):
                x, indices = entrada[0], entrada[1]
                acc.sumar('capa_gu', x)
                for e in range(E):
                    filas = (indices == e).any(dim=-1).nonzero().flatten()
                    if not len(filas):
                        continue
                    xe = x[filas]
                    acc.sumar('gu%d' % e, xe)
                    gate, up = F.linear(xe, m.gate_up_proj[e]).chunk(2, dim=-1)
                    h = m.act_fn(gate) * up
                    acc.sumar('capa_down', h)
                    acc.sumar('down%d' % e, h)
            ganchos.append(expertos.register_forward_hook(por_experto))
        for i, x in enumerate(estados):
            S = x.shape[1]
            posiciones = torch.arange(S).unsqueeze(0)
            cos, sin = rotacion(x, posiciones)
            mascara = torch.full((S, S), float('-inf')).triu(1)[None, None]
            y = capa(x, attention_mask=mascara, position_ids=posiciones, position_embeddings=(cos, sin))
            estados[i] = y[0] if isinstance(y, tuple) else y
        for g in ganchos:
            g.remove()
        for nombre in list(acc.sumas):
            if nombre.startswith('model.'):
                acc.media(nombre).astype('<f4').tofile(salida / (nombre + '.f32'))
                escritos += 1
        if expertos is not None:
            for clave, fichero in (('gu', 'gate_up_proj'), ('down', 'down_proj')):
                capa_media = acc.media('capa_' + clave)
                filas = [acc.media('%s%d' % (clave, e)) if '%s%d' % (clave, e) in acc.sumas else capa_media for e in range(E)]
                np.stack(filas).astype('<f4').tofile(salida / ('model.layers.%d.mlp.experts.%s.f32' % (l, fichero)))
                escritos += 1
            vacios = sum('gu%d' % e not in acc.sumas for e in range(E))
            print('  capa %d (%.0f s), %d expertos sin elegir' % (l, time.time() - inicio, vacios), file=sys.stderr, flush=True)
        else:
            print('  capa %d (%.0f s)' % (l, time.time() - inicio), file=sys.stderr, flush=True)
        del capa
    # La cabeza: su entrada es la salida de la norma final.
    norma = MiniCPM5MoeRMSNorm(config.hidden_size, config.rms_norm_eps)
    norma.weight.data = pesos('model.norm.weight')
    acc = Acumulador()
    for x in estados:
        acc.sumar('lm_head.weight', norma(x))
    acc.media('lm_head.weight').astype('<f4').tofile(salida / 'lm_head.weight.f32')
    print('%d ficheros de importancia en %s' % (escritos + 1, salida), file=sys.stderr)


if __name__ == '__main__':
    main()
