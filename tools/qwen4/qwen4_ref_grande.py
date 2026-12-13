#!/usr/bin/env python3
"""Referencia del Qwen4 grande (35B-A3B) con transformers, cargando una capa cada vez.

    qwen4_ref_grande.py <carpeta del checkpoint> --ids 760 6511 ... --dump salida/

Los 113 GB del checkpoint no caben en memoria. El modelo se crea sin pesos (dispositivo
`meta`) y cada capa recibe los suyos justo antes de calcular y los suelta al acabar, con
ganchos sobre los módulos de transformers: el cálculo es el de la referencia tal cual
(máscaras, rotación, mezcladores, MoE). La tabla de n-gramas (41 GB) no se carga: un módulo
lee de sus trozos solo las filas de los n-gramas de la secuencia. Todo en FP32 en la CPU.

Pasa la secuencia de una vez, sin caché (un prefill), y vuelca con los nombres de
qwen4_ref.py: emb, pleLL, attnLL, rutaLL, capaLL, final y logits, una fila por token.
Hacen falta unos 12 GB de RAM.

Para medir la fidelidad con contexto largo (el indexador QSA elige desde los 2.052 tokens):
`--ids-fichero`, `--solo-logits` y `--logits-desde N` (solo las filas desde N, para
compare_forced.py). `--presupuesto` con la longitud de la secuencia da la atención completa (todos los grupos), para ver
cuánto cambia. Uno mucho mayor agota la RAM: transformers rellena los índices hasta el presupuesto.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

RAIZ = 'model.language_model.'


class Pesos:
    """Los tensores del checkpoint por nombre, abriendo cada fichero una vez."""
    def __init__(self, carpeta):
        self.abiertos = {}
        indice = carpeta / 'model.safetensors.index.json'
        if indice.exists():
            self.donde = {n: carpeta / f for n, f in json.loads(indice.read_text())['weight_map'].items()}
        else:                                  # un solo fichero, como el sintético
            self.donde = {}
            for ruta in carpeta.glob('*.safetensors'):
                self.donde.update({n: ruta for n in self.fichero_de(ruta).keys()})

    def fichero_de(self, ruta):
        if ruta not in self.abiertos:
            self.abiertos[ruta] = safe_open(str(ruta), 'pt')
        return self.abiertos[ruta]

    def fichero(self, nombre):
        return self.fichero_de(self.donde[nombre])

    def tensor(self, nombre):
        t = self.fichero(nombre).get_tensor(nombre)
        return t if t.dtype == torch.int64 else t.float()

    def con_prefijo(self, prefijo, quitar=''):
        return {n[len(prefijo):]: self.tensor(n) for n in self.donde
                if n.startswith(prefijo) and not (quitar and quitar in n)}


class TablaPerezosa(torch.nn.Module):
    """Hace de nn.Embedding de la tabla de n-gramas leyendo solo las filas que se piden."""
    def __init__(self, pesos, prefijo):
        super().__init__()
        self.pesos = pesos
        self.trozos = []
        k = 0
        while prefijo + 'shard_%d.weight' % k in pesos.donde:
            nombre = prefijo + 'shard_%d.weight' % k
            filas = pesos.fichero(nombre).get_slice(nombre).get_shape()[0]
            self.trozos.append((nombre, filas))
            k += 1
        self.inicio = np.cumsum([0] + [f for _, f in self.trozos])
        self.weight = torch.zeros(1)          # la referencia mira su dispositivo

    def forward(self, ids):
        planos = ids.reshape(-1).tolist()
        filas = []
        for i in planos:
            t = int(np.searchsorted(self.inicio, i, side='right')) - 1
            nombre = self.trozos[t][0]
            fila = self.pesos.fichero(nombre).get_slice(nombre)[i - int(self.inicio[t])]
            filas.append(fila.float())
        return torch.stack(filas).reshape(*ids.shape, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('--ids', type=int, nargs='+')
    ap.add_argument('--ids-fichero', help='los ids separados por espacios o comas (para secuencias largas)')
    ap.add_argument('--dump', required=True)
    ap.add_argument('--solo-logits', action='store_true', help='sin los volcados por capa (secuencias largas)')
    ap.add_argument('--logits-desde', type=int, default=0, help='guarda los logits desde este puesto')
    ap.add_argument('--presupuesto', type=int, help='tokens que elige el indexador QSA (por defecto, el del modelo)')
    args = ap.parse_args()
    if args.ids_fichero:
        args.ids = [int(x) for x in Path(args.ids_fichero).read_text().replace(',', ' ').split()]
    if not args.ids:
        raise SystemExit('hacen falta --ids o --ids-fichero')
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    pesos = Pesos(carpeta)
    texto = json.loads((carpeta / 'config.json').read_text())['text_config']
    if args.presupuesto:
        texto['indexer_budget'] = args.presupuesto
    config = Qwen4MoeTextConfig(**texto)

    with torch.device('meta'):
        modelo = Qwen4MoeForCausalLM(config).float().eval()
    lm = modelo.model
    lm.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    # Lo de fuera de las capas se carga entero: embedding, último mezclador y cabeza.
    for modulo, prefijo in ((lm.embed_tokens, RAIZ + 'embed_tokens.'),
                            (lm.hyper_connection_mixer, RAIZ + 'hyper_connection_mixer.'),
                            (modelo.lm_head, 'lm_head.')):
        modulo.to_empty(device='cpu')
        modulo.load_state_dict(pesos.con_prefijo(prefijo), assign=True)

    capturas = {}
    def guardar(clave, valor):
        capturas[clave] = valor.detach()[0].float().reshape(valor.shape[1], -1).numpy().copy()

    def cargar(capa, _entradas, l):
        t0 = time.time()
        prefijo = RAIZ + 'layers.%d.' % l
        tabla = None
        if capa.ple is not None:
            tabla = TablaPerezosa(pesos, prefijo + 'ple.ple_embedding.ngram_embedding.')
            capa.ple.ple_embedding.ngram_embedding = torch.nn.Identity()   # que to_empty no la cree
        capa.to_empty(device='cpu')
        capa.load_state_dict(pesos.con_prefijo(prefijo, quitar='ngram_embedding.shard_'), strict=False, assign=True)
        if tabla is not None:
            capa.ple.ple_embedding.ngram_embedding = tabla
        print('capa %d cargada en %.1f s' % (l, time.time() - t0), flush=True)

    def soltar(capa, _entradas, _salida):
        capa.to('meta')                       # sin devolver nada: lo que devuelva un gancho sustituye la salida

    for l, capa in enumerate(lm.layers):
        capa.register_forward_pre_hook(lambda m, e, l=l: cargar(m, e, l))
        if args.solo_logits:
            capa.register_forward_hook(soltar)
            continue
        bloque = capa.linear_attn if hasattr(capa, 'linear_attn') else capa.self_attn
        bloque.register_forward_hook(lambda m, e, s, l=l: guardar('attn%02d' % l, s[0] if isinstance(s, tuple) else s))
        capa.mlp.gate.register_forward_hook(
            lambda m, e, s, l=l: capturas.__setitem__('ruta%02d' % l, np.sort(s[2].numpy(), axis=-1).astype(np.float32)))
        if capa.ple is not None:
            capa.ple.register_forward_hook(lambda m, e, s, l=l: guardar('ple%02d' % l, s))
        capa.register_forward_hook(lambda m, e, s, l=l: guardar('capa%02d' % l, s))
        capa.register_forward_hook(soltar)
    if not args.solo_logits:
        lm.embed_tokens.register_forward_hook(lambda m, e, s: guardar('emb', s))
        lm.hyper_connection_mixer.register_forward_hook(lambda m, e, s: guardar('final', s))

    ids = torch.tensor([args.ids])
    logits = modelo(ids, use_cache=False).logits[0].float().numpy()
    capturas['logits'] = logits[args.logits_desde:]
    if len(args.ids) <= 64:
        print('ids', args.ids)
        print('siguiente de cada posición', logits.argmax(-1).tolist())
    salida = Path(args.dump)
    salida.mkdir(parents=True, exist_ok=True)
    np.save(salida / 'ids.npy', np.array(args.ids, dtype=np.int32))
    for clave, valor in capturas.items():
        np.save(salida / (clave + '.npy'), valor.astype(np.float32))
    print('volcado en %s (%d tensores)' % (salida, len(capturas)))


if __name__ == '__main__':
    main()
