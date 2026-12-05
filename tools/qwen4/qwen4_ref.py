#!/usr/bin/env python3
"""Referencia del Qwen4 MoE con el código de transformers (rama main), capa a capa.

    qwen4_ref.py <carpeta del modelo> --ids 760 6511 ... [--generate N] [--dump salida/]

Carga el texto del checkpoint (nombres `model.language_model.*`, la tabla de n-gramas en
trozos) en un `Qwen4MoeForCausalLM` en FP32 y lo pasa token a token con caché, como una
sesión del motor: así se comprueban también el estado de la convolución de la PLE y la
historia de los n-gramas. Antes comprueba que el paso de una vez (prefill) da lo mismo.

Vuelca, con los nombres de tools/qwen35 para usar el mismo comparar_volcados.py:
  emb       el embedding del token                                    [T, H]
  pleLL     lo que la PLE suma al residual en su capa                 [T, 4H]
  attnLL    la salida de la atención o la DeltaNet, antes de inyectar [T, H]
  rutaLL    los expertos elegidos, ordenados por id                   [T, k]
  capaLL    el residual de 4 corrientes al salir de la capa           [T, 4H]
  final     la salida del último mezclador (lo que entra al lm_head)  [T, H]
  logits                                                              [T, V]
Solo para modelos pequeños (el sintético): el grande no cabe así en memoria.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM


def cargar(carpeta):
    raiz = json.loads((carpeta / 'config.json').read_text())
    texto = dict(raiz.get('text_config', raiz))
    modelo = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**texto)).float().eval()
    pesos, trozos = {}, {}
    for fichero in sorted(carpeta.glob('*.safetensors')):
        with safe_open(str(fichero), 'pt') as f:
            for nombre in f.keys():
                if not nombre.startswith(('model.language_model.', 'lm_head.')):
                    continue
                t = f.get_tensor(nombre)
                nombre = nombre.replace('model.language_model.', 'model.')
                m = re.match(r'(.*ngram_embedding)\.shard_(\d+)\.weight$', nombre)
                if m:
                    trozos.setdefault(m.group(1) + '.weight', {})[int(m.group(2))] = t
                    continue
                pesos[nombre] = t if t.dtype == torch.int64 else t.float()
    for nombre, partes in trozos.items():
        pesos[nombre] = torch.cat([partes[i] for i in range(len(partes))], dim=0).float()
    falta, sobra = modelo.load_state_dict(pesos, strict=False)
    if falta or sobra:
        raise SystemExit('pesos que faltan %s, que sobran %s' % (falta, sobra))
    return modelo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('--ids', type=int, nargs='+', required=True)
    ap.add_argument('--generate', type=int, default=0)
    ap.add_argument('--dump')
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    modelo = cargar(Path(args.modelo))
    lm = modelo.model
    ids = list(args.ids)

    # Con todo de una vez: los logits del último token, para comparar con el paso a paso.
    entero = modelo(torch.tensor([ids]), use_cache=False).logits[0].numpy()

    capturas = {}
    ganchos = []
    def guardar(clave, valor):
        capturas[clave] = valor.detach().reshape(-1).float().numpy().copy()
    ganchos.append(lm.embed_tokens.register_forward_hook(lambda m, i, o: guardar('emb', o)))
    for l, capa in enumerate(lm.layers):
        bloque = capa.linear_attn if hasattr(capa, 'linear_attn') else capa.self_attn
        ganchos.append(bloque.register_forward_hook(
            lambda m, i, o, l=l: guardar('attn%02d' % l, o[0] if isinstance(o, tuple) else o)))
        ganchos.append(capa.mlp.gate.register_forward_hook(
            lambda m, i, o, l=l: capturas.__setitem__('ruta%02d' % l, np.sort(o[2].reshape(-1).numpy()).astype(np.float32))))
        if capa.ple is not None:
            ganchos.append(capa.ple.register_forward_hook(lambda m, i, o, l=l: guardar('ple%02d' % l, o)))
        ganchos.append(capa.register_forward_hook(lambda m, i, o, l=l: guardar('capa%02d' % l, o)))
    ganchos.append(lm.hyper_connection_mixer.register_forward_hook(lambda m, i, o: guardar('final', o)))

    cache = DynamicCache(config=modelo.config)
    filas = {}
    generados = []
    secuencia = list(ids)
    t = 0
    while t < len(secuencia):
        capturas.clear()
        salida = modelo(torch.tensor([[secuencia[t]]]), cache=cache, use_cache=True,
                        position_ids=torch.tensor([[t]]))
        logits = salida.logits[0, -1].numpy()
        capturas['logits'] = logits.astype(np.float32)
        for clave, valor in capturas.items():
            filas.setdefault(clave, []).append(valor)
        siguiente = int(np.argmax(logits))
        if t == len(ids) - 1:
            dif = np.abs(logits - entero[-1]).max() / (np.abs(entero[-1]).max() + 1e-30)
            print('paso a paso contra todo de una vez, último token: error relativo %.2e' % dif)
        if t >= len(ids) - 1 and len(generados) < args.generate:
            generados.append(siguiente)
            secuencia.append(siguiente)
        t += 1
    for g in ganchos:
        g.remove()
    print('ids', ids)
    print('siguiente de cada posición', [int(np.argmax(f)) for f in filas['logits']])
    if generados:
        print('generados', generados)
    if args.dump:
        salida = Path(args.dump)
        salida.mkdir(parents=True, exist_ok=True)
        np.save(salida / 'ids.npy', np.array(secuencia, dtype=np.int32))
        for clave, lista in filas.items():
            np.save(salida / (clave + '.npy'), np.stack(lista).astype(np.float32))
        print('volcado en %s (%d tensores, %d tokens)' % (salida, len(filas), len(secuencia)))


if __name__ == '__main__':
    main()
