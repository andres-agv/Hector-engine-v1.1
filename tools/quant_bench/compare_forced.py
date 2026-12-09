#!/usr/bin/env python3
"""Fidelidad con el texto forzado: logits de cada puesto de uno o dos candidatos contra una referencia.

    compare_forced.py <referencia.npy> <candidato.npy> [otro.npy] [--desde 16] [--tramos a,b,c]

Los tres son [puestos, vocabulario] en float32 sobre los mismos ids (la referencia, de
inkling2_ref_grande.py --todos; el motor, de inkling2_dump con INK_GUARDAR; un GGUF, de
llama_logits.cpp). Si los vocabularios difieren (relleno), se comparan las columnas comunes.

Por candidato: KL(ref ‖ candidato) media, el más probable igual que la referencia y cuántos de los cinco
primeros comparten. Con dos, McNemar exacto sobre los puestos en que solo uno acierta el más probable
(tools/quant_bench/README.md: p < 0,01 para dar uno por mejor). --tramos parte los puestos en trozos
(por ejemplo, los límites entre los textos del corpus) y da el acierto de cada uno.
"""
import argparse
import math

import numpy as np


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def medir(ref, cand):
    lr, lc = log_softmax(ref), log_softmax(cand)
    kl = (np.exp(lr) * (lr - lc)).sum(axis=1)
    top1 = ref.argmax(axis=1) == cand.argmax(axis=1)
    tr = np.argpartition(-ref, 5, axis=1)[:, :5]
    tc = np.argpartition(-cand, 5, axis=1)[:, :5]
    top5 = np.array([len(set(a) & set(b)) for a, b in zip(tr, tc)])
    return kl, top1, top5


def mcnemar(solo_a, solo_b):
    n = solo_a + solo_b
    if n == 0:
        return 1.0
    k = min(solo_a, solo_b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('referencia')
    ap.add_argument('candidatos', nargs='+')
    ap.add_argument('--desde', type=int, default=16, help='los primeros puestos casi no tienen contexto')
    ap.add_argument('--tramos', help='límites de los trozos, en puestos (a,b,c)')
    args = ap.parse_args()
    ref = np.load(args.referencia, mmap_mode='r')
    resultados = []
    for nombre in args.candidatos:
        cand = np.load(nombre, mmap_mode='r')
        if cand.shape[0] != ref.shape[0]:
            raise SystemExit(f'{nombre}: {cand.shape[0]} puestos y la referencia {ref.shape[0]}')
        vocab = min(ref.shape[1], cand.shape[1])
        r = np.asarray(ref[args.desde:, :vocab], dtype=np.float64)
        c = np.asarray(cand[args.desde:, :vocab], dtype=np.float64)
        kl, top1, top5 = medir(r, c)
        resultados.append(top1)
        print(f'{nombre}: {len(top1)} puestos, KL media {kl.mean():.4f}, el más probable igual en '
              f'{100 * top1.mean():.1f} %, de los cinco primeros {top5.mean():.2f} en común')
        if args.tramos:
            limites = [args.desde] + [int(x) for x in args.tramos.split(',')] + [ref.shape[0]]
            for a, b in zip(limites, limites[1:]):
                trozo = top1[a - args.desde:b - args.desde]
                print(f'  puestos {a}-{b - 1}: {100 * trozo.mean():.1f} %')
    if len(resultados) == 2:
        a, b = resultados
        solo_a, solo_b = int((a & ~b).sum()), int((~a & b).sum())
        print(f'solo acierta el primero en {solo_a} puestos, solo el segundo en {solo_b}: '
              f'McNemar p = {mcnemar(solo_a, solo_b):.3g}')


if __name__ == '__main__':
    main()
