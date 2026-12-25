#!/usr/bin/env python3
"""Qué matrices de los DiT de Wan 2.2 son las delicadas: cuánto se aparta la velocidad de cada paso al
cambiar en la referencia solo un grupo de ellas por las de un HNF.

    wan22_sensibilidad.py <checkpoint/> <modelo.hnf> <salida/> --texto <ref1>/prompt_embeds.npy [...]
                          [--width 320 --height 192 --cuadros 17] [--tramo 5] [--solo-todo] [--gpu 0]

Un grupo es un tipo de matriz (self.q … mlp_down) en un tramo de bloques. Todo va en fp32 y sobre la
trayectoria de la referencia, con dos grupos más de control: cada tipo en todos los bloques y todo a la vez.
De paso acumula la importancia de cada matriz (media de x² por columna de su entrada).

Guarda en <salida>/: sensibilidad.json ({"dit_high.self.q.0-4": [error relativo² por paso y texto], …}) e
importancia/ (<nombre canónico del HNF>.f32 por matriz, un valor por columna: lo que lee `hnf10 convert --importance`).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'gemma4'))
from hnf10 import Hnf10
from wan22_ref import monta_dit

# Nombre en diffusers de cada tipo de matriz del HNF.
TIPOS = {'self.q': 'attn1.to_q', 'self.k': 'attn1.to_k', 'self.v': 'attn1.to_v', 'self.o': 'attn1.to_out.0',
         'cross.q': 'attn2.to_q', 'cross.k': 'attn2.to_k', 'cross.v': 'attn2.to_v', 'cross.o': 'attn2.to_out.0',
         'mlp_up': 'ffn.net.0.proj', 'mlp_down': 'ffn.net.2'}


def campos5(b, n):
    b = b.to(torch.int32)
    out = []
    for i in range(n):
        p = i * 5
        alto = b[:, p // 8 + 1] if p // 8 + 1 < b.shape[1] else torch.zeros_like(b[:, 0])
        out.append(((b[:, p // 8] | (alto << 8)) >> (p % 8)) & 31)
    return torch.stack(out, 1).float()


def descuantiza(hnf, nombre, disp):
    """El tensor del HNF en fp32 y en la tarjeta (los decodificadores de hnf10.py, en torch)."""
    t = hnf.tensors[nombre]
    raw = torch.from_numpy(np.array(hnf.raw(nombre)).view(np.uint8).reshape(-1)).to(disp)
    if t.dtype == 'hq44':
        b = raw.view(-1, 152)
        d, dm = (b[:, i:i + 2].contiguous().view(torch.float16).float() for i in (0, 2))
        f = campos5(b[:, 4:24], 32)
        q = b[:, 24:]
        codigos = torch.stack([q & 15, q >> 4], 2).view(-1, 16, 16).float()
        w = (d * f[:, :16])[:, :, None] * codigos - (dm * f[:, 16:])[:, :, None]
    elif t.dtype == 'hq52':
        b = raw.view(-1, 184)
        paso = b[:, :2].contiguous().view(torch.float16).float() * campos5(b[:, 4:24], 32) / 31
        p = b[:, 24:].reshape(-1, 32, 5).long()
        palabra = sum(p[:, :, j] << (8 * j) for j in range(5))
        w = torch.stack([((palabra >> (5 * j)) & 31) - 16 for j in range(8)], 2).float() * paso[:, :, None]
    elif t.dtype == 'hq8':
        b = raw.view(-1, 272)
        paso = b[:, :2].contiguous().view(torch.float16).float() * b[:, 2:10].float() / 255
        w = b[:, 16:].contiguous().view(torch.int8).float().view(-1, 8, 32) * paso[:, :, None]
    elif t.dtype == 'fp16':
        w = raw.view(torch.float16).float()
    else:
        raise ValueError('sin decodificador para ' + t.dtype)
    return w.reshape(tuple(t.shape))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo', type=Path)
    ap.add_argument('hnf')
    ap.add_argument('salida', type=Path)
    ap.add_argument('--texto', nargs='+', required=True)
    ap.add_argument('--width', type=int, default=320)
    ap.add_argument('--height', type=int, default=192)
    ap.add_argument('--cuadros', type=int, default=17)
    ap.add_argument('--tramo', type=int, default=5)
    ap.add_argument('--lote', type=int, default=12)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--solo-todo', action='store_true', help='solo el modelo entero: lo que pone la cuantización, sin las cuentas del motor')
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    args.salida.mkdir(parents=True, exist_ok=True)
    disp = 'cuda:%d' % args.gpu
    hnf = Hnf10(args.hnf)
    textos = []
    for f in args.texto:
        t = torch.from_numpy(np.load(f)).float()
        textos.append(torch.cat([t, t.new_zeros(512 - len(t), t.shape[1])]))
    textos = torch.stack(textos).to(disp)
    n = len(textos)
    sigmas = [5 * s / (1 + 4 * s) for s in (1, 0.75, 0.5, 0.25, 0)]
    forma = (16, (args.cuadros - 1) // 4 + 1, args.height // 8, args.width // 8)
    x = torch.stack([torch.randn(forma, generator=torch.Generator('cpu').manual_seed(s)) for s in range(n)]).to(disp)
    errores, importancia = {}, {}
    for e, (carpeta, dit_hnf, clase) in enumerate((('transformer', 'dit_high', 'high_noise'), ('transformer_2', 'dit_low', 'low_noise'))):
        lora, = (args.modelo / 'lora-4pasos').glob('*%s*.safetensors' % clase)
        dit, _, _ = monta_dit(args.modelo, carpeta, lora, disp, torch.float32)
        bloques = len(dit.blocks)
        cargas = []
        for b in dit.blocks:
            cargas.append(next(iter(b._forward_pre_hooks.values())))
            b._forward_pre_hooks.clear()
            b._forward_hooks.clear()
        grupos = {}
        for tipo in () if args.solo_todo else TIPOS:
            for a in range(0, bloques, args.tramo):
                grupos['%s.%d-%d' % (tipo, a, min(a + args.tramo, bloques) - 1)] = ({tipo}, range(a, min(a + args.tramo, bloques)))
            grupos[tipo] = ({tipo}, range(bloques))
        grupos['todo'] = (set(TIPOS), range(bloques))
        for i in (2 * e, 2 * e + 1):
            t0 = time.time()
            rot = dit.rope(x)
            h = dit.patch_embedding(x).flatten(2).transpose(1, 2).contiguous()
            temb, proj, enc, _ = dit.condition_embedder(torch.full((n,), sigmas[i] * 1000, device=disp), textos, None)
            proj = proj.unflatten(1, (6, -1))
            estados = {}      # los grupos que ya han empezado; los demás van por la referencia
            for j, b in enumerate(dit.blocks):
                cargas[j](b, None)
                lineales = {t: b.get_submodule(m) for t, m in TIPOS.items()}
                ganchos = []
                for t, m in lineales.items():
                    clave = '%s.block%d.%s.weight' % (dit_hnf, j, t)
                    def apunta(_m, a, clave=clave):
                        importancia[clave] = importancia.get(clave, 0) + a[0].float().square().flatten(0, -2).mean(0).cpu().numpy()
                    ganchos.append(m.register_forward_pre_hook(apunta))
                previa, h = h, b(h, enc, proj, rot)
                for g in ganchos:
                    g.remove()
                # Con los pesos de la referencia, los que ya pasaron por su tramo, por lotes.
                pasados = [g for g in estados if j not in grupos[g][1]]
                for k in range(0, len(pasados), args.lote // n):
                    lote = pasados[k:k + args.lote // n]
                    s = b(torch.cat([estados[g] for g in lote]), enc.repeat(len(lote), 1, 1), proj.repeat(len(lote), 1, 1), rot)
                    for g, v in zip(lote, s.split(n)):
                        estados[g] = v.clone()
                cuant = {t: torch.nn.Parameter(descuantiza(hnf, '%s.block%d.%s.weight' % (dit_hnf, j, t), disp), requires_grad=False) for t in TIPOS}
                propios = {t: m.weight for t, m in lineales.items()}
                for g, (tipos, tramo) in grupos.items():
                    if j not in tramo:
                        continue
                    for t in tipos:
                        lineales[t].weight = cuant[t]
                    estados[g] = b(estados.get(g, previa), enc, proj, rot)
                    for t in tipos:
                        lineales[t].weight = propios[t]
                del cuant, propios
                b.to('meta')
            def salida(s):
                shift, scale = (dit.scale_shift_table.to(disp) + temb.unsqueeze(1)).chunk(2, 1)
                return dit.proj_out((dit.norm_out(s.float()) * (1 + scale) + shift))
            v = salida(h)
            for g in grupos:
                d = salida(estados.pop(g)) - v
                errores.setdefault('%s.%s' % (dit_hnf, g), []).extend((d.square().sum((1, 2)) / v.square().sum((1, 2))).tolist())
            f, a, c = forma[1], forma[2] // 2, forma[3] // 2
            v = v.reshape(n, f, a, c, 1, 2, 2, -1).permute(0, 7, 1, 4, 2, 5, 3, 6).flatten(6, 7).flatten(4, 5).flatten(2, 3)
            x = x + (sigmas[i + 1] - sigmas[i]) * v
            print('paso %d: todo %s %% (%.0f s)' % (i, [round(100 * q ** .5, 2) for q in errores['%s.todo' % dit_hnf][-n:]], time.time() - t0), flush=True)
            (args.salida / 'sensibilidad.json').write_text(json.dumps(errores, indent=1))
        del dit
        torch.cuda.empty_cache()
    (args.salida / 'importancia').mkdir(exist_ok=True)
    for k, v in importancia.items():
        (v / 2).astype('<f4').tofile(args.salida / 'importancia' / (k + '.f32'))
    np.save(args.salida / 'latents_final.npy', x.cpu().numpy())
    print('hecho en', args.salida)


if __name__ == '__main__':
    main()
