#!/usr/bin/env python3
"""Referencia del Inkling 2 (bucle) con transformers, para comparar el motor capa a capa.

    inkling2_ref.py <carpeta del modelo> <carpeta de volcados> [--prompt TEXTO] [--pasos N]

Hoy solo el sintético de inkling2_sintetico.py: carga `referencia_hf.pt` (los expertos ya
descuantizados) en el modelo de transformers, en FP32 y en la CPU. Con --cargador comprueba
además que el cargador de transformers, leyendo el checkpoint con los nombres originales y los
expertos en NVFP4/MXFP8, da los mismos pesos.

Volcados (.npy, FP32):
- `input_ids`: los ids del prompt (texto suelto, sin plantilla);
- `embebido` y `capa{j}`: la salida del embebido (con su norma) y de la capa efectiva j (0 a 15
  en el sintético: las del bucle cuentan cada pasada);
- con `--piezas N`, `l{N}_*`: las piezas de la capa efectiva N con los nombres de los búferes del
  motor (`n`, `q`, `qn`, `kc`, `k`, `v`, `rel`, `att`, `o`, `a`, `y`, `moe_out`, `m`…);
- `final`: la salida tras `final_input` y la norma; `logits`: los del último puesto;
- `generados`: los `--pasos` tokens a temperatura 0 con caché, y `logits_paso{i}` los de cada uno.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from inkling2_sintetico import configuracion_hf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: E402
    Inkling2LoopForCausalLM)

PROMPT = ('The quick brown fox jumps over the lazy dog while the old clock on the wall keeps ticking, '
          'and somewhere in the distance a train whistles twice before the station falls silent again.')


def guardar(carpeta, nombre, t):
    # Siempre en orden C: las salidas de las convoluciones son tensores traspuestos y np.save las
    # guardaría en orden Fortran, que el lector del motor no entiende.
    np.save(carpeta / f'{nombre}.npy', np.ascontiguousarray(t.detach().float().cpu().numpy()))


def capturar_piezas(modelo, capa, vuelta):
    """Ganchos en las piezas de una capa: guardan su llamada número `vuelta` (la pasada del bucle)
    con los nombres de los búferes del motor (`n`, `q`, `kc`, `att`…), en [tokens, ancho]."""
    c = modelo.model.layers[capa]
    sa = c.self_attn
    piezas, cuenta, ganchos = {}, {}, []

    def gancho(nombre, elegir):
        def f(_, entrada, salida):
            n = cuenta.get(nombre, 0)
            cuenta[nombre] = n + 1
            if n == vuelta:
                t = elegir(entrada, salida)
                piezas[nombre] = t.detach().float().reshape(t.shape[0], -1).clone()
        return f

    por_cabeza = lambda i, o: o[0].transpose(0, 1)          # [cabezas, tokens, dim] → [tokens, cabezas, dim]
    pares = [(sa.q_proj.linear, 'q', lambda i, o: o[0]), (sa.q_proj, 'qn', por_cabeza),
             (sa.k_proj.linear, 'kraw', lambda i, o: o[0]), (sa.k_proj.sconv, 'kc', lambda i, o: o[0]),
             (sa.k_proj, 'k', por_cabeza), (sa.v_proj, 'v', por_cabeza),
             (sa.relative_position_bias.norm, 'rel', lambda i, o: o[0]),
             (sa.o_proj, 'att', lambda i, o: i[0][0]), (sa.o_proj, 'o', lambda i, o: o[0]),
             (c.post_attention_convolution, 'a', lambda i, o: o[0]), (c.mlp_input, 'y', lambda i, o: o[0][0]),
             (c.mlp, 'moe_out', lambda i, o: o[0]), (c.post_mlp_convolution, 'm', lambda i, o: o[0])]
    if hasattr(c, 'input_layernorm'):
        pares.append((c.input_layernorm, 'n', lambda i, o: o[0]))
    else:
        pares += [(c.q_input_layernorm, 'n', lambda i, o: o[0]), (c.k_input_layernorm, 'nk', lambda i, o: o[0]),
                  (c.v_input_layernorm, 'nv', lambda i, o: o[0])]
        if hasattr(sa.k_proj.sconv, 'weight_proj'):
            pares.append((sa.k_proj.sconv.weight_proj, 'dyn', lambda i, o: o[0]))
    if c.attention_input is not None:
        pares.append((c.attention_input, 'x', lambda i, o: o[0][0]))
        if len(c.attention_input.query.shape) == 2:
            pares += [(c.attention_input, 'xk', lambda i, o: o[1][0]), (c.attention_input, 'xv', lambda i, o: o[2][0])]
    if vuelta > 0 and hasattr(c, 'q_message_gate'):
        # Las compuertas solo actúan desde la segunda pasada: su llamada es la vuelta menos uno.
        def compuerta(nombre, modulo):
            def f(_, entrada, salida):
                n = cuenta.get(nombre, 0)
                cuenta[nombre] = n + 1
                if n == vuelta - 1:
                    piezas[nombre] = salida[0].detach().float().clone()
            ganchos.append(modulo.register_forward_hook(f))
        compuerta('gq', c.q_message_gate)
        compuerta('gmlp', c.mlp_message_gate)
        # Los mensajes: el módulo es de todo el modelo y recibe el índice de la capa en el bucle.
        propia = capa - modelo.config.loop_layer_index_start

        def mensajes(_, entrada, salida):
            if entrada[2] != propia:
                return
            n = cuenta.get('msg', 0)
            cuenta['msg'] = n + 1
            if n == vuelta - 1:
                for k, nombre in enumerate(['msg_q', 'msg_k', 'msg_v', 'msg_mlp']):
                    piezas[nombre] = salida[0, :, k].detach().float().clone()
        ganchos.append(modelo.model.message_input.register_forward_hook(mensajes))
    for modulo, nombre, elegir in pares:
        ganchos.append(modulo.register_forward_hook(gancho(nombre, elegir)))
    return piezas, ganchos


def orden_efectivo(config):
    """Índice de capa de cada capa efectiva, en el orden en que se recorren."""
    a, b, n = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    return list(range(a)) + list(range(a, b)) * n + list(range(b, config.num_hidden_layers))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--prompt', default=PROMPT)
    ap.add_argument('--pasos', type=int, default=8)
    ap.add_argument('--cargador', action='store_true', help='comprobar también el cargador de transformers')
    ap.add_argument('--piezas', type=int, help='volcar también las piezas de esta capa efectiva (l<N>_*)')
    args = ap.parse_args()
    args.volcados.mkdir(parents=True, exist_ok=True)

    original = json.loads((args.modelo / 'config.json').read_text())
    config = configuracion_hf(original['text_config'])
    config._attn_implementation = 'eager'
    modelo = Inkling2LoopForCausalLM(config).eval()
    modelo.load_state_dict(torch.load(args.modelo / 'referencia_hf.pt'), strict=True)

    if args.cargador:
        from transformers import Inkling2LoopForConditionalGeneration
        cargado = Inkling2LoopForConditionalGeneration.from_pretrained(args.modelo, dtype=torch.float32)
        propios = dict(modelo.named_parameters())
        peor = 0.0
        for nombre, p in cargado.model.language_model.named_parameters():
            q = propios['model.' + nombre]
            peor = max(peor, (p.float() - q).abs().max().item())
        print(f'cargador de transformers: diferencia máxima {peor:.3g}')

    tokenizer = AutoTokenizer.from_pretrained(args.modelo)
    ids = torch.tensor([tokenizer.encode(args.prompt, add_special_tokens=False)])
    guardar(args.volcados, 'input_ids', ids[0])
    print(f'{ids.shape[1]} tokens')

    orden = orden_efectivo(config)
    piezas, ganchos = {}, []
    if args.piezas is not None:
        capa = orden[args.piezas]
        piezas, ganchos = capturar_piezas(modelo, capa, orden[:args.piezas].count(capa))
    salida = modelo(input_ids=ids, output_hidden_states=True, use_cache=False)
    for g in ganchos:
        g.remove()
    for nombre, t in piezas.items():
        guardar(args.volcados, f'l{args.piezas}_{nombre}', t)
    guardar(args.volcados, 'embebido', salida.hidden_states[0][0])
    # hidden_states: el embebido y la salida de cada capa efectiva; la última ya trae final_input y la norma.
    estados = salida.hidden_states
    for j in range(len(orden)):
        guardar(args.volcados, f'capa{j}', estados[j + 1][0])
    guardar(args.volcados, 'logits', salida.logits[0, -1])
    print(f'{len(orden)} capas efectivas; logits {salida.logits[0, -1, :4].tolist()}')

    generado = modelo.generate(input_ids=ids, max_new_tokens=args.pasos, do_sample=False, output_logits=True,
                               return_dict_in_generate=True)
    nuevos = generado.sequences[0, ids.shape[1]:]
    guardar(args.volcados, 'generados', nuevos)
    for i, l in enumerate(generado.logits):
        guardar(args.volcados, f'logits_paso{i}', l[0])
    print('generados:', nuevos.tolist(), repr(tokenizer.decode(nuevos)))


if __name__ == '__main__':
    main()
