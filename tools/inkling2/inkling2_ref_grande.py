#!/usr/bin/env python3
"""Referencia del Inkling-2-Mini real con transformers, en la CPU y en FP32, para inkling2_dump.

    inkling2_ref_grande.py <carpeta del checkpoint> <carpeta de volcados> [--prompt TEXTO | --prompt-fichero F]
                           [--pasos N] [--todos]

Los 26B descuantizados no caben en la RAM (52 GB en BF16). Lo denso (1,9B) va en FP32 y los
expertos se leen del checkpoint cuando un token los elige: cada uno se descuantiza de NVFP4 o
MXFP8 (como Inkling2LoopDequantizeExperts de transformers) y se suelta tras usarlo. Los nombres
originales (`model.llm.*`) se pasan a los del modelo de transformers aquí mismo, como hace su
conversion_mapping.py.

Vuelca lo mismo que inkling2_ref.py: `input_ids`, `embebido`, `capa{j}` (las 48 capas efectivas;
la última ya con `final_input` y la norma), `logits`, `generados` y `logits_paso{i}`.

Con --expertos-hnf, los expertos salen de un HNF (por ejemplo, en HQ44) en vez del checkpoint: la
diferencia con la referencia normal es lo que pone su cuantización, sin las cuentas del motor.

Con --todos, además `logits_todos` [puestos, vocabulario]: los logits de cada puesto de una sola pasada
sin caché sobre el prompt y los generados menos el último (texto forzado). Su fila L-1+i es lo que el
decode da en el paso i, así que separa el decode con caché de la pasada entera. Con --pasos 0 son los
del prompt: para medir la fidelidad con un texto largo (inkling2_dump con INK_TODOS=1).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
from inkling2_ref import PROMPT, guardar  # noqa: E402
from inkling2_sintetico import configuracion_hf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: E402
    Inkling2LoopExperts, Inkling2LoopForCausalLM)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def nombre_original(hf):
    """El tensor del checkpoint de un parámetro de transformers (sin los expertos)."""
    fijos = {'model.embed_tokens.weight': 'model.llm.embed.weight',
             'model.embed_tokens.embed_norm.weight': 'model.llm.embed_norm.weight',
             'model.norm.weight': 'model.llm.norm.weight', 'lm_head.weight': 'model.llm.unembed.weight',
             'model.final_input.query': 'model.llm.attn_res.output_query'}
    if hf in fijos:
        return fijos[hf]
    resto = hf.removeprefix('model.layers.')
    capa, parte = resto.split('.', 1)
    if parte == 'attention_input.query':
        return f'model.llm.attn_res.attn_queries.{int(capa) - 1}'
    if parte == 'mlp_input.query':
        return f'model.llm.attn_res.mlp_queries.{capa}'
    for hf_parte, original in [
            ('self_attn.q_proj.linear.weight', 'attn.wq_du.weight'), ('self_attn.k_proj.linear.weight', 'attn.wk_dv.weight'),
            ('self_attn.v_proj.linear.weight', 'attn.wv_dv.weight'), ('self_attn.o_proj.linear.weight', 'attn.wo_ud.weight'),
            ('self_attn.o_proj.gate_proj.weight', 'attn.gate_attn.weight'),
            ('self_attn.sink_proj.weight', 'attn.attn_sink_proj.weight'),
            ('self_attn.q_proj.norm.scale', 'attn.q_l2_clip.scale'),
            ('self_attn.relative_position_bias.linear.weight', 'attn.wr_du.weight'),
            ('self_attn.relative_position_bias.norm.scale', 'attn.rel_l2_clip.scale'),
            ('self_attn.relative_position_bias.proj', 'attn.rel_logits_proj.proj'),
            ('self_attn.k_proj.sconv.conv1d.weight', 'attn.k_sconv.weight'),
            ('self_attn.v_proj.sconv.conv1d.weight', 'attn.v_sconv.weight'),
            ('self_attn.k_proj.sconv.static_weight', 'attn.k_sconv.static_w'),
            ('self_attn.v_proj.sconv.static_weight', 'attn.v_sconv.static_w'),
            ('self_attn.k_proj.sconv.weight_proj.weight', 'attn.k_sconv.weight_proj'),
            ('self_attn.v_proj.sconv.weight_proj.weight', 'attn.v_sconv.weight_proj'),
            ('post_attention_convolution.conv1d.weight', 'attn_sconv.weight'),
            ('post_mlp_convolution.conv1d.weight', 'mlp_sconv.weight'),
            ('input_layernorm.weight', 'attn_norm.weight'), ('q_input_layernorm.weight', 'q_input_norm.weight'),
            ('k_input_layernorm.weight', 'k_input_norm.weight'), ('v_input_layernorm.weight', 'v_input_norm.weight'),
            ('post_attention_layernorm.weight', 'mlp_norm.weight'), ('mlp.gate.weight', 'mlp.gate.weight'),
            ('mlp.gate.e_score_correction_bias', 'mlp.gate.bias')]:
        if parte == hf_parte:
            return f'model.llm.layers.{capa}.{original}'
    for hf_q, original in [('q', 'attn'), ('k', 'k'), ('v', 'v'), ('mlp', 'mlp')]:
        for hf_p, original_p in [('down_proj', 'down'), ('forget_gate_proj', 'forget'), ('message_gate_proj', 'gain')]:
            if parte == f'{hf_q}_message_gate.{hf_p}.weight':
                return f'model.llm.layers.{capa}.controllers.{original}.{original_p}_weight'
    raise KeyError(hf)


class Expertos:
    """Los expertos de una capa, descuantizados uno a uno al pedirlos."""

    def __init__(self, fichero, capa):
        self.f, self.base = fichero, f'model.llm.layers.{capa}.mlp.experts.'
        claves = set(fichero.keys())
        self.nvfp4 = self.base + 'w13_weight_amax' in claves
        if self.nvfp4:
            self.factor = {w: (fichero.get_tensor(self.base + f'{w}_weight_amax').float()
                               / fichero.get_tensor(self.base + f'{w}_weight_outer_scale_denominator').float())
                           for w in ('w13', 'w2')}

    def uno(self, w, e):
        """[filas, columnas] en FP32 del experto e de `w13` (gate y up intercalados) o `w2`."""
        peso = self.f.get_slice(self.base + f'{w}_weight')[e]
        escala = self.f.get_slice(self.base + f'{w}_weight_scale')[e].float()
        if self.nvfp4:
            codigos = peso.to(torch.uint8).long()
            valores = torch.stack((E2M1[codigos & 0xF], E2M1[codigos >> 4]), dim=-1).reshape(codigos.shape[0], -1)
            valores = valores.view(*escala.shape, 16) * escala[..., None] * self.factor[w][e]
        else:
            valores = peso.float().view(*escala.shape, 32) * torch.exp2(escala - 127)[..., None]
        return valores.reshape(peso.shape[0], -1)


class ExpertosHnf:
    """Los expertos de una capa tal como los tiene un HNF (HQ44…), para separar el error de su
    cuantización del de las cuentas del motor (--expertos-hnf)."""

    def __init__(self, hnf, capa):
        self.hnf, self.base = hnf, f'text.layer{capa}.moe.experts.'

    def uno(self, w, e):
        valor = torch.from_numpy(self.hnf.tensor(self.base + ('gate_up' if w == 'w13' else 'down') + '.weight', expert=e))
        if w == 'w13':   # el HNF guarda gate y luego up; aquí se esperan intercalados como en el checkpoint
            valor = valor.view(2, -1, valor.shape[1]).transpose(0, 1).reshape(valor.shape)
        return valor


def expertos_bajo_demanda(modulo, fuente):
    """Sustituye el forward de Inkling2LoopExperts: lee de `fuente` solo los expertos elegidos."""
    def forward(hidden_states, top_k_index, top_k_weights):
        salida = torch.zeros_like(hidden_states, dtype=torch.float32)
        for e in top_k_index.unique().tolist():
            if e >= modulo.num_experts:
                continue
            fila, puesto = torch.where(top_k_index == e)
            w13 = fuente.uno('w13', e)
            gate_up = w13.view(-1, 2, w13.shape[1]).transpose(0, 1).reshape(w13.shape)   # gate, luego up
            x = modulo._apply_gate(F.linear(hidden_states[fila].float(), gate_up))
            y = F.linear(x, fuente.uno('w2', e)) * top_k_weights[fila, puesto, None]
            salida.index_add_(0, fila, y.float())
        return salida.to(hidden_states.dtype)
    modulo.forward = forward


def cargar(carpeta, expertos_hnf=None):
    """El modelo de texto real con lo denso en FP32 y los expertos bajo demanda (del checkpoint o de un
    HNF), y su tokenizer."""
    original = json.loads((carpeta / 'config.json').read_text())
    texto = original['text_config']
    config = configuracion_hf(texto)
    config._attn_implementation = 'eager'
    with torch.device('meta'):
        modelo = Inkling2LoopForCausalLM(config).eval()
    fichero = safe_open(str(carpeta / 'model-00001-of-00001.safetensors'), 'pt')
    unpadded = texto['unpadded_vocab_size']
    for nombre, p in list(modelo.named_parameters()) + list(modelo.named_buffers()):
        if '.mlp.experts.' in nombre:
            continue
        if nombre == 'model.message_input.query':
            q = fichero.get_tensor('model.llm.middle_cycle_cross_pass_queries').float().unflatten(0, (-1, 2))
            kv = fichero.get_tensor('model.llm.middle_cycle_cross_pass_kv_queries').float().unflatten(0, (-1, 2))
            valor = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)
        else:
            valor = fichero.get_tensor(nombre_original(nombre)).float()
            if nombre == 'lm_head.weight':
                valor = valor[:unpadded]
        if tuple(valor.shape) != tuple(p.shape):
            raise ValueError(f'{nombre}: {tuple(valor.shape)} en el checkpoint y {tuple(p.shape)} en el modelo')
        modulo, hoja = modelo, nombre
        while '.' in hoja:
            cabeza, hoja = hoja.split('.', 1)
            modulo = getattr(modulo, cabeza)
        if hoja in modulo._parameters:
            modulo._parameters[hoja] = torch.nn.Parameter(valor, requires_grad=False)
        else:
            modulo._buffers[hoja] = valor
    hnf = None
    if expertos_hnf:
        sys.path.insert(0, str(Path(__file__).parent.parent / 'gemma4'))
        from hnf10 import Hnf10
        hnf = Hnf10(str(expertos_hnf))
    for i, capa in enumerate(modelo.model.layers):
        expertos_bajo_demanda(capa.mlp.experts, ExpertosHnf(hnf, i) if hnf else Expertos(fichero, i))
    return modelo, AutoTokenizer.from_pretrained(carpeta)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--prompt', default=PROMPT)
    ap.add_argument('--prompt-fichero', type=Path, help='el prompt, de un fichero de texto')
    ap.add_argument('--pasos', type=int, default=8)
    ap.add_argument('--todos', action='store_true', help='logits de todos los puestos con el texto forzado')
    ap.add_argument('--expertos-hnf', type=Path, help='los expertos de este HNF en vez de los del checkpoint')
    args = ap.parse_args()
    if args.prompt_fichero:
        args.prompt = args.prompt_fichero.read_text()
    args.volcados.mkdir(parents=True, exist_ok=True)

    modelo, tokenizer = cargar(args.modelo, args.expertos_hnf)
    print('denso cargado en FP32')
    ids = torch.tensor([tokenizer.encode(args.prompt, add_special_tokens=False)])
    guardar(args.volcados, 'input_ids', ids[0])
    print(f'{ids.shape[1]} tokens')
    inicio = time.time()
    salida = modelo(input_ids=ids, output_hidden_states=True, use_cache=False)
    guardar(args.volcados, 'embebido', salida.hidden_states[0][0])
    for j in range(1, len(salida.hidden_states)):
        guardar(args.volcados, f'capa{j - 1}', salida.hidden_states[j][0])
    guardar(args.volcados, 'logits', salida.logits[0, -1])
    print(f'prefill en {time.time() - inicio:.0f} s; argmax {salida.logits[0, -1].argmax().item()}')
    if args.pasos == 0:
        if args.todos:
            guardar(args.volcados, 'generados', torch.zeros(0, dtype=torch.long))
            guardar(args.volcados, 'logits_todos', salida.logits[0])
        return

    generado = modelo.generate(input_ids=ids, max_new_tokens=args.pasos, do_sample=False, output_logits=True,
                               return_dict_in_generate=True)
    nuevos = generado.sequences[0, ids.shape[1]:]
    guardar(args.volcados, 'generados', nuevos)
    for i, l in enumerate(generado.logits):
        guardar(args.volcados, f'logits_paso{i}', l[0])
    print('generados:', nuevos.tolist(), repr(tokenizer.decode(nuevos)))
    if args.todos:
        inicio = time.time()
        forzado = torch.cat([ids[0], nuevos[:-1]])[None]
        guardar(args.volcados, 'logits_todos', modelo(input_ids=forzado, use_cache=False).logits[0])
        print(f'texto forzado ({forzado.shape[1]} puestos) en {time.time() - inicio:.0f} s')


if __name__ == '__main__':
    main()
