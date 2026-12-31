#!/usr/bin/env python3
"""Fabrica un Muse Glimmer 1.5 pequeño con pesos al azar, para las pruebas del motor.

    glimmer_sintetico.py <carpeta de salida> --real <carpeta del Muse-Glimmer-1.5-30B-INT4>
    hnf10 convert --model <carpeta de salida> --out <fichero.hnf>

Tiene la forma y los nombres del real en pequeño, con los mismos formatos (fq4_g256 en el texto), una ventana corta y una
torre de visión mínima, que el conversor exige. No sabe nada: sirve para ver que el motor calcula lo que
glimmer_ref.py y para las pruebas de sesiones y anillos sin cargar 18 GB. Tokenizer, plantilla y vocabulario se copian.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

H, INTERMEDIO, CABEZAS, CABEZAS_KV, DIM = 512, 1024, 4, 2, 128
TIPOS = ['sliding_attention'] * 3 + ['full_attention']
VENTANA = 64
VISION = dict(hidden_size=64, intermediate_size=128, num_attention_heads=2, num_hidden_layers=2,
              layer_types=['window_attention', 'full_attention'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('salida', type=Path)
    ap.add_argument('--real', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    for nombre in ('chat_template.jinja', 'generation_config.json', 'processor_config.json', 'qat_quantization_spec.json',
                   'tokenizer.json', 'tokenizer_config.json'):
        shutil.copy(args.real / nombre, args.salida / nombre)
    config = json.loads((args.real / 'config.json').read_text())
    vocab = config['text_config']['vocab_size']
    g = torch.Generator().manual_seed(args.seed)
    t = {}

    def grupos(nombre, filas, columnas, ganancia, grupo, minimo):
        w = (torch.randn(filas, columnas, generator=g) * ganancia / columnas ** 0.5).reshape(filas, -1, grupo)
        bajo, alto = w.amin(-1), w.amax(-1)
        escala = ((alto - bajo) / 15).half()
        despl = (bajo if minimo else bajo / escala.float()).half()
        q = (w - despl.float()[..., None]) / escala.float()[..., None] if minimo else w / escala.float()[..., None] - despl.float()[..., None]
        q = q.round().clamp(0, 15).to(torch.uint8).reshape(filas, -1)
        t[nombre + '.weight_packed'] = q[:, ::2] | (q[:, 1::2] << 4)
        t[nombre + '.weight_scale'] = escala
        t[nombre + ('.weight_min' if minimo else '.weight_offset')] = despl

    def fq4(nombre, filas, columnas, ganancia=1.0):
        grupos(nombre, filas, columnas, ganancia, 256, False)

    def int8(nombre, filas, columnas):
        w = (torch.randn(filas, columnas, generator=g) / columnas ** 0.5).reshape(filas, -1, 32)
        escala = (w.abs().amax(-1) / 127).half()
        t[nombre + '.weight'] = (w / escala.float()[..., None]).round().clamp(-127, 127).to(torch.int8).reshape(filas, -1)
        t[nombre + '.weight_scale'] = escala

    def bf16(nombre, *forma, ganancia=0.1, centro=0.0):
        t[nombre] = (centro + torch.randn(*forma, generator=g) * ganancia).bfloat16()

    m = 'model.language_model.'
    fq4(m + 'embed_tokens', vocab, H, H ** 0.5)
    fq4('lm_head', vocab, H, 8.0)
    bf16(m + 'norm.weight', H, centro=1.0)
    for l in range(len(TIPOS)):
        p = f'{m}layers.{l}.'
        for n in ('q_proj', 'gate_proj'):
            fq4(p + 'self_attn.' + n, CABEZAS * DIM, H)
        for n in ('k_proj', 'v_proj'):
            fq4(p + 'self_attn.' + n, CABEZAS_KV * DIM, H)
        fq4(p + 'self_attn.o_proj', H, CABEZAS * DIM)
        fq4(p + 'mlp.gate_proj', INTERMEDIO, H)
        fq4(p + 'mlp.up_proj', INTERMEDIO, H)
        fq4(p + 'mlp.down_proj', H, INTERMEDIO)
        for n in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
            bf16(p + n + '.weight', H)

    v, vh, vi, fuera = 'model.vision_tower.', VISION['hidden_size'], VISION['intermediate_size'], 128
    bf16(v + 'patch_embedder.patch_embedding.weight', vh, 1176)
    bf16(v + 'patch_embedder.position_embedding_table.weight', 1024, vh)
    for n in ('ln_pre', 'ln_post'):
        bf16(v + n + '.weight', vh, centro=1.0)
        bf16(v + n + '.bias', vh)
    bf16('model.vision_adapter.fc1.weight', fuera, 4 * vh)
    bf16('model.vision_adapter.fc2.weight', fuera, fuera)
    bf16('model.vision_projection.weight', H, fuera)
    for l in range(VISION['num_hidden_layers']):
        p = f'{v}layers.{l}.'
        for n in ('attn.q_proj', 'attn.k_proj', 'attn.proj'):
            grupos(p + n, vh, vh, 1.0, 32, True)
        grupos(p + 'mlp.fc1', vi, vh, 1.0, 32, True)
        int8(p + 'attn.v_proj', vh, vh)
        int8(p + 'mlp.fc2', vh, vi)
        for n, ancho in (('attn.q_proj', vh), ('attn.k_proj', vh), ('attn.v_proj', vh), ('attn.proj', vh), ('mlp.fc1', vi), ('mlp.fc2', vh)):
            bf16(p + n + '.bias', ancho)
        for n in ('norm1', 'norm2'):
            bf16(p + n + '.weight', vh, centro=1.0)
            bf16(p + n + '.bias', vh)
    t = {k: x.contiguous() for k, x in t.items()}
    save_file(t, str(args.salida / 'model.safetensors'))
    (args.salida / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in t}}))

    theta = config['text_config']['rope_parameters']['rope_theta']
    config['text_config'].update(hidden_size=H, intermediate_size=INTERMEDIO, num_attention_heads=CABEZAS, num_key_value_heads=CABEZAS_KV,
                                 head_dim=DIM, num_hidden_layers=len(TIPOS), layer_types=TIPOS, sliding_window=VENTANA,
                                 layer_rope_theta=[theta if x == 'sliding_attention' else 0 for x in TIPOS])
    config['vision_config'].update(VISION)
    config.update(out_hidden_size=4 * vh, projector_hidden_size=fuera)
    (args.salida / 'config.json').write_text(json.dumps(config, indent=1))
    # La K/V cuantizada nombra las capas completas.
    spec = json.loads((args.salida / 'qat_quantization_spec.json').read_text())
    spec['kv_cache']['layer_indices'] = [i for i, x in enumerate(TIPOS) if x == 'full_attention']
    (args.salida / 'qat_quantization_spec.json').write_text(json.dumps(spec, indent=1))
    print('sintético en', args.salida, f'({len(t)} tensores)')


if __name__ == '__main__':
    main()
