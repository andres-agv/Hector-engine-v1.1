#!/usr/bin/env python3
"""Fabrica un MiniCPM5 MoE pequeño con pesos al azar, para comparar el motor con la referencia.

    minicpm5_sintetico.py <carpeta de salida> --tokenizer <carpeta del MiniCPM5-15B-A2.5B real>

Tiene la forma del real (capa densa al principio, atención con puerta y sin normas de q y k, MoE
con experto compartido sin puerta, enrutador sigmoide con sesgo y escala, cabeza sin compartir) en
pequeño, y los nombres de su checkpoint: `q_proj` con la puerta y los expertos sueltos
(`mlp.experts.E.gate_proj`…), que es lo que el conversor junta. No sabe nada; sirve para ver que el
motor calcula lo mismo que tools/minicpm5/minicpm5_ref.py, enrutado incluido. Los pesos van en FP16
para que los dos lean los mismos números; el sesgo del enrutador, en FP32 como en el real.

El tokenizer, la plantilla y el vocabulario se copian del modelo real.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

CAPAS, DENSAS = 4, 1
H, INTERMEDIO = 512, 1024
ATENCION = dict(num_attention_heads=4, num_key_value_heads=2, head_dim=128)
MOE = dict(n_routed_experts=32, num_experts_per_tok=8, moe_intermediate_size=256, n_shared_experts=1,
           routed_scaling_factor=2.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('salida')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    origen = Path(args.tokenizer)
    for fichero in origen.iterdir():
        if fichero.is_file() and fichero.suffix != '.safetensors' and fichero.name not in (
                'config.json', 'model.safetensors.index.json') and not fichero.name.startswith('README'):
            shutil.copy(fichero, salida / fichero.name)
    real = json.loads((origen / 'config.json').read_text())
    vocab = real['vocab_size']

    rng = np.random.default_rng(args.seed)
    t = {}

    def lineal(nombre, filas, columnas, ganancia=1.0):
        t[nombre] = (rng.standard_normal((filas, columnas)) * ganancia / np.sqrt(columnas)).astype(np.float16)

    def norma(nombre):
        t[nombre] = (1.0 + rng.standard_normal(H) * 0.1).astype(np.float16)

    t['model.embed_tokens.weight'] = rng.standard_normal((vocab, H)).astype(np.float16)
    lineal('lm_head.weight', vocab, H)
    norma('model.norm.weight')
    nh, nkv, hd = ATENCION['num_attention_heads'], ATENCION['num_key_value_heads'], ATENCION['head_dim']
    E, I = MOE['n_routed_experts'], MOE['moe_intermediate_size']
    for l in range(CAPAS):
        p = 'model.layers.%d.' % l
        norma(p + 'input_layernorm.weight')
        norma(p + 'post_attention_layernorm.weight')
        lineal(p + 'self_attn.q_proj.weight', 2 * nh * hd, H)
        lineal(p + 'self_attn.k_proj.weight', nkv * hd, H)
        lineal(p + 'self_attn.v_proj.weight', nkv * hd, H)
        lineal(p + 'self_attn.o_proj.weight', H, nh * hd, 0.5)
        if l < DENSAS:
            lineal(p + 'mlp.gate_proj.weight', INTERMEDIO, H)
            lineal(p + 'mlp.up_proj.weight', INTERMEDIO, H)
            lineal(p + 'mlp.down_proj.weight', H, INTERMEDIO, 0.5)
            continue
        lineal(p + 'mlp.gate.weight', E, H, 3.0)
        # El sesgo cambia la elección: del orden de las diferencias entre sigmoides.
        t[p + 'mlp.gate.e_score_correction_bias'] = (rng.standard_normal(E) * 0.05).astype(np.float32)
        for nombre in ('gate_proj', 'up_proj'):
            lineal(p + 'mlp.shared_experts.%s.weight' % nombre, I, H)
        lineal(p + 'mlp.shared_experts.down_proj.weight', H, I, 0.5)
        for e in range(E):
            lineal(p + 'mlp.experts.%d.gate_proj.weight' % e, I, H)
            lineal(p + 'mlp.experts.%d.up_proj.weight' % e, I, H)
            lineal(p + 'mlp.experts.%d.down_proj.weight' % e, H, I, 0.5)
    save_file(t, str(salida / 'model.safetensors'))

    config = dict(real)
    config.update(num_hidden_layers=CAPAS, first_k_dense_replace=DENSAS, hidden_size=H, intermediate_size=INTERMEDIO,
                  max_position_embeddings=4096, torch_dtype='float16', **ATENCION, **MOE)
    (salida / 'config.json').write_text(json.dumps(config, indent=2))
    print('sintético en', salida, '(%d tensores)' % len(t))


if __name__ == '__main__':
    main()
