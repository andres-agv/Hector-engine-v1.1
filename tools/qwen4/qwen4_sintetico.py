#!/usr/bin/env python3
"""Fabrica un Qwen4 MoE pequeño con pesos al azar, con el código de transformers (rama main).

    qwen4_sintetico.py <carpeta de salida> --tokenizer <carpeta del Qwen4 real (o de un Qwen3.5/3.6)>

No hay hermano pequeño del Qwen4-35B-A3B. Este tiene su forma en pequeño: capas DeltaNet
(puerta sigmoide) y de atención con puerta, MoE con experto compartido, hyper-connections
de 4 corrientes y la PLE de n-gramas en la capa 2. El indexador QSA va con presupuesto
2.048, así que con secuencias cortas la atención es la completa; `--presupuesto 64` lo hace
elegir desde los 68 tokens, para probar la atención dispersa con secuencias cortas.

Lo guarda como el checkpoint real: nombres `model.language_model.*`, la tabla de n-gramas en
trozos `ngram_embedding.shard_N` y `config.json` con `model_type: qwen4_moe`; con `--mtp`, también
una capa MTP (`mtp.*`, montada como en qwen4_mtp_ref.py). Los pesos van
en FP16, para que la referencia (qwen4_ref.py) y el motor lean los mismos números. El
tokenizer y la plantilla son los del Qwen4 (de su `tokenizer-compat/`); con la carpeta de un
3.5/3.6, los de ese, que comparte vocabulario («the same BPE vocabulary») pero no plantilla.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

import sys
sys.path.insert(0, str(Path(__file__).parent))
from qwen4_mtp_ref import crear_mtp  # noqa: E402

CAPAS = ['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'] * 2
TROZOS = 4    # el checkpoint real parte la tabla de n-gramas en `split_ngram_parts` = 128


def configuracion(vocab, presupuesto=2048):
    """El texto del Qwen4-35B-A3B en pequeño; lo que no se toca, como en el real."""
    return dict(
        model_type='qwen4_moe_text', vocab_size=vocab, hidden_size=512, num_hidden_layers=len(CAPAS),
        layer_types=CAPAS, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_conv_kernel_dim=4, num_experts=32, num_experts_per_tok=4, moe_intermediate_size=256,
        shared_expert_intermediate_size=256, norm_topk_prob=True, hidden_act='silu', output_gate_type='sigmoid',
        rms_norm_eps=1e-6, max_position_embeddings=4096, tie_word_embeddings=False,
        rope_parameters=dict(rope_type='default', rope_theta=10000000, partial_rotary_factor=0.25,
                             mrope_interleaved=True, mrope_section=[6, 5, 5]),
        hc_count=4, hc_lowrank=64,
        ple_layer_ids=[2], ple_embed_dim=512, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=128, seed=1234,
        split_ngram_parts=TROZOS,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=64, indexer_budget=presupuesto,
        indexer_compress_ratio=4,
        bos_token_id=248044, eos_token_id=248044, pad_token_id=None)


@torch.no_grad()
def al_azar(modelo, semilla):
    """Pesos con escala de verdad: los de inicio de transformers dejan la PLE apagada (su
    convolución empieza a cero) y las normas en 1, y así no se comprobaría nada."""
    g = torch.Generator().manual_seed(semilla)
    normal = lambda forma: torch.randn(forma, generator=g)
    for nombre, p in modelo.named_parameters():
        forma = p.shape
        if nombre.endswith('ngram_embedding.weight') or nombre.endswith('embed_tokens.weight'):
            p.copy_(normal(forma))
        elif nombre.endswith('experts.gate_up_proj') or nombre.endswith('experts.down_proj'):
            p.copy_(normal(forma) / math.sqrt(forma[-1]))
        elif nombre.endswith('conv1d.weight'):
            p.copy_(normal(forma) * 0.5)
        elif nombre.endswith('linear_attn.norm.weight'):
            p.copy_(1.0 + normal(forma) * 0.1)          # RMSNormGated: peso tal cual
        elif nombre.endswith('A_log') or nombre.endswith('dt_bias'):
            p.copy_(normal(forma) * 0.5)
        elif p.ndim == 1:
            p.copy_(normal(forma) * 0.1)                 # RMSNorm con (1 + w)
        elif nombre.endswith('mlp.gate.weight'):
            # Enrutador con ganancia: que las probabilidades de los elegidos no queden empatadas.
            p.copy_(normal(forma) * 3.0 / math.sqrt(forma[1]))
        else:
            p.copy_(normal(forma) / math.sqrt(forma[1]))
        # Los mismos números en FP16 que leerá el motor.
        p.copy_(p.half().float())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('salida')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--presupuesto', type=int, default=2048, help='tokens que elige el indexador QSA')
    ap.add_argument('--mtp', action='store_true', help='con una capa MTP (`mtp.*`), como el checkpoint real')
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    origen = Path(args.tokenizer)
    compat = origen / 'tokenizer-compat'
    if compat.is_dir():
        # El Qwen4: tokenizer y plantilla en tokenizer-compat/, los tokens de fin en la raíz.
        for fichero in list(compat.iterdir()) + [origen / 'generation_config.json']:
            if fichero.is_file():
                shutil.copy(fichero, salida / fichero.name)
    else:
        for fichero in origen.iterdir():
            if fichero.is_file() and fichero.suffix != '.safetensors' and fichero.name not in (
                    'config.json', 'model.safetensors.index.json'):
                shutil.copy(fichero, salida / fichero.name)
    real = json.loads((origen / 'config.json').read_text())
    vocab = real.get('text_config', real)['vocab_size']

    texto = configuracion(vocab, args.presupuesto)
    modelo = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**texto)).float().eval()
    al_azar(modelo, args.seed)

    tensores = {}
    for nombre, t in modelo.state_dict().items():
        nombre = 'model.language_model.' + nombre[len('model.'):] if nombre.startswith('model.') else nombre
        t = t.contiguous()
        if t.dtype == torch.float32:
            t = t.half()
        if nombre.endswith('ngram_embedding.weight'):
            for i, trozo in enumerate(t.chunk(TROZOS, dim=0)):
                tensores[nombre.replace('ngram_embedding.weight', 'ngram_embedding.shard_%d.weight' % i)] = \
                    trozo.contiguous()
            continue
        tensores[nombre] = t
    if args.mtp:
        # La capa MTP: transformers no la crea; sus módulos son los de qwen4_mtp_ref.py.
        config = Qwen4MoeTextConfig(**texto)
        for k, (prefijo, modulo) in enumerate(crear_mtp(config).items()):
            al_azar(modulo, args.seed + 100 + k)
            for nombre, t in modulo.state_dict().items():
                tensores['mtp.' + prefijo + nombre] = t.contiguous().half()
    save_file(tensores, str(salida / 'model.safetensors'), metadata={'format': 'pt'})

    config = dict(architectures=['Qwen4MoeForConditionalGeneration'], model_type='qwen4_moe',
                  image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
                  vision_end_token_id=248054, tie_word_embeddings=False, text_config=texto)
    (salida / 'config.json').write_text(json.dumps(config, indent=2))
    total = sum(t.numel() * t.element_size() for t in tensores.values())
    print('%d tensores, %.1f MB, en %s' % (len(tensores), total / 1e6, salida))


if __name__ == '__main__':
    main()
