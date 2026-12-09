#!/usr/bin/env python3
"""Fabrica un Inkling 2 (bucle) pequeño con pesos al azar, con el código de transformers.

    inkling2_sintetico.py <carpeta de salida> --tokenizer <carpeta del Inkling-2-Mini real>

Tiene la forma del Inkling-2-Mini en pequeño: atención local y global sin RoPE (sesgo relativo
por tabla, sumideros, convoluciones cortas, la dinámica en las globales), residuo por atención de
bloques, capas en bucle con mensajes entre pasadas y MoE con SwiGLU con softcaps. Los tamaños
que tocan la posición (ventana, alcance del sesgo, suelo de la escala logarítmica) son pequeños
para que una prueba corta pase por todos los casos.

Lo guarda como el checkpoint real: nombres originales `model.llm.*` (los que escribe
`save_pretrained` con las operaciones inversas de transformers), `config.json` con el formato
original (`local_layer_ids`, `loop_config`) y los expertos cuantizados como los del real: NVFP4
(dos E2M1 por byte, escala E4M3 por 16, factor por experto `amax / outer_scale_denominator`) en
todas las capas menos la última, que va en MXFP8 (E4M3 con escala E8M0 por 32). Los pesos del
modelo en memoria se sustituyen por los descuantizados, así que la referencia (inkling2_ref.py)
y el motor leen los mismos números. El resto va en BF16, como en el real.

Lleva también una torre de visión pequeña (2 capas de 64, rejilla de posición 8×8, proyector a 128) con
pesos al azar y los nombres originales (`model.visual.*`); su estado de transformers va en
`referencia_vision_hf.pt` para inkling2_vision_ref.py.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

CAPAS = 8
GLOBALES = [3, 7]          # una dentro del bucle y otra fuera
BLOQUE = 2                 # capas por bloque del residuo por atención
BUCLE = dict(core_start=2, core_end=6, num_passes=3, gate_rank=16, is_varloop=False)
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FICHEROS_TOKENIZER = ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja',
                      'generation_config.json', 'processor_config.json']
# La torre de visión en pequeño (la del real: 23 capas de 1024, rejilla 32, proyector a 4096).
VISION = dict(hidden_size=64, num_attention_heads=4, num_hidden_layers=2, posemb_grid_size=8, projection_hidden_dim=128)


def configuracion_original(real, top_k=4):
    """El `text_config` del real con los tamaños pequeños, en su formato original."""
    texto = dict(real['text_config'])
    texto.update(hidden_size=512, num_hidden_layers=CAPAS, num_attention_heads=4, num_key_value_heads=2,
                 head_dim=128, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=128,
                 sliding_window_size=16, rel_extent=24, log_scaling_n_floor=8,
                 local_layer_ids=[i for i in range(CAPAS) if i not in GLOBALES],
                 n_layers_per_attn_res_block=BLOQUE, n_routed_experts=16, num_experts_per_tok=top_k,
                 intermediate_size=256, loop_config=BUCLE,
                 # transformers no lee `local_layer_ids` (saca los tipos de una fórmula que solo vale
                 # para el real); con `layer_types` su cargador también lee este.
                 layer_types=['hybrid' if i in GLOBALES else 'hybrid_sliding' for i in range(CAPAS)])
    return dict(dtype='bfloat16', architectures=['Inkling2LoopForConditionalGeneration'], model_type='inkling2_loop',
                eos_token_id=real['eos_token_id'], text_config=texto,
                vision_config=dict(real['vision_config'], text_hidden_size=texto['hidden_size'], **VISION),
                quantization_config=dict(quant_method='modelopt', quant_algo='NVFP4'))


def configuracion_hf(texto):
    """Lo mismo para la clase de transformers, que no lee `local_layer_ids`."""
    claves = {k: v for k, v in texto.items() if k in Inkling2LoopTextConfig.__dataclass_fields__}
    claves.pop('intermediate_size', None)
    if 'layer_types' not in claves:
        ids = set(texto['local_layer_ids'])
        claves['layer_types'] = ['hybrid_sliding' if i in ids else 'hybrid' for i in range(texto['num_hidden_layers'])]
    return Inkling2LoopTextConfig(**claves, loop_config=texto['loop_config'],
                                  intermediate_size=texto['intermediate_size'], tie_word_embeddings=False)


@torch.no_grad()
def al_azar(modelo, semilla):
    """Pesos con escala: los de inicio de transformers dejan a cero las consultas del residuo por
    bloques y las tomas estáticas, y así no se comprobaría nada."""
    g = torch.Generator().manual_seed(semilla)
    normal = lambda forma: torch.randn(forma, generator=g)
    for nombre, p in modelo.named_parameters():
        forma = p.shape
        if nombre.endswith('embed_tokens.weight'):
            p.copy_(normal(forma))
        elif nombre.endswith('.query'):
            p.copy_(normal(forma) * 2.0)            # consultas del residuo y de los mensajes
        elif nombre.endswith('experts.gate_up_proj') or nombre.endswith('experts.down_proj'):
            p.copy_(normal(forma) / math.sqrt(forma[-1]))
        elif nombre.endswith('conv1d.weight') or nombre.endswith('static_weight'):
            p.copy_(normal(forma) * 0.5)
        elif nombre.endswith('.scale'):
            p.copy_(1.0 + normal(forma) * 0.3)       # escalas de los recortes L2
        elif nombre.endswith('relative_position_bias.proj'):
            p.copy_(normal(forma) * 0.5)
        elif p.ndim == 1:
            p.copy_(1.0 + normal(forma) * 0.1)       # RMSNorm con el peso tal cual
        elif nombre.endswith('mlp.gate.weight'):
            p.copy_(normal(forma) * 3.0 / math.sqrt(forma[1]))
        elif nombre.endswith('forget_gate_proj.weight') or nombre.endswith('message_gate_proj.weight'):
            p.copy_(normal(forma) * 0.5 / math.sqrt(forma[1]))
        else:
            p.copy_(normal(forma) / math.sqrt(forma[1]))
        # En el checkpoint van en BF16 (las consultas y los sesgos del router, en FP32).
        if not nombre.endswith('.query'):
            p.copy_(p.bfloat16().float())
    for nombre, b in modelo.named_buffers():
        if nombre.endswith('e_score_correction_bias'):
            b.copy_(normal(b.shape) * 0.1)


def nvfp4(w):
    """[E, filas, columnas] → (códigos [E, filas, columnas/2] u8, escala [E, filas, columnas/16] E4M3,
    amax [E], denominador [1], descuantizado)."""
    E, filas, columnas = w.shape
    amax = w.abs().amax(dim=(1, 2)).float()
    denominador = torch.tensor([6.0 * 448.0])
    factor = amax / denominador                              # escala global por experto
    bloques = w.float().view(E, filas, columnas // 16, 16)
    escala = (bloques.abs().amax(-1) / 6.0 / factor[:, None, None]).clamp(max=448.0)
    escala = escala.to(torch.float8_e4m3fn)
    total = escala.float() * factor[:, None, None]
    x = bloques / total.clamp(min=1e-30)[..., None]
    indice = (x.abs()[..., None] - E2M1).abs().argmin(-1)
    codigo = indice | ((x < 0).long() << 3)
    valores = E2M1[indice] * torch.where(x < 0, -1.0, 1.0) * total[..., None]
    codigo = codigo.view(E, filas, columnas).to(torch.uint8)
    empaquetado = codigo[..., 0::2] | (codigo[..., 1::2] << 4)
    return empaquetado, escala, amax, denominador, valores.view(E, filas, columnas)


def mxfp8(w):
    """[E, filas, columnas] → (valores E4M3, escala E8M0 u8 [E, filas, columnas/32], descuantizado)."""
    E, filas, columnas = w.shape
    bloques = w.float().view(E, filas, columnas // 32, 32)
    exponente = torch.ceil(torch.log2(bloques.abs().amax(-1).clamp(min=1e-30) / 448.0)).clamp(-127, 127)
    valores = (bloques / torch.exp2(exponente)[..., None]).to(torch.float8_e4m3fn)
    escala = (exponente + 127).to(torch.uint8)
    descuantizado = valores.float() * torch.exp2(exponente)[..., None]
    return valores.view(E, filas, columnas), escala, descuantizado.view(E, filas, columnas)


def intercalar(t):
    """gate_up [E, 2I, H] de transformers → w13 del original (fila par gate, impar up)."""
    E, dos_i, H = t.shape
    return t.view(E, 2, dos_i // 2, H).transpose(1, 2).reshape(E, dos_i, H)


def separar(t):
    E, dos_i, H = t.shape
    return t.view(E, dos_i // 2, 2, H).transpose(1, 2).reshape(E, dos_i, H)


@torch.no_grad()
def cuantizar_expertos(modelo, tensores):
    """Cuantiza los expertos como el real y deja en el modelo los valores descuantizados."""
    for i, capa in enumerate(modelo.model.layers):
        expertos = capa.mlp.experts
        base = f'model.llm.layers.{i}.mlp.experts.'
        for nombre, peso, hf in (('w13', intercalar(expertos.gate_up_proj), 'gate_up_proj'),
                                 ('w2', expertos.down_proj, 'down_proj')):
            if i == CAPAS - 1:
                valores, escala, plano = mxfp8(peso)
                tensores[base + nombre + '_weight'] = valores
                tensores[base + nombre + '_weight_scale'] = escala
            else:
                codigos, escala, amax, denominador, plano = nvfp4(peso)
                tensores[base + nombre + '_weight'] = codigos
                tensores[base + nombre + '_weight_scale'] = escala
                tensores[base + nombre + '_weight_amax'] = amax
                tensores[base + nombre + '_weight_outer_scale_denominator'] = denominador
            getattr(expertos, hf).copy_(separar(plano) if nombre == 'w13' else plano)


@torch.no_grad()
def torre_al_azar(config, semilla):
    """La torre de visión con pesos al azar, redondeados a BF16, y sus tensores con los nombres originales."""
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
    sys.path.insert(0, str(Path(__file__).parent))
    from inkling2_vision_ref import nombre_original_vision
    torre = Inkling2VisionModel(Inkling2VisionConfig(**config)).float().eval()
    g = torch.Generator().manual_seed(semilla + 1)
    for nombre, p in torre.named_parameters():
        ruido = torch.randn(p.shape, generator=g)
        if nombre.endswith('lambda_1') or nombre.endswith('lambda_2'):
            p.copy_(0.5 + 0.2 * ruido)                       # layer scale
        elif p.ndim == 1 and ('layernorm' in nombre or 'pre_layernorm' in nombre) and nombre.endswith('weight'):
            p.copy_(1.0 + 0.1 * ruido)
        elif p.ndim == 1:
            p.copy_(0.2 * ruido)                             # sesgos, CLS y su posición
        elif nombre.endswith('position_embedding.weight'):
            p.copy_(0.5 * ruido)
        else:
            p.copy_(ruido / math.sqrt(p.shape[1]))
        p.copy_(p.bfloat16().float())
    tensores = {nombre_original_vision(n): t.bfloat16().contiguous() for n, t in torre.state_dict().items()}
    return torre.state_dict(), tensores


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('salida', type=Path)
    ap.add_argument('--tokenizer', type=Path, required=True, help='carpeta del Inkling-2-Mini real')
    ap.add_argument('--semilla', type=int, default=1234)
    ap.add_argument('--top-k', type=int, default=4,
                    help='expertos por token (de 16); con 16 no hay elección que un redondeo pueda cambiar')
    args = ap.parse_args()

    real = json.loads((args.tokenizer / 'config.json').read_text())
    original = configuracion_original(real, args.top_k)
    modelo = Inkling2LoopForCausalLM(configuracion_hf(original['text_config'])).eval()
    al_azar(modelo, args.semilla)

    args.salida.mkdir(parents=True, exist_ok=True)
    temporal = args.salida / 'hf_temporal'
    modelo.save_pretrained(temporal)                     # nombres originales
    tensores = load_file(temporal / 'model.safetensors')
    shutil.rmtree(temporal)
    for k in [k for k in tensores if '.mlp.experts.' in k]:
        del tensores[k]
    cuantizar_expertos(modelo, tensores)
    vision_hf, vision = torre_al_azar(original['vision_config'], args.semilla)
    for k, t in tensores.items():
        if t.dtype == torch.float32 and not (k.startswith('model.llm.attn_res') or k.endswith('mlp.gate.bias')
                                             or 'middle_cycle' in k or '_amax' in k or 'denominator' in k):
            tensores[k] = t.bfloat16()
    tensores.update(vision)
    save_file({k: v.contiguous() for k, v in tensores.items()}, args.salida / 'model-00001-of-00001.safetensors')
    indice = dict(metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensores.values())),
                  weight_map={k: 'model-00001-of-00001.safetensors' for k in sorted(tensores)})
    (args.salida / 'model.safetensors.index.json').write_text(json.dumps(indice, indent=2) + '\n')
    (args.salida / 'config.json').write_text(json.dumps(original, indent=2) + '\n')
    for f in FICHEROS_TOKENIZER:
        if (args.tokenizer / f).exists():
            shutil.copy(args.tokenizer / f, args.salida / f)
    # La referencia carga este estado: los expertos descuantizados, sin pasar por el cargador.
    torch.save(modelo.state_dict(), args.salida / 'referencia_hf.pt')
    torch.save(vision_hf, args.salida / 'referencia_vision_hf.pt')
    print(f'{sum(t.numel() for t in tensores.values()) / 1e6:.1f} M valores en {args.salida}')


if __name__ == '__main__':
    main()
