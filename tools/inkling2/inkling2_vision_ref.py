#!/usr/bin/env python3
"""Referencia de la visión de Inkling 2 con transformers, en FP32, para inkling2_dump (INK_IMAGEN).

    inkling2_vision_ref.py <carpeta del modelo> <carpeta de volcados> --imagen foto.png [--pregunta TEXTO]

Vale para el sintético de inkling2_sintetico.py (con `referencia_hf.pt` y `referencia_vision_hf.pt`) y
para el real (la torre del checkpoint en FP32; el texto con lo denso en FP32 y los expertos bajo demanda,
como inkling2_ref_grande.py).

1. La imagen pasa por el procesador de transformers (Inkling2ImageProcessor: sin redimensionar, relleno
   a múltiplos de 40) y por la torre (Inkling2VisionModel, con el proyector).
2. Un turno de usuario con la imagen y la pregunta, como lo escribe la plantilla, con el marcador
   repetido una vez por token de imagen.
3. Los logits de todos los puestos con el texto forzado: embebidos ya normalizados y, en los puestos del
   marcador, los vectores de la imagen (lo que hace transformers con masked_scatter).

Vuelca `imagen_vectores` [tokens, ancho del texto], `imagen_rejilla` [filas, columnas], `input_ids`,
`generados` (vacío) y `logits_todos` [puestos, vocabulario].
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from inkling2_ref import guardar  # noqa: E402
from inkling2_sintetico import configuracion_hf  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig  # noqa: E402
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor  # noqa: E402
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402


def nombre_original_vision(hf):
    """El tensor del checkpoint de un parámetro de Inkling2VisionModel."""
    fijos = {'embeddings.patch_embedding.weight': 'backbone.embeddings.patch_embedding.weight',
             'embeddings.position_embedding.weight': 'backbone.embeddings.position_embedding',
             'embeddings.class_embedding': 'backbone.embeddings.class_embedding',
             'embeddings.cls_position_embedding': 'backbone.embeddings.cls_position_embedding',
             'pre_layernorm.weight': 'backbone.ln_pre.weight', 'pre_layernorm.bias': 'backbone.ln_pre.bias',
             'merger.linear_1.weight': 'proj_in.weight', 'merger.linear_2.weight': 'proj_out.weight'}
    if hf in fijos:
        return 'model.visual.' + fijos[hf]
    capa, parte = hf.removeprefix('layers.').split('.', 1)
    for a, b in [('layernorm_before.', 'ln_1.'), ('layernorm_after.', 'ln_2.'), ('lambda_1', 'ls_1.gamma'),
                 ('lambda_2', 'ls_2.gamma'), ('mlp.fc1.', 'mlp.c_fc.'), ('mlp.fc2.', 'mlp.c_proj.')]:
        if parte.startswith(a):
            parte = b + parte[len(a):]
            break
    return f'model.visual.backbone.layers.{capa}.{parte}'


def torre(carpeta, config):
    vision = Inkling2VisionModel(Inkling2VisionConfig(**config['vision_config'])).float().eval()
    vision.config._attn_implementation = 'eager'
    sintetica = carpeta / 'referencia_vision_hf.pt'
    if sintetica.exists():
        vision.load_state_dict(torch.load(sintetica), strict=True)
        return vision
    from safetensors import safe_open
    fichero = safe_open(str(carpeta / 'model-00001-of-00001.safetensors'), 'pt')
    vision.load_state_dict({n: fichero.get_tensor(nombre_original_vision(n)).float() for n, _ in vision.state_dict().items()},
                           strict=True)
    return vision


def texto(carpeta, config):
    if (carpeta / 'referencia_hf.pt').exists():
        hf = configuracion_hf(config['text_config'])
        hf._attn_implementation = 'eager'
        modelo = Inkling2LoopForCausalLM(hf).eval()
        modelo.load_state_dict(torch.load(carpeta / 'referencia_hf.pt'), strict=True)
        return modelo, AutoTokenizer.from_pretrained(carpeta)
    from inkling2_ref_grande import cargar
    return cargar(carpeta)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('modelo', type=Path)
    ap.add_argument('volcados', type=Path)
    ap.add_argument('--imagen', type=Path, required=True)
    ap.add_argument('--pregunta', default='Describe this image in one sentence.')
    args = ap.parse_args()
    args.volcados.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.modelo / 'config.json').read_text())

    proc = json.loads((args.modelo / 'processor_config.json').read_text())['image_processor']
    procesador = Inkling2ImageProcessor(**{k: v for k, v in proc.items() if k != 'image_processor_type'})
    entrada = procesador(images=[Image.open(args.imagen)], return_tensors='pt')
    rejilla = entrada['image_grid_thw']
    vision = torre(args.modelo, config)
    vectores = vision(pixel_values=entrada['pixel_values'].float(), image_grid_thw=rejilla).pooler_output
    guardar(args.volcados, 'imagen_vectores', vectores)
    guardar(args.volcados, 'imagen_rejilla', rejilla[0, 1:])
    print(f'imagen: {int(rejilla[0, 1])}×{int(rejilla[0, 2])} tokens, vectores {tuple(vectores.shape)}')
    del vision

    modelo, tokenizer = texto(args.modelo, config)
    marcador = tokenizer.convert_tokens_to_ids('<|unused_200054|>')
    antes = tokenizer.encode('<|message_user|><|content_image|>', add_special_tokens=False)
    despues = tokenizer.encode(f'<|end_message|><|message_user|><|content_text|>{args.pregunta}<|end_message|>',
                               add_special_tokens=False)
    ids = torch.tensor([antes + [marcador] * vectores.shape[0] + despues])
    guardar(args.volcados, 'input_ids', ids[0])
    guardar(args.volcados, 'generados', torch.zeros(0, dtype=torch.long))
    embebidos = modelo.model.embed_tokens(ids).float()
    embebidos[ids == marcador] = vectores.to(embebidos.dtype)
    logits = modelo(inputs_embeds=embebidos, use_cache=False).logits[0]
    guardar(args.volcados, 'logits_todos', logits)
    guardar(args.volcados, 'logits', logits[-1])
    print(f'{ids.shape[1]} puestos; tras la pregunta, el más probable es {logits[-1].argmax().item()}')


if __name__ == '__main__':
    main()
