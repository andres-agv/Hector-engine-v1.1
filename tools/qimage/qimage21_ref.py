#!/usr/bin/env python3
"""Referencia de Qwen-Image-2.1 (hex-image) con diffusers, en CPU, con volcados para comparar el motor.

    qimage21_ref.py <checkpoint/> <salida/> [--prompt "..."] [--size 512 | --width W --height H]
                    [--seed 0] [--imagen ref.png ...] [--resolucion 1024] [--bloques]

Pesos en bf16 (su precisión original) y cálculo en fp32 capa a capa: cada capa del codificador y
cada bloque del DiT pasan a fp32 justo antes de correr y vuelven a bf16 después, así que la
referencia es exacta respecto al checkpoint sin pasar de ~17 GB de RAM. Dos fases, como
Flux2: primero el codificador (Qwen3-VL) y, liberado ese, el DiT y el VAE.

Guarda en <salida>/ (npy, fp32 salvo los ids):

    input_ids                        el prompt con la plantilla del pipeline
    text_layer{k}                    con --bloques: salida de las capas 0, 17 y 35 del codificador
    prompt_embeds, image_pad_mask    lo que recibe el DiT (sin los tokens del system)
    noise                            latentes iniciales empaquetados: tokens × 64
    sigmas, timesteps                del programador
    step{i}_in, step{i}_out          entrada y velocidad del DiT en cada paso (solo la imagen)
    step0_block{j}                   con --bloques: residuo tras el bloque j en el paso 0
    ref_latents                      con --imagen: los latentes de las referencias (tokens × 64)
    latents_final                    latentes al acabar, empaquetados
    latents_vae                      desempaquetados y desnormalizados: 64 × H/16 × W/16
    image_rgba                       la salida del VAE: 4 × H × W en [−1, 1]
    image                            H × W × 3 en [0, 1] (los tres primeros canales), y image.png
    vision_embeds, vision_deepstack{j}   con --imagen: salida de la torre (tokens × 4096) y de cada deepstack
    vae_input{n}                     con --imagen: la referencia n tal como entra al VAE, 4 × H × W en [−1, 1]

Con --imagen, el tamaño de salida es el área de --resolucion (1024 por defecto, el del pipeline)
con el aspecto de la última referencia, y cada referencia se lleva a esa misma área.

Usa el entorno de ~/.local/share/hector-ref (torch, transformers y diffusers main).
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch


def guarda(salida, nombre, tensor):
    a = tensor.detach().cpu()
    a = a.numpy() if a.dtype in (torch.int64, torch.int32, torch.bool) else a.float().numpy()
    np.save(salida / (nombre + '.npy'), a)


def fp32_por_capa(modulos):
    """Cada módulo pasa a fp32 antes de correr y vuelve a bf16 al acabar."""
    def sube(mod, _args):
        mod.float()        # sin devolver nada: lo que devuelve un gancho sustituye a la entrada
    def baja(mod, _args, _out):
        mod.to(torch.bfloat16)
    for m in modulos:
        m.register_forward_pre_hook(sube)
        m.register_forward_hook(baja)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('salida')
    ap.add_argument('--prompt', default='A red fox sitting in a snowy forest at sunrise, photograph')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--width', type=int)
    ap.add_argument('--height', type=int)
    ap.add_argument('--imagen', nargs='+', help='imágenes de referencia (edición)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resolucion', type=int, default=1024, help='output_resolution del pipeline (con --imagen)')
    ap.add_argument('--bloques', action='store_true', help='vuelca capas del codificador y bloques del DiT')
    args = ap.parse_args()
    ancho, alto = args.width or args.size, args.height or args.size
    if args.imagen and not (args.width or args.height):
        ancho = alto = None   # los decide el pipeline con el aspecto de la última referencia
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    from PIL import Image
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline,
                           QwenImage21Transformer2DModel)

    procesador = Qwen3VLProcessor.from_pretrained(str(carpeta / 'processor'))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(carpeta / 'scheduler'))
    indice = json.loads((carpeta / 'model_index.json').read_text())
    referencias = [Image.open(r) for r in args.imagen] if args.imagen else None

    # Fase 1: el codificador.
    codificador = Qwen3VLForConditionalGeneration.from_pretrained(str(carpeta / 'text_encoder'), dtype=torch.bfloat16).eval()
    codificador.lm_head = torch.nn.Identity()   # los logits no se usan: solo los estados ocultos
    texto = codificador.model.language_model
    fp32_por_capa(list(texto.layers) + [texto.embed_tokens, texto.norm, codificador.model.visual])
    pipe = QwenImage21Pipeline(scheduler=scheduler, vae=None, text_encoder=codificador, processor=procesador,
                               transformer=None, sample_sigmas=indice.get('sample_sigmas'))
    capturas = {}
    if args.bloques:
        for k in (0, 17, len(texto.layers) - 1):
            texto.layers[k].register_forward_hook(
                lambda _m, _a, out, k=k: capturas.__setitem__(k, out[0] if isinstance(out, tuple) else out))
    llamada = Qwen3VLProcessor.__call__
    def procesa(self, *a, **kw):
        r = llamada(self, *a, **kw)
        if 'texto' not in capturas and isinstance(r.get('input_ids'), torch.Tensor) and kw.get('text'):
            capturas['texto'] = True   # el del prompt; el pipeline también tokeniza el system al construirse
            guarda(salida, 'input_ids', r['input_ids'][0])
        return r
    Qwen3VLProcessor.__call__ = procesa
    entradas = None
    if referencias:
        # Lo mismo que __call__: cada referencia a 1024² de área con su aspecto.
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
        entradas = []
        for img in referencias:
            img = img.convert('RGBA')
            w, h, _ = calculate_dimensions(args.resolucion ** 2, img.size[0] / img.size[1])
            entradas.append(pipe.image_processor.resize(img, width=w, height=h))
    def vision(_m, _a, out):
        guarda(salida, 'vision_embeds', out.pooler_output)
        for j, d in enumerate(out.deepstack_features):
            guarda(salida, 'vision_deepstack%d' % j, d)
    codificador.model.visual.register_forward_hook(vision)
    prompt_embeds, mask, image_pad_mask = pipe.encode_prompt(prompt=args.prompt, image=entradas, device='cpu')
    for k, v in capturas.items():
        if isinstance(k, int):
            guarda(salida, 'text_layer%d' % k, v[0])
    guarda(salida, 'prompt_embeds', prompt_embeds[0])
    guarda(salida, 'image_pad_mask', image_pad_mask[0])
    print('codificador: %d posiciones para el DiT' % prompt_embeds.shape[1], flush=True)
    del pipe, codificador, texto
    gc.collect()

    # Fase 2: DiT (bf16 guardado, fp32 por bloque) y VAE en fp32.
    vae = AutoencoderKLQwenImage21.from_pretrained(str(carpeta / 'vae'), dtype=torch.float32).eval()
    transformer = QwenImage21Transformer2DModel.from_pretrained(str(carpeta / 'transformer'), dtype=torch.bfloat16).eval()
    fp32_por_capa(list(transformer.transformer_blocks))
    for nombre in ('time_text_embed', 'txt_in', 'img_in', 'modulation', 'norm_out', 'proj_out'):
        getattr(transformer, nombre).float()
    pipe = QwenImage21Pipeline(scheduler=scheduler, vae=vae, text_encoder=None, processor=procesador,
                               transformer=transformer, sample_sigmas=indice.get('sample_sigmas'))

    paso = {'i': 0}
    def objetivo(kwargs):   # tokens de la imagen que se genera: los últimos
        _, h, w = kwargs['img_shapes'][0][-1]
        return h * w
    def antes(_m, _args, kwargs):
        n = objetivo(kwargs)
        if paso['i'] == 0:
            guarda(salida, 'noise', kwargs['hidden_states'][0, -n:])
            if kwargs['hidden_states'].shape[1] > n:
                guarda(salida, 'ref_latents', kwargs['hidden_states'][0, :-n])
        guarda(salida, 'step%d_in' % paso['i'], kwargs['hidden_states'][0, -n:])
        kwargs['hidden_states'] = kwargs['hidden_states'].float()
        kwargs['encoder_hidden_states'] = kwargs['encoder_hidden_states'].float()
        paso['n'] = n
        return _args, kwargs
    def despues(_m, _args, _kwargs, out):
        guarda(salida, 'step%d_out' % paso['i'], out[0][0, -paso['n']:])
        print('paso %d hecho' % paso['i'], flush=True)
        paso['i'] += 1
    transformer.register_forward_pre_hook(antes, with_kwargs=True)
    transformer.register_forward_hook(despues, with_kwargs=True)
    if args.bloques:
        for j, b in enumerate(transformer.transformer_blocks):
            def bloque(_m, _a, out, j=j):
                if paso['i'] == 0:
                    guarda(salida, 'step0_block%d' % j, out[0])
            b.register_forward_hook(bloque)

    codifica = pipe._encode_vae_image
    vistas = {'n': 0}
    def encode_vae_image(image, generator):
        guarda(salida, 'vae_input%d' % vistas['n'], image[0, :, 0])
        vistas['n'] += 1
        return codifica(image=image, generator=generator)
    pipe._encode_vae_image = encode_vae_image
    # El codificador ya no está: encode_prompt devuelve lo de la fase 1 (con referencias, __call__ no
    # deja pasar image_pad_mask junto a prompt_embeds).
    pipe.encode_prompt = lambda **_kw: (prompt_embeds.float(), mask, image_pad_mask)
    generador = torch.Generator('cpu').manual_seed(args.seed)
    latentes = pipe(prompt=args.prompt, image=referencias, height=alto, width=ancho, generator=generador,
                    output_type='latent', output_resolution=args.resolucion).images
    if ancho is None:   # el tamaño que eligió el pipeline
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
        ancho, alto, _ = calculate_dimensions(args.resolucion ** 2, referencias[-1].size[0] / referencias[-1].size[1])
        ancho, alto = ancho // 32 * 32, alto // 32 * 32
    guarda(salida, 'sigmas', pipe.scheduler.sigmas)
    guarda(salida, 'timesteps', pipe.scheduler.timesteps)
    guarda(salida, 'latents_final', latentes[0])
    # Lo mismo que el final de __call__: desempaquetar, deshacer la normalización y decodificar.
    z = pipe._unpack_latents(latentes, alto, ancho, pipe.vae_scale_factor).float()
    cfg = pipe.vae.config
    z = z * torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1) + torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1)
    guarda(salida, 'latents_vae', z[0, :, 0])
    imagen = pipe.vae.decode(z, return_dict=False)[0][:, :, 0]
    print('VAE:', tuple(imagen.shape), flush=True)
    guarda(salida, 'image_rgba', imagen[0])
    imagen = (imagen[:, :3] / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0)
    guarda(salida, 'image', imagen)
    Image.fromarray((imagen.numpy() * 255).round().astype('uint8')).save(salida / 'image.png')
    (salida / 'ref.json').write_text(json.dumps({
        'prompt': args.prompt, 'width': ancho, 'height': alto, 'seed': args.seed, 'references': args.imagen or [],
        'sigmas': [float(s) for s in pipe.scheduler.sigmas], 'timesteps': [float(t) for t in pipe.scheduler.timesteps],
    }, indent=1))
    print('hecho en', salida)


if __name__ == '__main__':
    main()
