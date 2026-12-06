#!/usr/bin/env python3
"""Referencia de FLUX.2 [klein] con diffusers, en CPU y fp32, con volcados para comparar el motor.

    flux2_ref.py <checkpoint/> <salida/> [--prompt "..."] [--size 512 | --width W --height H]
                 [--steps 4] [--seed 0] [--imagen ref.png ...] [--bloques] [--embeds prompt_embeds.npy]

Con --imagen, edición: cada imagen de referencia pasa por el codificador del VAE y entra al DiT como
tokens propios (el prompt dice qué hacer con ella). Con --embeds, el DiT recibe esos embeddings del
prompt (512 × 7680, los del motor por ejemplo) en vez de los del codificador de referencia.

Hace lo mismo que `Flux2KleinPipeline` en dos fases, para que quepa en ~20 GB de RAM: primero el
codificador de texto (Qwen3 recortado a las capas que se usan) y, liberado ese, el DiT y el VAE.
Guarda en <salida>/ (npy, fp32 salvo los ids):

    input_ids, attention_mask        los 512 tokens del prompt con su relleno
    text_layer{9,18,27}              estados ocultos de esas capas (hidden_states[k] de HF)
    prompt_embeds                    las tres concatenadas por canal: 512 × 7680
    noise                            latentes iniciales empaquetados: tokens × 128
    sigmas, timesteps                del programador, tras el desplazamiento
    step{i}_in, step{i}_out          entrada y velocidad del DiT en cada paso
    step0_double{j}_img/_txt, step0_single{j}   con --bloques: salida de cada bloque en el paso 0
    ref_image{n}                     con --imagen: la referencia n tal como entra al VAE, 3 × H × W en [−1, 1]
    ref_latents                      con --imagen: sus latentes empaquetados y normalizados, tokens × 128
    latents_final                    latentes al acabar, empaquetados
    latents_vae                      ya desnormalizados y desparcheados: 32 × H/8 × W/8
    image                            H × W × 3 en [0, 1], y image.png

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
    a = a.numpy() if a.dtype in (torch.int64, torch.int32) else a.float().numpy()
    np.save(salida / (nombre + '.npy'), a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('salida')
    ap.add_argument('--prompt', default='A red fox sitting in a snowy forest at sunrise, photograph')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--width', type=int)
    ap.add_argument('--height', type=int)
    ap.add_argument('--imagen', nargs='+', help='imágenes de referencia (edición)')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bloques', action='store_true', help='vuelca la salida de cada bloque en el paso 0')
    ap.add_argument('--embeds', help='embeddings del prompt para el DiT, en vez de los de referencia')
    args = ap.parse_args()
    ancho, alto = args.width or args.size, args.height or args.size
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    carpeta = Path(args.modelo)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel, FlowMatchEulerDiscreteScheduler

    capas = (9, 18, 27)
    tokenizer = AutoTokenizer.from_pretrained(str(carpeta / 'tokenizer'))

    # Fase 1: el codificador. hidden_states[k] es la entrada de la capa k (la salida de k capas) y el
    # último elemento de la tupla va normalizado: con max(capas)+1 capas, hidden_states[27] es la
    # salida de las capas 0..26 sin normalizar, igual que con el modelo entero.
    codificador = Qwen3ForCausalLM.from_pretrained(str(carpeta / 'text_encoder'), dtype=torch.bfloat16)
    codificador.model.layers = codificador.model.layers[:max(capas) + 1]
    codificador.config.num_hidden_layers = max(capas) + 1
    codificador = codificador.float().eval()
    texto = tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    entrada = tokenizer(texto, return_tensors='pt', padding='max_length', truncation=True, max_length=512)
    guarda(salida, 'input_ids', entrada['input_ids'][0])
    guarda(salida, 'attention_mask', entrada['attention_mask'][0])
    hs = codificador(input_ids=entrada['input_ids'], attention_mask=entrada['attention_mask'],
                     output_hidden_states=True, use_cache=False).hidden_states
    for k in capas:
        guarda(salida, 'text_layer%d' % k, hs[k][0])
    # Lo mismo que _get_qwen3_prompt_embeds: [B, 3, L, D] → [B, L, 3·D].
    prompt_embeds = torch.stack([hs[k] for k in capas], dim=1).permute(0, 2, 1, 3).reshape(1, 512, -1)
    guarda(salida, 'prompt_embeds', prompt_embeds[0])
    reales = int(entrada['attention_mask'].sum())
    if args.embeds:
        prompt_embeds = torch.from_numpy(np.load(args.embeds)).float()[None]
        assert prompt_embeds.shape == (1, 512, 7680), prompt_embeds.shape
    print('texto: %d tokens reales de 512, lado del relleno %s' % (reales, tokenizer.padding_side), flush=True)
    del codificador, hs
    gc.collect()

    # Fase 2: DiT y VAE en fp32.
    transformer = Flux2Transformer2DModel.from_pretrained(str(carpeta / 'transformer'), dtype=torch.float32).eval()
    vae = AutoencoderKLFlux2.from_pretrained(str(carpeta / 'vae'), dtype=torch.float32).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(carpeta / 'scheduler'))
    pipe = Flux2KleinPipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=tokenizer,
                              transformer=transformer, is_distilled=True)

    paso = {'i': 0}
    def antes(_m, _args, kwargs):
        guarda(salida, 'step%d_in' % paso['i'], kwargs['hidden_states'][0])
        if paso['i'] == 0:
            guarda(salida, 'noise', kwargs['hidden_states'][0])
    def despues(_m, _args, _kwargs, out):
        guarda(salida, 'step%d_out' % paso['i'], out[0][0])
        print('paso %d hecho' % paso['i'], flush=True)
        paso['i'] += 1
    transformer.register_forward_pre_hook(antes, with_kwargs=True)
    transformer.register_forward_hook(despues, with_kwargs=True)
    if args.bloques:
        for j, b in enumerate(transformer.transformer_blocks):
            def doble(_m, _a, out, j=j):
                if paso['i'] == 0:
                    guarda(salida, 'step0_double%d_txt' % j, out[0][0])
                    guarda(salida, 'step0_double%d_img' % j, out[1][0])
            b.register_forward_hook(doble)
        for j, b in enumerate(transformer.single_transformer_blocks):
            def simple(_m, _a, out, j=j):
                if paso['i'] == 0:
                    guarda(salida, 'step0_single%d' % j, out[0])
            b.register_forward_hook(simple)

    from PIL import Image
    referencias = [Image.open(r).convert('RGB') for r in args.imagen] if args.imagen else None
    codifica = pipe._encode_vae_image
    vistas = {'n': 0}
    def encode_vae_image(image, generator):
        guarda(salida, 'ref_image%d' % vistas['n'], image[0])
        vistas['n'] += 1
        return codifica(image=image, generator=generator)
    pipe._encode_vae_image = encode_vae_image
    prepara = pipe.prepare_image_latents
    def prepare_image_latents(*a, **k):
        latentes_ref, ids = prepara(*a, **k)
        guarda(salida, 'ref_latents', latentes_ref[0])
        return latentes_ref, ids
    pipe.prepare_image_latents = prepare_image_latents
    generador = torch.Generator('cpu').manual_seed(args.seed)
    latentes = pipe(image=referencias, prompt_embeds=prompt_embeds, height=alto, width=ancho,
                    num_inference_steps=args.steps, guidance_scale=1.0, generator=generador,
                    output_type='latent').images
    guarda(salida, 'sigmas', pipe.scheduler.sigmas)
    guarda(salida, 'timesteps', pipe.scheduler.timesteps)
    guarda(salida, 'latents_vae', latentes[0])

    imagen = vae.decode(latentes, return_dict=False)[0]
    imagen = (imagen / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0)
    guarda(salida, 'image', imagen)
    Image.fromarray((imagen.numpy() * 255).round().astype('uint8')).save(salida / 'image.png')
    (salida / 'ref.json').write_text(json.dumps({
        'prompt': args.prompt, 'width': ancho, 'height': alto, 'steps': args.steps, 'seed': args.seed,
        'references': args.imagen or [],
        'real_tokens': reales, 'padding_side': tokenizer.padding_side,
        'sigmas': [float(s) for s in pipe.scheduler.sigmas], 'timesteps': [float(t) for t in pipe.scheduler.timesteps],
    }, indent=1))
    print('hecho en', salida)


if __name__ == '__main__':
    main()
