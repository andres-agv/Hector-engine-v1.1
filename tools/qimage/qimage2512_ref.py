#!/usr/bin/env python3
"""Referencia de Qwen-Image-2512 con la LoRA Lightning, con diffusers en CPU, con volcados para comparar el motor.

    qimage2512_ref.py <checkpoint/> <lora.safetensors> <salida/> [--prompt "..."] [--size 512 | --width W --height H]
                      [--seed 0] [--pasos 8] [--dit-bloques N] [--bloques]

Lo mismo que el HNF del conversor (`hnf10 convert --lora ... --pasos 8`, docs/HNFV10.md §22 del
conversor): la LoRA fusionada (W + alpha/rango · up·down) y los pasos fijos de Lightning. La
modulación la calcula diffusers con sus módulos (el HNF la trae en tablas), con el paso redondeado
a BF16 como en la tubería real.

Memoria: el codificador se carga entero en bf16 (16,6 GB) y corre en fp32 capa a capa. El DiT
(41 GB en bf16) no cabe: cada bloque se lee del fichero en fp32, con la LoRA sumada, justo antes de
correr y se suelta después. Con --dit-bloques N solo corren los N primeros bloques, para el HNF de
prueba del conversor (`--bloques N`).

Guarda en <salida>/ (npy, fp32 salvo los ids):

    input_ids                        el prompt con la plantilla del pipeline (todos los tokens)
    text_layer{k}                    con --bloques: salida de las capas 0, 13 y 27 del codificador
    prompt_embeds                    lo que recibe el DiT: tokens × 3584 (sin los 34 del system)
    noise                            latentes iniciales empaquetados: tokens × 64
    sigmas, timesteps                del programador (sigmas con el 0 final)
    step{i}_in, step{i}_out          entrada y velocidad del DiT en cada paso
    step{i}_mod_block{j}             salida de img_mod y txt_mod del bloque j (0 y el último) en el paso i:
                                     2 × 18432, para comparar con las tablas `dit.blockN.{img,txt}.mod` del HNF
    step0_block{j}_img, _txt         con --bloques: las dos corrientes tras el bloque j en el paso 0
    latents_final                    latentes al acabar, empaquetados
    latents_vae                      desempaquetados y desnormalizados: 16 × H/8 × W/8
    image                            H × W × 3 en [0, 1], y image.png

Usa el entorno de ~/.local/share/hector-ref (torch, transformers y diffusers main).
"""
import argparse
import gc
import json
import math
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
        mod.float()
    def baja(mod, _args, _out):
        mod.to(torch.bfloat16)
    for m in modulos:
        m.register_forward_pre_hook(sube)
        m.register_forward_hook(baja)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('lora')
    ap.add_argument('salida')
    ap.add_argument('--prompt', default='A red fox sitting in a snowy forest at sunrise, photograph')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--width', type=int)
    ap.add_argument('--height', type=int)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pasos', type=int, default=8)
    ap.add_argument('--dit-bloques', type=int, help='solo los N primeros bloques del DiT')
    ap.add_argument('--bloques', action='store_true', help='vuelca capas del codificador y bloques del DiT')
    args = ap.parse_args()
    ancho, alto = args.width or args.size, args.height or args.size
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline,
                           QwenImageTransformer2DModel)
    from diffusers.models.transformers.transformer_qwenimage import QwenEmbedRope
    from PIL import Image

    # La configuración del programador que da Qwen-Image-Lightning para sus LoRA.
    scheduler = FlowMatchEulerDiscreteScheduler.from_config({
        'base_image_seq_len': 256, 'base_shift': math.log(3), 'invert_sigmas': False,
        'max_image_seq_len': 8192, 'max_shift': math.log(3), 'num_train_timesteps': 1000,
        'shift': 1.0, 'shift_terminal': None, 'stochastic_sampling': False,
        'time_shift_type': 'exponential', 'use_beta_sigmas': False, 'use_dynamic_shifting': True,
        'use_exponential_sigmas': False, 'use_karras_sigmas': False})
    tokenizer = AutoTokenizer.from_pretrained(str(carpeta / 'tokenizer'))

    # Fase 1: el codificador.
    codificador = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(carpeta / 'text_encoder'), dtype=torch.bfloat16).eval()
    codificador.lm_head = torch.nn.Identity()
    texto = codificador.model.language_model
    fp32_por_capa(list(texto.layers) + [texto.embed_tokens, texto.norm])
    pipe = QwenImagePipeline(scheduler=scheduler, vae=None, text_encoder=codificador, tokenizer=tokenizer, transformer=None)
    capturas = {}
    if args.bloques:
        for k in (0, len(texto.layers) // 2 - 1, len(texto.layers) - 1):
            texto.layers[k].register_forward_hook(
                lambda _m, _a, out, k=k: capturas.__setitem__(k, out[0] if isinstance(out, tuple) else out))
    plantilla = pipe.prompt_template_encode.format(args.prompt)
    guarda(salida, 'input_ids', tokenizer(plantilla, return_tensors='pt')['input_ids'][0])
    prompt_embeds, mascara = pipe.encode_prompt(prompt=args.prompt, device='cpu')
    for k, v in capturas.items():
        guarda(salida, 'text_layer%d' % k, v[0])
    guarda(salida, 'prompt_embeds', prompt_embeds[0])
    print('codificador: %d posiciones para el DiT' % prompt_embeds.shape[1], flush=True)
    del pipe, codificador, texto
    gc.collect()

    # Fase 2: DiT, con cada bloque leído del fichero al usarlo.
    config = dict(QwenImageTransformer2DModel.load_config(str(carpeta / 'transformer')))
    total = config['num_layers']
    if args.dit_bloques:
        config['num_layers'] = args.dit_bloques
    with torch.device('meta'):
        transformer = QwenImageTransformer2DModel.from_config(config)
    # Sin pesos (meta) se construye al instante; el RoPE, que no tiene pesos, se rehace con sus valores.
    transformer.pos_embed = QwenEmbedRope(theta=10000, axes_dim=list(config['axes_dims_rope']), scale_rope=True)
    indice = json.loads((carpeta / 'transformer' / 'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    ficheros = {}
    def lee(nombre):
        f = indice[nombre]
        if f not in ficheros:
            ficheros[f] = safe_open(str(carpeta / 'transformer' / f), 'pt')
        return ficheros[f].get_tensor(nombre).float()
    lora = safe_open(args.lora, 'pt')
    claves_lora = set(lora.keys())
    def con_lora(nombre):
        w = lee(nombre)
        base = nombre[:-len('.weight')] if nombre.endswith('.weight') else None
        if base and base + '.lora_down.weight' in claves_lora:
            down = lora.get_tensor(base + '.lora_down.weight').float()
            up = lora.get_tensor(base + '.lora_up.weight').float()
            alpha = lora.get_tensor(base + '.alpha').float().item()
            w = w + (alpha / down.shape[0]) * (up @ down)
        return w
    for nombre, _ in list(transformer.named_parameters()):
        if not nombre.startswith('transformer_blocks.'):
            modulo, p = nombre.rsplit('.', 1)
            transformer.get_submodule(modulo)._parameters[p] = torch.nn.Parameter(lee(nombre), requires_grad=False)
    def carga(j):
        def antes(bloque, _args):
            prefijo = 'transformer_blocks.%d.' % j
            estado = {n: con_lora(prefijo + n) for n, _ in bloque.named_parameters()}
            bloque.load_state_dict(estado, assign=True, strict=True)
        return antes
    def suelta(bloque, _args, _out):
        bloque.to('meta')
    bloques = transformer.transformer_blocks
    for j, b in enumerate(bloques):
        b.register_forward_pre_hook(carga(j))
        b.register_forward_hook(suelta)

    paso = {'i': 0}
    def antes_dit(_m, _args, kwargs):
        if paso['i'] == 0:
            guarda(salida, 'noise', kwargs['hidden_states'][0])
        guarda(salida, 'step%d_in' % paso['i'], kwargs['hidden_states'][0])
        # Como la tubería real en bf16: el paso pasa por BF16 antes y después de dividir entre 1000.
        kwargs['timestep'] = ((kwargs['timestep'] * 1000).to(torch.bfloat16) / 1000).float()
        return _args, kwargs
    def despues_dit(_m, _args, _kwargs, out):
        guarda(salida, 'step%d_out' % paso['i'], out[0][0])
        print('paso %d hecho' % paso['i'], flush=True)
        paso['i'] += 1
    transformer.register_forward_pre_hook(antes_dit, with_kwargs=True)
    transformer.register_forward_hook(despues_dit, with_kwargs=True)
    for j in sorted({0, len(bloques) - 1}):
        for corriente in ('img_mod', 'txt_mod'):
            mods = {}
            def mod(_m, _a, out, j=j, corriente=corriente):
                mods[corriente] = out[0]
                if len(mods) == 2:
                    guarda(salida, 'step%d_mod_block%d' % (paso['i'], j), torch.stack([mods['img_mod'], mods['txt_mod']]))
                    mods.clear()
            getattr(bloques[j], corriente).register_forward_hook(mod)
    if args.bloques:
        for j, b in enumerate(bloques):
            def bloque(_m, _a, out, j=j):
                if paso['i'] == 0:
                    guarda(salida, 'step0_block%d_txt' % j, out[0][0])
                    guarda(salida, 'step0_block%d_img' % j, out[1][0])
            b.register_forward_hook(bloque)

    vae = AutoencoderKLQwenImage.from_pretrained(str(carpeta / 'vae'), dtype=torch.float32).eval()
    pipe = QwenImagePipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer)
    generador = torch.Generator('cpu').manual_seed(args.seed)
    latentes = pipe(prompt_embeds=prompt_embeds.float(), prompt_embeds_mask=mascara, height=alto, width=ancho,
                    num_inference_steps=args.pasos, true_cfg_scale=1.0, generator=generador, output_type='latent').images
    guarda(salida, 'sigmas', pipe.scheduler.sigmas)
    guarda(salida, 'timesteps', pipe.scheduler.timesteps)
    guarda(salida, 'latents_final', latentes[0])
    # Lo mismo que el final de __call__: desempaquetar, deshacer la normalización y decodificar.
    z = pipe._unpack_latents(latentes, alto, ancho, pipe.vae_scale_factor).float()
    cfg = vae.config
    z = z * torch.tensor(cfg.latents_std).view(1, cfg.z_dim, 1, 1, 1) + torch.tensor(cfg.latents_mean).view(1, cfg.z_dim, 1, 1, 1)
    guarda(salida, 'latents_vae', z[0, :, 0])
    imagen = vae.decode(z, return_dict=False)[0][:, :, 0]
    imagen = (imagen / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0)
    guarda(salida, 'image', imagen)
    Image.fromarray((imagen.numpy() * 255).round().astype('uint8')).save(salida / 'image.png')
    (salida / 'ref.json').write_text(json.dumps({
        'prompt': args.prompt, 'width': ancho, 'height': alto, 'seed': args.seed, 'steps': args.pasos,
        'dit_blocks': len(bloques), 'dit_blocks_total': total, 'lora': Path(args.lora).name,
        'sigmas': [float(s) for s in pipe.scheduler.sigmas], 'timesteps': [float(t) for t in pipe.scheduler.timesteps],
    }, indent=1))
    print('hecho en', salida)


if __name__ == '__main__':
    main()
