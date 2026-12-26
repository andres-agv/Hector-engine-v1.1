#!/usr/bin/env python3
"""Referencia de Wan 2.2 A14B (T2V o I2V) con las LoRA de 4 pasos, con diffusers, con volcados para comparar el motor.

    wan22_ref.py <checkpoint/> <salida/> [--prompt "..."] [--width 832 --height 480] [--cuadros 81]
                 [--seed 0] [--dtype fp32|bf16] [--gpu 0] [--bloques] [--sin-video]
                 [--lora high.safetensors low.safetensors [--fuerza 1.0]]
                 [--foto foto.png] [--etapa high|low]

<checkpoint/> es Wan2.2-T2V-A14B-Diffusers o Wan2.2-I2V-A14B-Diffusers, con las LoRA en lora-4pasos/ (*high_noise* y
*low_noise*, sin alpha: W + up·down, y en las de I2V además diferencias sueltas para normas, sesgos y tablas).

Con --foto (I2V), el DiT recibe el ruido, una máscara de 4 canales (1 en el primer cuadro latente) y los latentes de un
vídeo con la foto en el primer cuadro y gris detrás. --etapa hace solo los dos pasos de un DiT, para cuando los dos no
caben en el disco: primero `high` y luego `low` en la misma carpeta, que sigue donde quedó.

Calendario de lightx2v para esas LoRA: sigmas 1, 3/4, 1/2, 1/4, 0 con shift 5, Euler, sin CFG; los dos
primeros pasos con el DiT de mucho ruido (`transformer`) y los otros dos con el de poco (`transformer_2`).

Memoria: ningún DiT cabe en la tarjeta. Cada bloque se lee del fichero al usarlo, con la LoRA sumada, y se
suelta después. El codificador de texto corre en la CPU, en fp32 capa a capa.

Guarda en <salida>/ (npy, fp32 salvo los ids):

    input_ids                 el prompt, con su fin de texto y sin relleno
    text_layer{k}             con --bloques: salida de las capas 0, 11 y 23 de UMT5 (solo los tokens reales)
    prompt_embeds             tokens reales × 4096; el DiT recibe 512 puestos, el resto a cero
    photo                     con --foto: ya encajada, 3 × H × W de -1 a 1
    condition                 con --foto: máscara y latentes, 20 × T × H/8 × W/8
    noise                     latentes iniciales: 16 × T × H/8 × W/8
    step{i}_in, step{i}_out   entrada y velocidad del DiT en cada paso
    step{i}_temb, _mod        embebido del paso (5120) y su proyección (6 × 5120)
    step{i}_block{j}          con --bloques: tokens × 5120 tras el bloque j, en los pasos 0 y 2 (el primero de cada DiT)
    latents_final             latentes al acabar
    latents_vae               desnormalizados, como entran al VAE
    video                     cuadros × H × W × 3 en uint8, y video.mp4
    ref.json                  opciones, sigmas y tiempos

Usa el entorno de ~/.local/share/hector-ref-gpu (torch con CUDA, transformers y diffusers main) y el ffmpeg del sistema.
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def guarda(salida, nombre, tensor):
    a = tensor.detach().cpu()
    a = a.numpy() if a.dtype in (torch.int64, torch.int32, torch.uint8) else a.float().numpy()
    np.save(salida / (nombre + '.npy'), a)


def codifica(carpeta, prompt, salida, volcar):
    """UMT5 como el pipeline: 512 puestos con máscara, y a cero lo que queda tras el fin de texto."""
    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    tokenizer = AutoTokenizer.from_pretrained(str(carpeta / 'tokenizer'))
    modelo = UMT5EncoderModel.from_pretrained(str(carpeta / 'text_encoder'), dtype=torch.bfloat16).eval()
    capas = modelo.encoder.block
    for m in list(capas) + [modelo.encoder.final_layer_norm, modelo.shared]:
        m.register_forward_pre_hook(lambda mod, _a: mod.float() and None)
        m.register_forward_hook(lambda mod, _a, _o: mod.to(torch.bfloat16) and None)
    capturas = {}
    if volcar:
        for k in (0, len(capas) // 2 - 1, len(capas) - 1):
            capas[k].register_forward_hook(
                lambda _m, _a, out, k=k: capturas.__setitem__(k, out[0] if isinstance(out, tuple) else out))
    t = tokenizer([prompt_clean(prompt)], padding='max_length', max_length=512, truncation=True,
                  add_special_tokens=True, return_attention_mask=True, return_tensors='pt')
    n = int(t.attention_mask.sum())
    x = modelo(t.input_ids, t.attention_mask).last_hidden_state[0, :n].float()
    guarda(salida, 'input_ids', t.input_ids[0, :n])
    for k, v in capturas.items():
        guarda(salida, 'text_layer%d' % k, v[0, :n])
    guarda(salida, 'prompt_embeds', x)
    return torch.cat([x, x.new_zeros(512 - n, x.shape[1])])[None]


# Nombres de la LoRA (los del repositorio original de Wan) para cada matriz de diffusers.
LORA = {'attn1.to_q': 'self_attn.q', 'attn1.to_k': 'self_attn.k', 'attn1.to_v': 'self_attn.v',
        'attn1.to_out.0': 'self_attn.o', 'attn2.to_q': 'cross_attn.q', 'attn2.to_k': 'cross_attn.k',
        'attn2.to_v': 'cross_attn.v', 'attn2.to_out.0': 'cross_attn.o', 'ffn.net.0.proj': 'ffn.0', 'ffn.net.2': 'ffn.2'}


# Lo que las LoRA de I2V traen además de las matrices.
SUELTOS = {'condition_embedder.time_embedder.linear_1': 'time_embedding.0', 'condition_embedder.time_embedder.linear_2': 'time_embedding.2',
           'condition_embedder.text_embedder.linear_1': 'text_embedding.0', 'condition_embedder.text_embedder.linear_2': 'text_embedding.2',
           'condition_embedder.time_proj': 'time_projection.1', 'proj_out': 'head.head', 'patch_embedding': 'patch_embedding',
           'attn1.norm_q': 'self_attn.norm_q', 'attn1.norm_k': 'self_attn.norm_k', 'attn2.norm_q': 'cross_attn.norm_q',
           'attn2.norm_k': 'cross_attn.norm_k', 'norm2': 'norm3', **LORA}


def original(n):
    """(módulo, sufijo de su diferencia) de un parámetro de diffusers con los nombres del repositorio de Wan."""
    if n.endswith('scale_shift_table'):
        return (n[:-len('scale_shift_table')].rstrip('.') or 'head'), '.diff_m'
    modulo, clase = n.rsplit('.', 1)
    bloque = ''
    if modulo.startswith('blocks.'):
        _, j, modulo = modulo.split('.', 2)
        bloque = 'blocks.%s.' % j
    return bloque + SUELTOS[modulo], {'weight': '.diff', 'bias': '.diff_b'}[clase]


def monta_dit(carpeta, nombre, fichero_lora, disp, dtype, extra=None, fuerza=1.0):
    from safetensors import safe_open
    from diffusers import WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
    d = carpeta / nombre
    config = WanTransformer3DModel.load_config(str(d))
    with torch.device('meta'):
        dit = WanTransformer3DModel.from_config(config)
    dit.rope = WanRotaryPosEmbed(config['attention_head_dim'], config['patch_size'], config['rope_max_seq_len']).to(disp)
    if (d / 'PENDIENTE').exists():
        raise SystemExit('%s está a medio bajar' % d)
    ruta = d / 'diffusion_pytorch_model.safetensors.index.json'
    indice = json.loads(ruta.read_text())['weight_map'] if ruta.exists() else None
    abiertos = {}
    def lee(n):
        f = indice[n] if indice else 'diffusion_pytorch_model.safetensors'
        if f not in abiertos:
            abiertos[f] = safe_open(str(d / f), 'pt', device=disp)
        return abiertos[f].get_tensor(n)
    lora = safe_open(str(fichero_lora), 'pt', device=disp)
    usadas, claves = set(), set(lora.keys())
    # La otra LoRA (estilo, movimiento…), con los nombres originales y lora_A/lora_B, sin alpha.
    extra = safe_open(str(extra), 'pt', device=disp) if extra else None
    sobran = set(extra.keys()) if extra else set()
    # Lo que diffusers deja siempre en fp32.
    def tipo(n):
        return torch.float32 if 'time_embedder' in n or 'scale_shift_table' in n or 'norm' in n else dtype
    def lee_dif(n):
        w = lee(n)
        modulo, dif = original(n)
        k = 'diffusion_model.' + modulo
        sube, baja = k + '.lora_up.weight', k + '.lora_down.weight'
        if n.endswith('.weight') and sube in claves:
            w = w.float() + lora.get_tensor(sube).float() @ lora.get_tensor(baja).float()
            usadas.update((sube, baja))
        if k + dif in claves:
            w = w.float() + lora.get_tensor(k + dif).float().reshape(w.shape)
            usadas.add(k + dif)
        return w
    def carga(j):
        def antes(bloque, _a):
            estado = {}
            for n, _ in list(bloque.named_parameters()):
                w = lee_dif('blocks.%d.%s' % (j, n))
                base = LORA.get(n[:-len('.weight')]) if n.endswith('.weight') else None
                k = 'diffusion_model.blocks.%d.%s.lora_' % (j, base)
                if base and k + 'A.weight' in sobran:
                    w = w.float() + fuerza * (extra.get_tensor(k + 'B.weight').float() @ extra.get_tensor(k + 'A.weight').float())
                    sobran.difference_update((k + 'A.weight', k + 'B.weight'))
                estado[n] = w.to(tipo(n))
            bloque.load_state_dict(estado, assign=True, strict=True)
        return antes
    for j, b in enumerate(dit.blocks):
        b.register_forward_pre_hook(carga(j))
        b.register_forward_hook(lambda m, _a, _o: m.to('meta') and None)
    for n, _ in list(dit.named_parameters()):
        if not n.startswith('blocks.'):
            modulo, p = n.rpartition('.')[::2]
            dit.get_submodule(modulo)._parameters[p] = torch.nn.Parameter(lee_dif(n).to(tipo(n)), requires_grad=False)
    # Las ramas de imagen de Wan 2.1, que este modelo no tiene.
    return dit.eval(), usadas, {k for k in claves if '_img.' not in k and 'img_emb' not in k}, sobran


def abre_vae(carpeta, disp):
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(str(carpeta / 'vae'), dtype=torch.float32).eval().to(disp)
    media, desv = (torch.tensor(v, device=disp).view(16, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))
    return vae, media, desv


def condicion_de(carpeta, ruta, args, salida, disp):
    from PIL import Image, ImageOps
    foto = ImageOps.fit(Image.open(ruta).convert('RGB'), (args.width, args.height), Image.Resampling.LANCZOS)
    foto = torch.from_numpy(np.array(foto)).permute(2, 0, 1).float() / 127.5 - 1
    guarda(salida, 'photo', foto)
    vae, media, desv = abre_vae(carpeta, disp)
    video = torch.zeros(1, 3, args.cuadros, args.height, args.width, device=disp)
    video[0, :, 0] = foto.to(disp)
    z = (vae.encode(video).latent_dist.mode()[0] - media) / desv
    mascara = torch.zeros(4, *z.shape[1:], device=disp)
    mascara[:, 0] = 1
    z = torch.cat([mascara, z])
    guarda(salida, 'condition', z)
    del vae, video
    gc.collect()
    torch.cuda.empty_cache()
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('salida')
    ap.add_argument('--prompt', default='A red fox walks through a snowy forest at sunrise, the camera follows it, photograph')
    ap.add_argument('--width', type=int, default=832)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--cuadros', type=int, default=81)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--shift', type=float, default=5.0)
    ap.add_argument('--dtype', choices=('fp32', 'bf16'), default='fp32')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--lora', nargs=2, metavar=('HIGH', 'LOW'), help='otra pareja de LoRA, sumada a la de 4 pasos')
    ap.add_argument('--fuerza', type=float, default=1.0)
    ap.add_argument('--foto', help='I2V: el primer cuadro')
    ap.add_argument('--etapa', choices=('high', 'low'), help='solo los pasos de un DiT')
    ap.add_argument('--bloques', action='store_true', help='vuelca capas del codificador y bloques de los DiT')
    ap.add_argument('--sin-video', action='store_true', help='no decodifica')
    args = ap.parse_args()
    if args.width % 16 or args.height % 16 or args.cuadros % 4 != 1:
        ap.error('ancho y alto múltiplos de 16; cuadros, 4n + 1')
    torch.set_grad_enabled(False)
    carpeta, salida = Path(args.modelo), Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    disp = 'cuda:%d' % args.gpu
    dtype = torch.float32 if args.dtype == 'fp32' else torch.bfloat16
    print('tarjeta:', torch.cuda.get_device_name(args.gpu), flush=True)

    t0 = time.time()
    if args.etapa == 'low':   # el de `high`: el codificador ya no hace falta
        x = torch.from_numpy(np.load(salida / 'prompt_embeds.npy'))
        texto = torch.cat([x, x.new_zeros(512 - len(x), x.shape[1])])[None].to(disp, dtype)
    else:
        texto = codifica(carpeta, args.prompt, salida, args.bloques).to(disp, dtype)
    gc.collect()
    print('texto: %.0f s' % (time.time() - t0), flush=True)
    cond = condicion_de(carpeta, args.foto, args, salida, disp) if args.foto else None

    sigmas = [1 - i / 4 for i in range(5)]
    sigmas = [args.shift * s / (1 + (args.shift - 1) * s) for s in sigmas]
    forma = (16, (args.cuadros - 1) // 4 + 1, args.height // 8, args.width // 8)
    x = torch.randn(forma, generator=torch.Generator('cpu').manual_seed(args.seed), dtype=torch.float32)
    if args.etapa == 'low':
        x = torch.from_numpy(np.load(salida / 'latents_half.npy'))
        if x.shape != forma:
            ap.error('latents_half.npy es de otro tamaño')
    else:
        guarda(salida, 'noise', x)
    x = x.to(disp)
    segundos = []
    for e, (nombre, clase) in enumerate((('transformer', 'high_noise'), ('transformer_2', 'low_noise'))):
        if args.etapa and not clase.startswith(args.etapa):
            continue
        lora, = (carpeta / 'lora-4pasos').glob('*%s*.safetensors' % clase)
        dit, usadas, todas, sobran = monta_dit(carpeta, nombre, lora, disp, dtype, args.lora and args.lora[e], args.fuerza)
        paso = {'i': 0}
        def condicion(_m, _a, out):
            guarda(salida, 'step%d_temb' % paso['i'], out[0][0])
            guarda(salida, 'step%d_mod' % paso['i'], out[1][0].reshape(6, -1))
        dit.condition_embedder.register_forward_hook(condicion)
        if args.bloques:
            for j, b in enumerate(dit.blocks):
                b.register_forward_hook(lambda _m, _a, out, j=j: paso['i'] % 2 == 0 and
                                        guarda(salida, 'step%d_block%d' % (paso['i'], j), out[0]) or None)
        for i in (2 * e, 2 * e + 1):
            paso['i'] = i
            t1 = time.time()
            guarda(salida, 'step%d_in' % i, x)
            entra = torch.cat([x, cond]) if cond is not None else x
            v = dit(entra[None].to(dtype), torch.tensor([sigmas[i] * 1000], device=disp), texto, return_dict=False)[0][0].float()
            guarda(salida, 'step%d_out' % i, v)
            x = x + (sigmas[i + 1] - sigmas[i]) * v
            segundos.append(time.time() - t1)
            print('paso %d (%s, sigma %.4f): %.0f s' % (i, nombre, sigmas[i], segundos[-1]), flush=True)
        if sobran:
            raise SystemExit('la LoRA extra trae %d tensores sin usar' % len(sobran))
        if usadas != todas:
            raise SystemExit('la LoRA de %s trae %d tensores sin usar' % (nombre, len(todas - usadas)))
        del dit
        gc.collect()
        torch.cuda.empty_cache()
    if not torch.isfinite(x).all():
        raise SystemExit('latentes no finitos')
    if args.etapa == 'high':
        guarda(salida, 'latents_half', x)
        return
    guarda(salida, 'latents_final', x)

    vae, media, desv = abre_vae(carpeta, disp)
    z = x * desv + media
    guarda(salida, 'latents_vae', z)
    if not args.sin_video:
        t1 = time.time()
        video = vae.decode(z[None], return_dict=False)[0][0]
        video = ((video / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0) * 255).round().to(torch.uint8).cpu()
        print('VAE: %.0f s, pico %.1f GB' % (time.time() - t1, torch.cuda.max_memory_allocated(args.gpu) / 1e9), flush=True)
        guarda(salida, 'video', video)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                        '-s', '%dx%d' % (args.width, args.height), '-r', '16', '-i', '-', '-c:v', 'libx264',
                        '-crf', '16', '-pix_fmt', 'yuv420p', str(salida / 'video.mp4')], input=video.numpy().tobytes(), check=True)
    (salida / 'ref.json').write_text(json.dumps({
        'prompt': args.prompt, 'width': args.width, 'height': args.height, 'frames': args.cuadros, 'seed': args.seed,
        'dtype': args.dtype, 'shift': args.shift, 'sigmas': sigmas, 'timesteps': [s * 1000 for s in sigmas[:4]],
        'seconds': segundos}, indent=1))
    print('hecho en', salida)


if __name__ == '__main__':
    main()
