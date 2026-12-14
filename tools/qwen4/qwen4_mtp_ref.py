#!/usr/bin/env python3
"""Cuánto acierta el MTP del Qwen4 grande: referencia en FP32 en la CPU, una capa cada vez.

    qwen4_mtp_ref.py <carpeta del checkpoint> --ids-fichero ids.txt [--pasos 3] [--dump salida/]

Transformers no implementa el MTP (ignora los pesos `mtp.*`). Se monta como el
`Qwen4ExpMultiTokenPredictor` de vLLM (vllm/models/qwen4_exp/nvidia/mtp.py, v0.31):

  - entrada: las hc_count corrientes del modelo antes de su último mezclador, [T, 4·2048], y el
    embedding del token siguiente;
  - corrientes: `pre_fc_norm_hidden` (RMS sobre las 8192 a la vez, peso 1 + w) y `fc_hidden` a cada
    corriente con la misma matriz; embedding: `pre_fc_norm_embedding` y `fc_embedding`, sumado a
    cada corriente;
  - una capa de atención completa con su indexador y MoE, con sus hyper-connections (la clase de
    transformers con los pesos `mtp.layers.0.*`);
  - su mezclador final (`mtp.hyper_connection_mixer`, sin inject) y la cabeza del modelo;
  - el paso siguiente recibe las corrientes de este antes de su mezclador final.

Las posiciones del RoPE son las del estado del modelo (la de t en el primer paso, t + k en el k).
El paso k se calcula para toda la secuencia de una vez, con su propia atención causal: en vLLM la
caché del MTP guarda las claves del paso 0 de los puestos anteriores, así que los pasos k > 0 son
una aproximación. Acierto del paso k en t: el MTP, con el estado de t y los tokens reales de
t+1..t+1+k, propone t+2+k; acierta si coincide con el más probable del modelo en t+1+k.

Hacen falta unos 20 GB de RAM con 2.000 tokens. Con más de 2.051 tokens el QSA ya elige y la
capa del MTP lo hace a su manera; para medir aciertos basta con menos.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from qwen4_ref_grande import RAIZ, Pesos, TablaPerezosa  # noqa: E402
from transformers.masking_utils import create_compression_mask  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import (Qwen4MoeForCausalLM,  # noqa: E402
                                                              Qwen4MoeTextDecoderLayer,
                                                              Qwen4MoeTextGatedResidual,
                                                              Qwen4MoeTextRMSNorm,
                                                              Qwen4MoeTextRotaryEmbedding)


def cargar_modulo(modulo, pesos, prefijo, strict=True):
    modulo.to_empty(device='cpu')
    modulo.load_state_dict(pesos.con_prefijo(prefijo), strict=strict, assign=True)
    return modulo


def modelo_principal(pesos, config, ids):
    """Pasa el modelo y devuelve (corrientes antes del último mezclador [T, 8192], el más probable [T])."""
    with torch.device('meta'):
        modelo = Qwen4MoeForCausalLM(config).float().eval()
    lm = modelo.model
    lm.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
    for modulo, prefijo in ((lm.embed_tokens, RAIZ + 'embed_tokens.'),
                            (lm.hyper_connection_mixer, RAIZ + 'hyper_connection_mixer.'),
                            (modelo.lm_head, 'lm_head.')):
        cargar_modulo(modulo, pesos, prefijo)

    def cargar(capa, _entradas, l):
        prefijo = RAIZ + 'layers.%d.' % l
        tabla = None
        if capa.ple is not None:
            tabla = TablaPerezosa(pesos, prefijo + 'ple.ple_embedding.ngram_embedding.')
            capa.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        capa.to_empty(device='cpu')
        capa.load_state_dict(pesos.con_prefijo(prefijo, quitar='ngram_embedding.shard_'), strict=False, assign=True)
        if tabla is not None:
            capa.ple.ple_embedding.ngram_embedding = tabla

    for l, capa in enumerate(lm.layers):
        capa.register_forward_pre_hook(lambda m, e, l=l: cargar(m, e, l))
        capa.register_forward_hook(lambda m, e, s: m.to('meta') and None)
    corrientes = {}
    lm.hyper_connection_mixer.register_forward_pre_hook(
        lambda m, e: corrientes.__setitem__('h', e[0].detach()[0].clone()))
    t0 = time.time()
    logits = modelo(torch.tensor([ids]), use_cache=False).logits[0]
    print('modelo en %.0f s' % (time.time() - t0), flush=True)
    return corrientes['h'], logits.argmax(-1), modelo.lm_head, lm.embed_tokens


def crear_mtp(config, dispositivo='cpu'):
    """Los módulos del MTP por el prefijo de sus pesos en el checkpoint (tras `mtp.`). La capa es una de
    atención del modelo (la primera que no es lineal) con los pesos `mtp.layers.0.*`."""
    H, N = config.hidden_size, config.hc_count
    atencion = next(i for i, t in enumerate(config.layer_types) if t != 'linear_attention')
    with torch.device(dispositivo):
        return {
            'layers.0.': Qwen4MoeTextDecoderLayer(config, atencion).float().eval(),
            'hyper_connection_mixer.': Qwen4MoeTextGatedResidual(config, use_combine=False).float(),
            'pre_fc_norm_hidden.': Qwen4MoeTextRMSNorm(H * N, eps=config.rms_norm_eps),
            'pre_fc_norm_embedding.': Qwen4MoeTextRMSNorm(H, eps=config.rms_norm_eps),
            'fc_hidden.': torch.nn.Linear(H, H, bias=False),
            'fc_embedding.': torch.nn.Linear(H, H, bias=False),
        }


def cabeza_y_embedding(pesos, config):
    with torch.device('meta'):
        cabeza = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    return cargar_modulo(cabeza, pesos, 'lm_head.'), cargar_modulo(embed, pesos, RAIZ + 'embed_tokens.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('--ids-fichero', required=True)
    ap.add_argument('--pasos', type=int, default=3, help='tokens propuestos encadenando el MTP')
    ap.add_argument('--dump', help='guarda el más probable del modelo y las propuestas de cada paso')
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    carpeta = Path(args.modelo)
    ids = [int(x) for x in Path(args.ids_fichero).read_text().replace(',', ' ').split()]
    pesos = Pesos(carpeta)
    import json
    config = Qwen4MoeTextConfig(**json.loads((carpeta / 'config.json').read_text())['text_config'])
    T, H, N = len(ids), config.hidden_size, config.hc_count

    # El modelo tarda unos minutos: con --dump, sus corrientes y su más probable se guardan y se reutilizan.
    cache = Path(args.dump) / 'principal.pt' if args.dump else None
    if cache and cache.exists() and torch.load(cache)['ids'] == ids:
        guardado = torch.load(cache)
        h, principal = guardado['h'], guardado['principal']
        lm_head, embed = cabeza_y_embedding(pesos, config)
    else:
        h, principal, lm_head, embed = modelo_principal(pesos, config, ids)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'ids': ids, 'h': h, 'principal': principal}, cache)

    mtp = crear_mtp(config, 'meta')
    for prefijo, modulo in mtp.items():
        cargar_modulo(modulo, pesos, 'mtp.' + prefijo)
    capa, mezclador = mtp['layers.0.'], mtp['hyper_connection_mixer.']
    norma_h, norma_e = mtp['pre_fc_norm_hidden.'], mtp['pre_fc_norm_embedding.']
    fc_h, fc_e = mtp['fc_hidden.'], mtp['fc_embedding.']
    rotary = Qwen4MoeTextRotaryEmbedding(config)

    ids_t = torch.tensor(ids)
    propuestas = []
    entrada = h                                            # [T, N·H]
    for k in range(args.pasos):
        L = T - 2 - k                                      # puestos t con t+2+k dentro de la secuencia
        siguiente = embed(ids_t[1 + k:1 + k + L])          # el token de t+1+k
        x = fc_h(norma_h(entrada[:L]).view(L, N, H)) + fc_e(norma_e(siguiente))[:, None, :]
        x = x.reshape(1, L, N * H)
        posiciones = (torch.arange(L) + k).view(1, 1, -1).expand(3, 1, -1)
        rot = rotary(x, posiciones)
        mascara = create_compression_mask(config=config, inputs_embeds=x[..., :H], attention_mask=None, cache=None)
        t0 = time.time()
        salida = capa(x, position_embeddings=rot, attention_mask=mascara)
        mtp_logits = lm_head(mezclador(salida))[0]
        propuesta = mtp_logits.argmax(-1)
        propuestas.append(propuesta.numpy())
        acierta = (propuesta == principal[1 + k:1 + k + L]).float().mean().item()
        print('paso %d: %d puestos, acierta el %.1f %% (%.0f s)' % (k, L, 100 * acierta, time.time() - t0), flush=True)
        entrada = salida[0]

    # Tokens por paso de verificación con j propuestas: 1 + Σ_i P(las i primeras aciertan).
    L = T - 1 - args.pasos
    racha = np.ones(L, dtype=bool)
    esperado = 1.0
    for k in range(args.pasos):
        racha &= propuestas[k][:L] == principal[1 + k:1 + k + L].numpy()
        esperado += racha.mean()
        print('con %d propuestas: %.2f tokens por paso (seguidas aceptadas: %.1f %%)' % (k + 1, esperado, 100 * racha.mean()))
    if args.dump:
        salida = Path(args.dump)
        salida.mkdir(parents=True, exist_ok=True)
        np.save(salida / 'principal.npy', principal.numpy().astype(np.int32))
        for k, p in enumerate(propuestas):
            np.save(salida / ('mtp%d.npy' % k), p.astype(np.int32))


if __name__ == '__main__':
    main()
