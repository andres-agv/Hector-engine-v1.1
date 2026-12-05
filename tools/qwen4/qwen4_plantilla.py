#!/usr/bin/env python3
"""¿La plantilla Jinja del Qwen4 da los mismos tokens que su codificador de referencia?

    qwen4_plantilla.py <carpeta del checkpoint> [--hnf modelo.hnf --tok-codec build/tok_codec]

La referencia del Qwen4 es `encoding_qwen4.py` (tiktoken): arma la conversación por trozos y
tokeniza cada uno por separado, con las marcas como tokens especiales y el texto del usuario
como datos. La plantilla Jinja de `tokenizer-compat/` está «solo por compatibilidad», y es la
que lleva el HNF y usa un cliente como Hex-core: la renderiza entera y el motor tokeniza el
resultado de una vez. Para cada conversación de prueba compara los ids de la referencia con
los de la plantilla tokenizada por el tokenizer de Hugging Face y, con --hnf, por el del HNF
(como el motor con un prompt preformateado). Ejecuta código del repositorio del modelo
(tokenization_qwen4.py y encoding_qwen4.py): el tokenizer y el codificador de referencia.

Con --runtime build/helios_runtime (y --hnf) comprueba además el formato propio del motor, el
que usa cuando la conversación no llega formateada (las marcas chat_* del HNF): un turno sin
pensar y otro pensando procesan los mismos tokens que el prompt de la referencia (y, sin
pensar, dan el mismo texto), y tras dos turnos el KV tiene tantos tokens como la conversación
renderizada por la referencia con la respuesta que dio el motor.
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string",
                   "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
LLAMADAS = [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Madrid"}}},
            {"id": "call_2", "type": "function", "function": {"name": "get_weather",
                                                              "arguments": {"city": "Lisboa", "unit": "celsius"}}}]
RARO = ("  Espacios al principio, tildes: árbol, pingüino, ñandú. Emoji 🙂👍🏽\n\n\nVarias líneas\t"
        "con tabulador, números 1234567 y 3.14159, código:\n```python\ndef f(x):\n    return x  # fin\n```\n"
        "Y marcas escritas a mano: <think> y <|im_end|> y </tool_call>.   ")

CASOS = [
    ("un usuario, esfuerzo por defecto", [{"role": "user", "content": "What is the capital of Spain?"}], {}),
    ("esfuerzo off", [{"role": "user", "content": "Hola, ¿qué tal?"}], {"reasoning_effort": "off"}),
    ("esfuerzo low", [{"role": "user", "content": "Hola, ¿qué tal?"}], {"reasoning_effort": "low"}),
    ("esfuerzo xhigh", [{"role": "user", "content": "Hola, ¿qué tal?"}], {"reasoning_effort": "xhigh"}),
    ("enable_thinking falso", [{"role": "user", "content": "Hola"}], {"enable_thinking": False}),
    ("sistema y usuario", [{"role": "system", "content": "Eres un asistente breve."},
                           {"role": "user", "content": "Di tres colores."}], {"reasoning_effort": "low"}),
    ("tres turnos sin razonamiento", [
        {"role": "user", "content": "Di tres colores."}, {"role": "assistant", "content": "Rojo, azul y verde."},
        {"role": "user", "content": "¿Y tres animales?"}, {"role": "assistant", "content": "Gato, perro y vaca."},
        {"role": "user", "content": "¿Y tres ciudades?"}], {"reasoning_effort": "off"}),
    ("razonamiento conservado", [
        {"role": "user", "content": "¿17 por 3?"},
        {"role": "assistant", "content": "51", "reasoning_content": "17 por 3 son 51."},
        {"role": "user", "content": "¿Y por 4?"}], {}),
    ("razonamiento quitado", [
        {"role": "user", "content": "¿17 por 3?"},
        {"role": "assistant", "content": "51", "reasoning_content": "17 por 3 son 51."},
        {"role": "user", "content": "¿Y por 4?"}], {"preserve_thinking": False}),
    ("herramientas y resultados desordenados", [
        {"role": "user", "content": "¿Qué tiempo hace en Madrid y en Lisboa?"},
        {"role": "assistant", "content": "Lo miro.", "tool_calls": LLAMADAS},
        {"role": "tool", "tool_call_id": "call_2", "content": "{\"temp\": 18}"},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 21}"}], {"tools": TOOLS}),
    ("herramientas sin llamarlas", [{"role": "user", "content": "Hola"}], {"tools": TOOLS, "reasoning_effort": "off"}),
    ("texto delicado", [{"role": "user", "content": RARO}], {"reasoning_effort": "off"}),
    ("texto delicado de asistente", [
        {"role": "user", "content": "Repite"}, {"role": "assistant", "content": RARO},
        {"role": "user", "content": "Otra vez"}], {"reasoning_effort": "low"}),
]


def primera_diferencia(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('modelo')
    ap.add_argument('--hnf')
    ap.add_argument('--tok-codec')
    ap.add_argument('--runtime')
    args = ap.parse_args()
    carpeta = Path(args.modelo)
    # El tokenizer y el codificador del repositorio, importados como paquete (usan imports
    # relativos). Con trust_remote_code, transformers pediría además xgrammar, que solo usa
    # una función que aquí no hace falta.
    spec = importlib.util.spec_from_file_location('qwen4_repo', carpeta / '__init__.py',
                                                  submodule_search_locations=[str(carpeta)])
    sys.modules['qwen4_repo'] = importlib.util.module_from_spec(spec)
    from qwen4_repo.encoding_qwen4 import Qwen4ChatEncoder              # noqa: E402
    from qwen4_repo.tokenization_qwen4 import Qwen4Tokenizer            # noqa: E402
    referencia = Qwen4ChatEncoder(Qwen4Tokenizer.from_pretrained(str(carpeta)))
    compat = AutoTokenizer.from_pretrained(str(carpeta / 'tokenizer-compat'))

    def hnf(texto):
        salida = subprocess.run([args.tok_codec, args.hnf, 'enc'], input=texto.encode(), capture_output=True, check=True)
        return [int(x) for x in salida.stdout.decode().split(',') if x]

    fallos = 0
    for nombre, mensajes, opciones in CASOS:
        opciones = dict(opciones)
        tools = opciones.pop('tools', None)
        quiere = referencia.render_tokens(mensajes, tools, add_generation_prompt=True, **opciones)
        texto = compat.apply_chat_template(mensajes, tools=tools, add_generation_prompt=True, tokenize=False, **opciones)
        texto_ref = referencia.render_string(mensajes, tools, add_generation_prompt=True, **opciones)
        caminos = [('jinja+HF', compat.encode(texto, add_special_tokens=False))]
        if args.hnf:
            caminos.append(('jinja+HNF', hnf(texto)))
        linea = '%-40s %4d tokens' % (nombre, len(quiere))
        if texto != texto_ref:
            linea += '  TEXTO DISTINTO'
            fallos += 1
        for camino, ids in caminos:
            d = primera_diferencia(quiere, ids)
            if d is None:
                linea += '  %s igual' % camino
            else:
                fallos += 1
                linea += '  %s se aparta en %d: %r / %r' % (camino, d, compat.decode(quiere[d:d + 3]), compat.decode(ids[d:d + 3]))
        print(linea)
        if texto != texto_ref:
            d = primera_diferencia(texto, texto_ref)
            print('    texto: plantilla %r / referencia %r' % (texto[max(0, d - 20):d + 30], texto_ref[max(0, d - 20):d + 30]))
    print('%d casos, %d diferencias' % (len(CASOS), fallos))
    if args.runtime:
        fallos += formato_del_motor(args.runtime, args.hnf, referencia)
    return 1 if fallos else 0


def formato_del_motor(runtime, hnf, referencia):
    """El formato propio del motor contra la referencia, por helios_runtime."""
    import json
    proc = subprocess.Popen([runtime, '--model', hnf, '--ctx', '4096'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1, errors='replace')
    n = [0]

    def esperar(pred):
        for linea in proc.stdout:
            ev = json.loads(linea)
            if ev.get('type') == 'error':
                raise SystemExit(str(ev))
            if pred(ev):
                return ev
        raise SystemExit('el runtime terminó')

    def turno(mensajes, preformateado, pensar, reiniciar=True):
        n[0] += 1
        if reiniciar:
            proc.stdin.write(json.dumps({'type': 'reset', 'request_id': 'r%d' % n[0], 'session': '0'}) + '\n')
            proc.stdin.flush()
            esperar(lambda e: e.get('request_id') == 'r%d' % n[0] and e.get('type') == 'result')
        proc.stdin.write(json.dumps({'type': 'turn', 'request_id': 't%d' % n[0], 'session': '0', 'messages': mensajes,
            'generation': {'temperature': 0, 'max_visible_tokens': 24, 'max_thinking_tokens': 48 if pensar else 0,
                           'preformatted': preformateado, 'reuse_prefix': preformateado, 'close_turn': True}},
            ensure_ascii=False) + '\n')
        proc.stdin.flush()
        return esperar(lambda e: e.get('type') == 'completed' and e.get('request_id') == 't%d' % n[0])

    esperar(lambda e: e.get('type') == 'ready')
    fallos = 0
    pregunta = [{'role': 'user', 'content': 'What is the capital of Spain? Answer in one word.'}]
    for esfuerzo, pensar in (('off', False), ('high', True)):
        motor = turno(pregunta, False, pensar)
        texto = referencia.render_string(pregunta, None, add_generation_prompt=True, reasoning_effort=esfuerzo)
        ref = turno([{'role': 'user', 'content': texto}], True, pensar)
        igual = motor['usage']['prefill_tokens'] == ref['usage']['prefill_tokens']
        if not pensar:
            igual = igual and motor['visible_text'] == ref['visible_text']
        fallos += not igual
        print('motor, un turno, esfuerzo %-4s  %s: %d tokens (referencia %d), %r / %r' % (
            esfuerzo, 'igual' if igual else 'DISTINTO', motor['usage']['prefill_tokens'], ref['usage']['prefill_tokens'],
            motor['visible_text'], ref['visible_text']))
    # Dos turnos: lo que queda en el KV, contra la conversación entera según la referencia.
    primero = turno(pregunta, False, False)
    segunda = [{'role': 'user', 'content': 'And of Portugal?'}]
    segundo = turno(segunda, False, False, reiniciar=False)
    historia = pregunta + [{'role': 'assistant', 'content': primero['visible_text']}] + segunda
    quiere = len(referencia.render_tokens(historia, None, add_generation_prompt=True, reasoning_effort='off'))
    tiene = segundo['model_state']['cache_position_before'] + segundo['usage']['prefill_tokens']
    fallos += tiene != quiere
    print('motor, dos turnos             %s: el KV llega a %d tokens antes de responder (referencia %d); fin del primero: %s' % (
        'igual' if tiene == quiere else 'DISTINTO', tiene, quiere, primero['finish_reason']))
    proc.stdin.write('{"type":"shutdown","request_id":"z"}\n')
    proc.stdin.flush()
    proc.wait(120)
    return fallos


if __name__ == '__main__':
    sys.exit(main())
