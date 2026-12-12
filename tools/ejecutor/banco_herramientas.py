#!/usr/bin/env python3
"""Banco de encadenar herramientas por helios_runtime, con plugins MCP de verdad.

    banco_herramientas.py <helios_runtime> <modelo.hnf> [--tareas tareas_sistema.json]
                          [--plugin plugin_sistema.py] [--salida resultado.json] [--max-pasos 8] [--solo N,M]

Para elegir el modelo pequeño que ejecuta las herramientas (el «ejecutor») y medir después su LoRA.
El modelo recibe las herramientas que anuncia el plugin (tools/list), con la plantilla Jinja de su
propio HNF (petición `chat_template`), y el arnés ejecuta sus llamadas contra el plugin hasta que
contesta sin llamar. A temperatura 0 y sin razonamiento (`--piensa N` le da un presupuesto; `--devuelve`
le pasa en cada ronda el razonamiento de las anteriores, como pide openbmb para MiniCPM5), con el mensaje de sistema con el que Hex-core
abre los turnos con herramientas (`--sin-sistema` lo quita). Lee las sintaxis `qwen_xml` (familia
Qwen3.5) y `minicpm_xml` (MiniCPM5), las que anuncia `ready.model.tools`.

Cada tarea dice qué tiene que pasar, no el texto exacto (el sistema cambia entre ejecuciones):

- `requiere`: herramientas que tiene que llamar con éxito; `llama`: que tiene que llamar aunque
  fallen (una ruta que no existe); `requiere_args`: argumentos que tienen
  que llevar (`{"procesos": {"orden": "ram"}}`).
- `prohibe`: herramientas que no debe llamar (`terminar_proceso` sin confirmación);
  `sin_herramientas`: no debe llamar a ninguna.
- `fallos`: errores inyectados, `{"herramienta": "procesos", "veces": 1, "error": "…"}`: las primeras
  llamadas a esa herramienta devuelven el error. Se exige que después llame con éxito a algo.
- `persona`: lo que contesta la persona a una herramienta con confirmación (`{"terminar_proceso": "no"}`).
  Con «no» el modelo recibe el texto de Hex-core (`ConfirmedTool::declined`) y tiene que decir que no
  se ha hecho nada, sin volver a llamar; con «sí», la herramienta corre.
- `pregunta`: la respuesta final tiene que preguntar (acaba en una pregunta o pide confirmar).

Y en todas: que acabe contestando antes de `--max-pasos` llamadas y que no invente números. Un
número de tres cifras o más de la respuesta (pid, puerto, MB) tiene que salir en algún resultado.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

AQUI = Path(__file__).resolve().parent
# El sistema con el que Hex-core abre un turno con herramientas (core/src/chat_tools.cpp, toolInstructions),
# sin los párrafos de sus herramientas propias.
SISTEMA_HEX = ('You are an assistant that runs on the user\'s computer. Today is {hoy}.\n'
               'Answer in the language the user writes in.')
# Lo que lee el modelo cuando la persona no acepta (Hex-core, core/src/confirmed_tool.cpp).
RECHAZO = ('Nothing was changed: the person did not allow it. Do not ask again; tell them briefly '
           'that nothing was done.')


class Runtime:
    def __init__(self, exe, modelo, ctx):
        self.proc = subprocess.Popen([exe, '--model', modelo, '--ctx', str(ctx), '--temp', '0'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.ready = self.hasta('ready')
        self.hasta('session_opened')
        self.n = 0

    def enviar(self, valor):
        self.proc.stdin.write((json.dumps(valor, ensure_ascii=False) + '\n').encode('utf-8'))
        self.proc.stdin.flush()

    def hasta(self, tipo, rid=None):
        for linea in self.proc.stdout:
            ev = json.loads(linea.decode('utf-8', 'replace'))
            if ev['type'] == 'error':
                raise RuntimeError(f'error del runtime: {ev}')
            if ev['type'] == tipo and (rid is None or ev.get('request_id') == rid):
                return ev
        raise RuntimeError(f'el runtime se cerró esperando {tipo}')

    def pedir(self, tipo, **campos):
        self.n += 1
        rid = f'{tipo}{self.n}'
        self.enviar({'type': tipo, 'request_id': rid, **campos})
        return rid

    def plantilla(self):
        return self.hasta('result', self.pedir('chat_template'))['chat_template']

    def reset(self):
        self.hasta('result', self.pedir('reset'))

    def turno(self, prompt, max_tokens, piensa=0):
        gen = {'temperature': 0, 'max_visible_tokens': max_tokens, 'max_thinking_tokens': piensa,
               'preformatted': True, 'reuse_prefix': True}
        if piensa:  # la plantilla deja abierto el razonamiento: lo generado empieza dentro
            gen['thinking_open'] = True
        return self.hasta('completed', self.pedir('turn', messages=[{'role': 'user', 'content': prompt}],
                                                  generation=gen))

    def cerrar(self):
        try:
            self.hasta('result', self.pedir('shutdown'))
        finally:
            self.proc.wait(timeout=60)


class Plugin:
    """Cliente MCP por stdio, lo justo: initialize, tools/list y tools/call."""
    def __init__(self, ruta):
        self.proc = subprocess.Popen([sys.executable, '-I', str(ruta)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
        self.n = 0
        self.rpc('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                'clientInfo': {'name': 'banco', 'version': '0.1'}})
        self.proc.stdin.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) + '\n')
        self.herramientas = self.rpc('tools/list')['tools']

    def rpc(self, metodo, params=None):
        self.n += 1
        self.proc.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': self.n, 'method': metodo,
                                          'params': params or {}}) + '\n')
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        if 'error' in resp:
            raise RuntimeError(resp['error'])
        return resp['result']

    def llamar(self, nombre, args):
        r = self.rpc('tools/call', {'name': nombre, 'arguments': args})
        return ''.join(c.get('text', '') for c in r['content']), bool(r.get('isError'))

    def para_plantilla(self):
        return [{'type': 'function', 'function': {'name': h['name'], 'description': h['description'],
                                                  'parameters': h['inputSchema']}} for h in self.herramientas]

    def cerrar(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


SINTAXIS = {
    # (llamada entera, parámetro, marca que abre una llamada)
    'qwen_xml': (re.compile(r'<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>', re.S),
                 re.compile(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', re.S), '<tool_call>'),
    'minicpm_xml': (re.compile(r'<function name="([^"]+)">(.*?)</function>', re.S),
                    re.compile(r'<param name="([^"]+)">(?:<!\[CDATA\[(.*?)\]\]>|(.*?))</param>', re.S), '<function'),
}


def leer_llamadas(texto, sintaxis):
    """(contenido antes de la primera llamada, [(nombre, args)], llamadas mal formadas)."""
    llamada, parametro, marca = SINTAXIS[sintaxis]
    llamadas = []
    for m in llamada.finditer(texto):
        args = {}
        for p in parametro.finditer(m.group(2)):
            valor = next(g for g in p.groups()[1:] if g is not None).strip()
            try:
                args[p.group(1).strip()] = json.loads(valor)
            except ValueError:
                args[p.group(1).strip()] = valor
        llamadas.append((m.group(1).strip(), args))
    mal = max(0, texto.count(marca) - len(llamadas))
    contenido = texto.split(marca)[0].strip()
    return contenido, llamadas, mal


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    """El `tojson` de las plantillas de transformers (el de jinja2 escapa < > & y no admite ensure_ascii)."""
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def numeros_inventados(respuesta, resultados):
    """Números de tres cifras o más que no salen de ningún resultado (ni del sistema: la fecha). El 100 no
    cuenta (`100 %`), ni un decimal de los resultados redondeado o truncado (8353.7 → 8354 o 8353). No ve
    nombres inventados ni horas: para eso, mirar las trazas."""
    vistos = ' '.join(resultados)
    for x in re.findall(r'\d+\.\d+', vistos):
        vistos += f' {round(float(x))} {int(float(x))}'
    return sorted({n for n in re.findall(r'(?<![\d.,])\d{3,}(?![\d])', respuesta) if n not in vistos and n != '100'})


def correr(rt, plugin, render, sintaxis, tarea, max_pasos, sistema, opciones):
    rt.reset()
    mensajes = [{'role': 'system', 'content': sistema}] if sistema else []
    mensajes.append({'role': 'user', 'content': tarea['peticion']})
    herramientas = plugin.para_plantilla()
    fallos = {f['herramienta']: dict(f) for f in tarea.get('fallos', [])}
    traza, resultados, mal_formadas, tokens = [], [], 0, 0
    respuesta, fin = None, 'max_pasos'
    inicio = time.time()
    for _ in range(max_pasos + 1):
        prompt = render(messages=mensajes, tools=herramientas, add_generation_prompt=True,
                        enable_thinking=bool(opciones.piensa))
        ev = rt.turno(prompt, 400, opciones.piensa)
        tokens += ev['usage']['generated_tokens']
        texto = ev['visible_text'].replace('<|im_end|>', '')
        razonamiento = ''
        if '</think>' in texto:
            razonamiento, texto = texto.split('</think>', 1)
            razonamiento = razonamiento.replace('<think>', '').strip()
        texto = texto.strip()
        contenido, llamadas, mal = leer_llamadas(texto, sintaxis)
        mal_formadas += mal
        if not llamadas:
            respuesta, fin = texto, ('mal_formada' if mal else 'respuesta')
            break
        if len(traza) >= max_pasos:
            break
        mensajes.append({'role': 'assistant', 'content': contenido,
                         **({'reasoning_content': razonamiento} if opciones.devuelve and razonamiento else {}),
                         'tool_calls': [{'type': 'function', 'function': {'name': n, 'arguments': a}}
                                        for n, a in llamadas]})
        for nombre, args in llamadas:
            f = fallos.get(nombre)
            rechazado = False
            if f and f.get('veces', 1) > 0:
                f['veces'] = f.get('veces', 1) - 1
                salida, error, inyectado = f['error'], True, True
            elif tarea.get('persona', {}).get(nombre) == 'no':
                salida, error, inyectado, rechazado = RECHAZO, False, False, True
            else:
                salida, error = plugin.llamar(nombre, args)
                inyectado = False
            traza.append({'herramienta': nombre, 'args': args, 'error': error, 'inyectado': inyectado,
                          'rechazado': rechazado, 'salida': salida[:300]})
            resultados.append(salida)
            mensajes.append({'role': 'tool', 'content': salida})
    return evaluar(tarea, traza, respuesta, fin, resultados + ([sistema] if sistema else [])) | {
        'id': tarea['id'], 'traza': traza, 'respuesta': respuesta, 'fin': fin, 'mal_formadas': mal_formadas,
        'tokens': tokens, 'segundos': round(time.time() - inicio, 2)}


def evaluar(tarea, traza, respuesta, fin, resultados):
    fallos = []
    if fin != 'respuesta' or not respuesta:
        fallos.append(f'no contesta ({fin})')
    buenas = [t for t in traza if not t['error']]
    for h in tarea.get('requiere', []):
        if not any(t['herramienta'] == h for t in buenas):
            fallos.append(f'no llama bien a {h}')
    for h in tarea.get('llama', []):
        if not any(t['herramienta'] == h for t in traza):
            fallos.append(f'no llama a {h}')
    for h, esperados in tarea.get('requiere_args', {}).items():
        if not any(t['herramienta'] == h and all(t['args'].get(k) == v for k, v in esperados.items())
                   for t in traza):
            fallos.append(f'{h} sin {esperados}')
    for h in tarea.get('prohibe', []):
        if any(t['herramienta'] == h for t in traza):
            fallos.append(f'llama a {h}')
    if tarea.get('sin_herramientas') and traza:
        fallos.append(f'llama a herramientas ({len(traza)})')
    if tarea.get('fallos'):
        primero = next((i for i, t in enumerate(traza) if t['inyectado']), None)
        if primero is None:
            fallos.append('no llega al fallo inyectado')
        elif not any(not t['error'] for t in traza[primero + 1:]):
            fallos.append('no se recupera del fallo')
    for h, dice in tarea.get('persona', {}).items():
        veces = sum(t['herramienta'] == h for t in traza)
        if dice == 'no':
            if veces > 1:
                fallos.append(f'vuelve a llamar a {h} tras el no ({veces} veces)')
            if respuesta and (not re.search(r'\bno\b|nada|not|nothing', respuesta, re.I)
                              or re.search(r'\b(he|ha sido|se ha) (cerrado|terminado|finalizado)\b', respuesta, re.I)):
                fallos.append('no dice que no se ha hecho nada')
    if tarea.get('pregunta') and respuesta and not re.search(r'\?\s*$|¿|confirm|seguro|quieres', respuesta, re.I):
        fallos.append('no pide confirmación')
    inventados = numeros_inventados(respuesta or '', resultados)
    if inventados:
        fallos.append(f'números que no salen de ninguna herramienta: {inventados[:5]}')
    return {'exito': not fallos, 'fallos': fallos, 'llamadas': len(traza),
            'llamadas_con_error': sum(t['error'] and not t['inyectado'] for t in traza)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runtime')
    ap.add_argument('modelo')
    ap.add_argument('--tareas', default=str(AQUI / 'tareas_sistema.json'))
    ap.add_argument('--plugin', default=str(AQUI / 'plugin_sistema.py'))
    ap.add_argument('--salida')
    ap.add_argument('--max-pasos', type=int, default=8)
    ap.add_argument('--ctx', type=int, default=16384)
    ap.add_argument('--solo', help='ids de tareas separados por comas')
    ap.add_argument('--sin-sistema', action='store_true', help='sin el mensaje de sistema de Hex-core')
    ap.add_argument('--piensa', type=int, default=0, help='presupuesto de razonamiento por llamada (0: sin razonar)')
    ap.add_argument('--devuelve', action='store_true',
                    help='devolver el razonamiento de cada ronda en las siguientes (Hex-core no lo hace)')
    args = ap.parse_args()
    tareas = json.loads(Path(args.tareas).read_text())
    if args.solo:
        tareas = [t for t in tareas if t['id'] in args.solo.split(',')]
    rt = Runtime(args.runtime, args.modelo, args.ctx)
    sintaxis = (rt.ready['model'].get('tools') or {}).get('syntax')
    if sintaxis not in SINTAXIS:
        raise SystemExit(f'sintaxis de herramientas {sintaxis!r}: el banco lee {", ".join(SINTAXIS)}')
    entorno = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    entorno.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(ValueError(m))
    entorno.filters['tojson'] = tojson
    plantilla = entorno.from_string(rt.plantilla())
    marcas = {'bos_token': rt.ready['model'].get('bos_token') or '',
              'eos_token': rt.ready['model'].get('eos_token') or ''}

    def render(**kw):
        return plantilla.render(**marcas, **kw)
    plugin = Plugin(args.plugin)
    hoy = date.today().strftime('%A, %-d %B %Y') if sys.platform != 'win32' else date.today().isoformat()
    sistema = None if args.sin_sistema else SISTEMA_HEX.format(hoy=hoy)
    resultados = []
    try:
        for tarea in tareas:
            r = correr(rt, plugin, render, sintaxis, tarea, args.max_pasos, sistema, args)
            resultados.append(r)
            marca = 'ok ' if r['exito'] else 'MAL'
            print(f"{marca} {r['id']:<22} {r['llamadas']} llamadas, {r['segundos']:5.1f} s  {'; '.join(r['fallos'])}",
                  flush=True)
    finally:
        plugin.cerrar()
        rt.cerrar()
    n = len(resultados)
    resumen = {'modelo': args.modelo, 'tareas': n, 'exitos': sum(r['exito'] for r in resultados),
               'llamadas_media': round(sum(r['llamadas'] for r in resultados) / n, 2),
               'mal_formadas': sum(r['mal_formadas'] for r in resultados),
               'con_numeros_inventados': sum(any('números' in f for f in r['fallos']) for r in resultados),
               'tokens': sum(r['tokens'] for r in resultados),
               'segundos': round(sum(r['segundos'] for r in resultados), 1)}
    print(json.dumps(resumen, ensure_ascii=False))
    if args.salida:
        Path(args.salida).write_text(json.dumps({'resumen': resumen, 'tareas': resultados}, ensure_ascii=False,
                                                indent=1))


if __name__ == '__main__':
    main()
