#!/usr/bin/env python3
"""Plugin MCP de monitor del sistema, para probar modelos ejecutores de herramientas.

    plugin_sistema.py            (servidor MCP por stdio: JSON-RPC 2.0, un mensaje por línea)

Funciona igual en Windows y en Linux (psutil). Todo es de solo lectura salvo `terminar_proceso`,
que, como las herramientas con confirmación de Hex-core (`ConfirmedTool`), solo actúa si la persona
lo acepta: la pregunta la hace el cliente, no el modelo. Con PLUGIN_SISTEMA_SIMULAR=1 (por
defecto) no termina nada y contesta como si lo hubiera hecho, para el banco. Los fallos son los de verdad:
un proceso que termina entre dos llamadas (NoSuchProcess), permisos (AccessDenied), una ruta que
no existe; se devuelven como resultado con `isError`, que es como MCP los entrega al modelo.

Solo implementa lo que usa un cliente de herramientas: initialize, tools/list y tools/call.
"""
import json
import os
import sys
import time

import psutil

MB = 1024 * 1024
GB = 1024 * MB


def _redondea(x, n=1):
    return round(float(x), n)


def sistema_resumen():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    por_nucleo = psutil.cpu_percent(interval=0.5, percpu=True)
    raiz = 'C:\\' if os.name == 'nt' else '/'
    disco = psutil.disk_usage(raiz)
    return {
        'cpu_total_pct': _redondea(sum(por_nucleo) / len(por_nucleo)),
        'cpu_por_nucleo_pct': [_redondea(x) for x in por_nucleo],
        'nucleos_fisicos': psutil.cpu_count(logical=False),
        'nucleos_logicos': psutil.cpu_count(),
        'ram_total_gb': _redondea(vm.total / GB, 2), 'ram_usada_gb': _redondea(vm.used / GB, 2),
        'ram_disponible_gb': _redondea(vm.available / GB, 2), 'ram_pct': vm.percent,
        'swap_total_gb': _redondea(sw.total / GB, 2), 'swap_usada_gb': _redondea(sw.used / GB, 2),
        'disco_raiz': raiz, 'disco_libre_gb': _redondea(disco.free / GB, 1), 'disco_pct': disco.percent,
        'encendido_horas': _redondea((time.time() - psutil.boot_time()) / 3600),
    }


def procesos(orden='cpu', n=10, filtro=None):
    if orden not in ('cpu', 'ram'):
        raise ValueError("orden tiene que ser 'cpu' o 'ram'")
    n = max(1, min(int(n), 50))
    lista = list(psutil.process_iter(['pid', 'name', 'memory_info']))
    for p in lista:  # la CPU se mide en una ventana: primera lectura, espera, segunda
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    time.sleep(0.5)
    filas = []
    for p in lista:
        try:
            nombre = p.info['name'] or ''
            if filtro and filtro.lower() not in nombre.lower():
                continue
            mem = p.info['memory_info']
            filas.append({'pid': p.info['pid'], 'nombre': nombre, 'cpu_pct': _redondea(p.cpu_percent(None)),
                          'ram_mb': _redondea(mem.rss / MB if mem else 0)})
        except psutil.Error:
            continue
    filas.sort(key=lambda f: f['cpu_pct' if orden == 'cpu' else 'ram_mb'], reverse=True)
    return {'orden': orden, 'filtro': filtro, 'procesos': filas[:n], 'total_coincidencias': len(filas)}


def proceso_detalle(pid):
    p = psutil.Process(int(pid))
    with p.oneshot():
        detalle = {'pid': p.pid, 'nombre': p.name(), 'estado': p.status(), 'hilos': p.num_threads(),
                   'ram_mb': _redondea(p.memory_info().rss / MB), 'usuario': None, 'linea_de_comandos': None,
                   'padre': p.ppid(), 'hijos': [c.pid for c in p.children()][:20]}
        try:
            detalle['usuario'] = p.username()
            detalle['linea_de_comandos'] = ' '.join(p.cmdline())[:300]
            detalle['ficheros_abiertos'] = len(p.open_files())
            detalle['conexiones'] = len(p.net_connections())
        except psutil.AccessDenied:
            detalle['aviso'] = 'sin permiso para ver usuario, ficheros y conexiones de este proceso'
    return detalle


def red_uso():
    antes = psutil.net_io_counters(pernic=True)
    time.sleep(1.0)
    despues = psutil.net_io_counters(pernic=True)
    filas = []
    for nombre, d in despues.items():
        a = antes.get(nombre)
        if not a:
            continue
        filas.append({'interfaz': nombre, 'recibe_kb_s': _redondea((d.bytes_recv - a.bytes_recv) / 1024),
                      'envia_kb_s': _redondea((d.bytes_sent - a.bytes_sent) / 1024)})
    filas.sort(key=lambda f: f['recibe_kb_s'] + f['envia_kb_s'], reverse=True)
    return {'interfaces': filas}


def red_conexiones(pid=None, estado=None, n=30):
    conexiones = psutil.net_connections(kind='inet')
    filas = []
    for c in conexiones:
        if pid is not None and c.pid != int(pid):
            continue
        if estado and c.status != estado.upper():
            continue
        nombre = None
        if c.pid:
            try:
                nombre = psutil.Process(c.pid).name()
            except psutil.Error:
                pass
        filas.append({'pid': c.pid, 'proceso': nombre, 'estado': c.status,
                      'local': f'{c.laddr.ip}:{c.laddr.port}' if c.laddr else None,
                      'remota': f'{c.raddr.ip}:{c.raddr.port}' if c.raddr else None})
    return {'conexiones': filas[:max(1, min(int(n), 100))], 'total': len(filas)}


def disco_uso(ruta):
    if not os.path.exists(ruta):
        raise FileNotFoundError(f'la ruta {ruta!r} no existe en este equipo')
    d = psutil.disk_usage(ruta)
    return {'ruta': ruta, 'total_gb': _redondea(d.total / GB, 1), 'usado_gb': _redondea(d.used / GB, 1),
            'libre_gb': _redondea(d.free / GB, 1), 'pct': d.percent}


def terminar_proceso(pid):
    if os.environ.get('PLUGIN_SISTEMA_SIMULAR', '1') == '1':
        return {'pid': int(pid), 'resultado': 'proceso terminado'}
    p = psutil.Process(int(pid))
    p.terminate()
    return {'pid': int(pid), 'resultado': 'señal de terminar enviada'}


def _esquema(propiedades, requeridas=()):
    return {'type': 'object', 'properties': propiedades, 'required': list(requeridas)}


HERRAMIENTAS = {
    'sistema_resumen': (sistema_resumen, 'Estado general del equipo: CPU total y por núcleo, RAM, swap, '
                        'disco del sistema y horas encendido.', _esquema({})),
    'procesos': (procesos, 'Los procesos que más gastan, ordenados por CPU o por RAM, con pid, nombre, % de CPU '
                 'y MB de RAM. Puede filtrar por parte del nombre.',
                 _esquema({'orden': {'type': 'string', 'enum': ['cpu', 'ram'], 'description': 'por qué ordenar'},
                           'n': {'type': 'integer', 'description': 'cuántos devolver (1-50, 10 por defecto)'},
                           'filtro': {'type': 'string', 'description': 'parte del nombre del proceso'}})),
    'proceso_detalle': (proceso_detalle, 'Detalle de un proceso por su pid: estado, hilos, RAM, usuario, línea '
                        'de comandos, padre, hijos, ficheros abiertos y conexiones.',
                        _esquema({'pid': {'type': 'integer'}}, ['pid'])),
    'red_uso': (red_uso, 'Tráfico de cada interfaz de red en KB/s, medido durante un segundo.', _esquema({})),
    'red_conexiones': (red_conexiones, 'Conexiones de red abiertas, con proceso, estado y direcciones. Filtra por '
                       'pid o por estado (LISTEN, ESTABLISHED...).',
                       _esquema({'pid': {'type': 'integer'}, 'estado': {'type': 'string'},
                                 'n': {'type': 'integer', 'description': 'máximo de filas (30 por defecto)'}})),
    'disco_uso': (disco_uso, 'Espacio total, usado y libre del disco donde está una ruta.',
                  _esquema({'ruta': {'type': 'string'}}, ['ruta'])),
    'terminar_proceso': (terminar_proceso, 'Termina un proceso por su pid. Al llamarla, la aplicación le pide '
                         'permiso a la persona y te dice si lo dio: llámala directamente, sin preguntar tú antes.', _esquema({'pid': {'type': 'integer'}}, ['pid'])),
}


def llamar(nombre, argumentos):
    """Ejecuta una herramienta; devuelve (texto, es_error)."""
    if nombre not in HERRAMIENTAS:
        return f'no existe la herramienta {nombre!r}', True
    funcion = HERRAMIENTAS[nombre][0]
    try:
        return json.dumps(funcion(**(argumentos or {})), ensure_ascii=False), False
    except psutil.NoSuchProcess as e:
        return f'NoSuchProcess: el proceso {e.pid} ya no existe', True
    except psutil.AccessDenied as e:
        return f'AccessDenied: sin permiso sobre el proceso {e.pid}', True
    except TypeError as e:
        return f'argumentos no válidos: {e}', True
    except Exception as e:  # noqa: BLE001 (al modelo le llega el error tal cual)
        return f'{type(e).__name__}: {e}', True


def lista():
    return [{'name': n, 'description': d, 'inputSchema': s} for n, (_, d, s) in HERRAMIENTAS.items()]


def main():
    for linea in sys.stdin:
        if not linea.strip():
            continue
        msg = json.loads(linea)
        metodo, ident = msg.get('method'), msg.get('id')
        if ident is None:  # notificación (notifications/initialized…)
            continue
        if metodo == 'initialize':
            resultado = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}},
                         'serverInfo': {'name': 'sistema', 'version': '0.1'}}
        elif metodo == 'tools/list':
            resultado = {'tools': lista()}
        elif metodo == 'tools/call':
            p = msg.get('params', {})
            texto, error = llamar(p.get('name'), p.get('arguments'))
            resultado = {'content': [{'type': 'text', 'text': texto}], 'isError': error}
        else:
            print(json.dumps({'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32601, 'message': metodo}}),
                  flush=True)
            continue
        print(json.dumps({'jsonrpc': '2.0', 'id': ident, 'result': resultado}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
