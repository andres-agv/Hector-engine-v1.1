# Heredado

Código que se sigue compilando pero ya no es la ruta del motor. No partas de él
para nada nuevo: lo nuevo va sobre `src/inference/inference_session.*`, que usan
`helios_runtime` y `helios_server`.

## El asistente de terminal antiguo

`helios_chat` no es solo otro bucle de generación: es un asistente completo en un
ejecutable, anterior a que esa capa pasara al agente de Hexos.

- `helios_chat.cpp`: bucle de generación y KV propios, perfil y memoria en
  `HELIOS_HOME` (`facts.md`, `episodic.md`, `candidates.md`), modos `/colega` y
  `/trabajo`, temperatura según el mensaje, pensamiento adaptativo (`/think`,
  `/no_think`) y ritmo de lectura (`/fast`).
- `ck_policy.*`: la política del CK que decide cuándo parar y cuánto presupuesto
  dar. Solo la usan `helios_chat`, `ck_dump` y `tests/test_ck_policy.cpp`.
- `ck_dump.cpp`: vuelca esa política como referencia, sin tocar CUDA.
- `hexos_bridge.*`: telemetría hacia Hexos por memoria compartida. El motor no
  la usa; solo `helios_chat` y `tests/test_generate_kv.cpp`. En Windows es un
  puente vacío.
- `calibrate.py`, `hq31_ab.py`: miden el comportamiento de ese asistente
  (identidad, memoria, coletillas, repeticiones) lanzando `build/helios_chat`.
  Dependen de su salida de texto y de sus variables de entorno, así que no se
  pueden apuntar a `helios_runtime` sin reescribirlos.

No recibe el plan de colocación, la caché de expertos, el contexto automático ni
el recorte: un modelo que no quepa entero en VRAM no cargará aquí.

## `helios_formatted.cpp`

Puente de prompts preformateados para clientes antiguos, sin entrega progresiva
ni cancelación. Hexos usa hoy `helios_runtime`.

## Cuándo se puede borrar

Todavía no, aunque el uso que queda es de medición y no de producción. El Hexos
que se arranca (`runtime/run-helios-native`, `runtime/run-local-release`) lanza
su agente Python contra `helios_runtime` por NDJSON y no toca nada de esta
carpeta. Lo que sigue es lo que aún depende de ella, revisado leyendo
`hexos-core` el 2026-12-03 (commit `7e89433`), sin ejecutarlo:

- `hexos_serve` arranca `helios_chat` por defecto y traduce su salida de terminal
  (`hexos/src/serve/`); `runtime/run-helios-chat` es su lanzador. Ningún lanzador
  de producción usa `hexos_serve`: solo lo llaman las herramientas de medición.
- `tools/oraculo.py` y `tools/medir_conversacion.py` usan `helios_chat` como
  oráculo del comportamiento cognitivo.
- Hexos tiene su propio `ck_dump` y lo compara con el de aquí sobre el mismo
  corpus: `ck_policy` es la referencia mientras dure esa migración.
- `hexos/agent/native.py` aún admite `helios_formatted` como puente de
  compatibilidad.

Esto corresponde a la fase E6 de `hexos-core/docs/PLAN_EVACUACION_COGNITIVA.md`
(«cortar la ruta legacy y adelgazar `helios_chat`»), que tiene hechas E2, E3 y E4
pero no esa. La carpeta se borra cuando E6 se cierre allí: la interfaz ya no
lanza un REPL y la política cognitiva no tiene referencia que mantener aquí.

Dos rutas a tener en cuenta al usar este repositorio con Hexos: sus lanzadores
buscan por defecto `../Hector-engine/build/helios_chat` y
`../Hector-engine/build/helios_runtime`. Con esta carpeta hay que pasarles
`HELIOS_CHAT_BIN` y `HELIOS_RUNTIME_BIN`, o cambiar allí el valor por defecto. Y
su documentación cita `src/ck_policy.*` y `tools/ck_dump.cpp`, que aquí están en
`heredado/`.
