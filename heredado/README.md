# Heredado

Código que se sigue compilando pero ya no es la ruta del motor. No partas de él
para nada nuevo: lo nuevo va sobre `src/inference_session.*`, que usan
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

Cuando se confirme en `hexos-core` que nada ejecuta estos binarios y que perfil,
memoria y política viven ya en el agente. Hasta entonces se conservan juntos.
