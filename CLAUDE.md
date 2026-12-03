# Héctor engine v1.1 — notas para Claude

Motor de inferencia local C++/CUDA para modelos HNF. Responde siempre en español.

## Este repositorio y el anterior

- **Este** (`Hector-engine-v1.1`, cuenta de GitHub `andres-agv`) es la copia limpia,
  con historial nuevo. Aquí va el trabajo nuevo y la limpieza.
- **El anterior** (`../Hector-engine`, cuenta `andresgv-beep`, rama `windows-qwen35`)
  queda como referencia para validar en Linux. Esta copia partió de su commit
  `138400d` con el mismo código de motor y el árbol ordenado.
- Un arreglo hecho en uno no está en el otro. Si afecta a lo que se valida en
  Linux, dilo y pregunta si se lleva también al anterior.
- La identidad de Git de este repositorio es local (`git config --local`). No
  toques la configuración global ni mezcles las dos cuentas.

## Reglas de trabajo

- Commit y push solo cuando el usuario lo pida. Mensajes de commit en inglés.
- Mantén README, CMake y pruebas al día con cada cambio: el usuario quiere el
  repositorio ordenado y sin cosas a medias.
- Di qué has comprobado y qué no. No des por hecho que algo funciona sin ejecutarlo.

## Compilar y probar (Windows)

Hace falta el entorno de Visual Studio 2022 (`vcvars64.bat`), CUDA Toolkit y Ninja.
Los ejecutables necesitan en el `PATH` la carpeta `bin\x64` de CUDA (cuBLAS).

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHELIOS_TEST_GEMMA4_HNF=<ruta al E4B .hnf>
cmake --build build
ctest --test-dir build --output-on-failure -j 1
```

- Resultado esperado en este equipo: 47 pruebas, 44 pasan y 3 se saltan por falta
  de modelo (`Gemma4VisionRunner26BTest`, `AttentionSplitModelTest`,
  `Qwen35SessionTest`). Sin `HELIOS_TEST_GEMMA4_HNF` se saltan cuatro más.
- Las pruebas con pesos reales cargan un modelo en la GPU: para antes cualquier
  `helios_server` que esté corriendo (con 8 GB no caben dos).
- Una prueba que no está en CTest se queda atrás sin que nadie lo note: las que
  necesitan modelo se registran con `helios_model_test` en CMake.
- La página `tools/helios_server.html` va incrustada en el ejecutable: tras
  cambiarla hay que recompilar `helios_server`, y antes pararlo.
- Binario para varias series de RTX: `-DHELIOS_CUDA_ARCHITECTURES="75;86;89;120"`.

## Estructura

- `src/`, `kernels/`: el motor. `src/inference_session.*` es la ruta única de
  generación; todo lo nuevo va sobre ella.
- `tools/helios_server.*`: servidor HTTP local y su página. `tools/helios_runtime.cpp`:
  servicio NDJSON que usa Hexos.
- `tests/`: todas las pruebas.
- `informes/`: planes, notas de diseño y mediciones internas. **No se publica**:
  está en `.gitignore` y solo existe en el disco del autor. No la añadas a Git ni
  enlaces a ella desde ficheros publicados. Su índice es `informes/ESTADO_ACTUAL.md`.
- `heredado/`: el asistente de terminal antiguo (`helios_chat`, `ck_policy`,
  `ck_dump`, `hexos_bridge`, `calibrate.py`, `hq31_ab.py`) y `helios_formatted`. Se compilan, pero
  llevan su propia ruta de generación y no reciben lo nuevo. No partas de ellos;
  qué es cada cosa está en `heredado/README.md`.

## Decisiones tomadas

- **Visión en RAM**: la torre de visión va en RAM por defecto, no en VRAM.
- **Página en español e inglés**: todo texto visible va en los dos idiomas
  (tabla `STRINGS`).
- **La página es una herramienta de pruebas**: sirve para cargar, medir y testear.
  Sin rediseños ni pulido por iniciativa propia.
- **El conversor es una herramienta aparte**: no se integra en la página.
- **Descarga de modelos**: se hará (Hugging Face o servidor propio), pero no se
  implementa hasta que el usuario lo pida.
- **Inkling 2**: se portará más adelante; no empezarlo ni proponerlo.

## Limpieza pendiente, por orden

1. `heredado/` se borra entero **después de validar en Linux** (decidido el
   2026-12-03). Hexos en producción no lo usa: solo sus herramientas de medición
   (`hexos_serve`, `tools/oraculo.py`) y la comparación de su CK con `ck_policy`.
   Antes de borrar, pasar esas baterías una última vez en Linux. Al borrar, quitar
   también `tests/test_ck_policy.cpp`, `tests/test_generate_kv.cpp` (usa
   `hexos_bridge`) y sus entradas en CMake, y avisar de que en
   `hexos-core` quedan huérfanos `hexos_serve`, `runtime/run-helios-chat` y esos
   scripts. Detalle en `heredado/README.md`.
   Los lanzadores de Hexos buscan `../Hector-engine/build/...`: con esta carpeta
   hay que darles `HELIOS_CHAT_BIN` y `HELIOS_RUNTIME_BIN`.
2. Comparar el contrato NDJSON (`tools/RUNTIME_PROTOCOL.md`) con el servidor HTTP
   y decidir si Hexos pasa a HTTP. Toca el repositorio `hexos-core`: revisarlo antes.
3. Partir los ficheros largos: `graph_builder.cpp`, `hnf_loader.cpp`,
   `inference_session.cpp`, `helios_server.cpp`.

Sin resolver en Windows: la GPU del portátil alterna entre unos 105 W y 40 W y el
mismo modelo da 83 o 53 tok/s; hasta saber qué lo causa, las velocidades medidas
en Windows no son comparables entre sí.
