# Héctor engine v1.1 — notas para Claude

Motor de inferencia local C++/CUDA para modelos HNF. Responde siempre en español.

## Este repositorio y el anterior

- **Este** (`Hector-engine-v1.1`, cuenta de GitHub `andres-agv`) es la copia limpia,
  con historial nuevo. Aquí va el trabajo nuevo y la limpieza.
- **El anterior** (`../Hector-engine`, cuenta `andresgv-beep`, rama `windows-qwen35`)
  ya no se trabaja: esta copia partió de su commit `138400d`. Todo, también la
  validación en Linux, se hace aquí, y no se le llevan arreglos.
- La identidad de Git de este repositorio es local (`git config --local`). No
  toques la configuración global ni mezcles las dos cuentas.

## Reglas de trabajo

- Commit y push solo cuando el usuario lo pida. Mensajes de commit en inglés.
- Mantén README, CMake y pruebas al día con cada cambio: el usuario quiere el
  repositorio ordenado y sin cosas a medias.
- Di qué has comprobado y qué no. No des por hecho que algo funciona sin ejecutarlo.
- Ningún fichero propio de `src/`, `kernels/`, `tools/`, `tests/` o `cmake/` pasa de 700
  líneas: lo comprueba `FileSizeTest` (`cmake/check_file_sizes.cmake`; fuera
  quedan `third_party/`, `heredado/`, `src/tokenizer/unicode_tables.hpp` y `src/tokenizer/unicode_categories.hpp`, que se generan;
  la segunda con `tools/tokenizer/unicode_categories.py`).
  Cuando uno crece, se parte por responsabilidades en ese momento: los ficheros
  de miles de líneas hacían que cada optimización se enredara con todo lo demás.

## Compilar y probar (Windows)

Hace falta el entorno de Visual Studio 2022 (`vcvars64.bat`), CUDA Toolkit y Ninja.
Los ejecutables necesitan en el `PATH` la carpeta `bin\x64` de CUDA (cuBLAS).

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHELIOS_TEST_GEMMA4_HNF=<ruta al E4B .hnf>
cmake --build build
ctest --test-dir build --output-on-failure -j 1
```

- Resultado esperado en este equipo (Windows, 2026-12-07, con el E4B y el Qwen3.5 9B
  configurados): 63 pruebas, 58 pasan y 5 se saltan por falta de modelo
  (`Gemma4VisionRunner26BTest`, `AttentionSplitModelTest`, `Flux2PipelineTest`,
  `QImage21PipelineTest`, `RuntimeImageTest`). `Gemma4GraphModelTest` (capas reales
  contra la CPU) y `RuntimeCancellationTest` (el protocolo, con Python 3) piden
  `HELIOS_TEST_GEMMA4_HNF`; antes no estaban en CTest y se habían quedado atrás sin
  que se notara (la primera esperaba los formatos del E4B antiguo; la segunda leía
  la tubería en cp1252 en Windows). En Linux eran 56, 54 pasan y 2 se saltan
  (2026-12-06), antes de esas dos y de `FileSizeTest`. En Linux el 2026-12-08 (rama
  `formato-hq31-g16`, con `QImage2512PipelineTest` y `HQ31G16Test`): 65 pruebas; con solo
  Qwen-Image-2512 configurado, 48 pasan y 17 se saltan, y con hex-image y FLUX.2 pasan también
  `QImage21PipelineTest`, `Flux2PipelineTest` y `RuntimeImageTest`. En Linux el 2026-12-09 (rama `inkling2`, con
  `Inkling2CacheTest` sobre el sintético con los expertos originales y `MoeFp4Test`): 67 pruebas, 53 pasan,
  8 se saltan y 6 fallan, las seis por el modelo y no por el código: cinco cargan el Gemma E2B de este equipo, convertido el 2026-12-06 sin las
  marcas `chat_*` que Gemma exige desde el 2026-12-07, y `Gemma4TokenizerModelTest` espera el E4B.
  El E4B se reconvirtió el 2026-12-09 con el conversor actual (`--compacto --vision --importance
  .../importance-down-e4b`, 5,5 GB) desde el checkpoint de Google de ese día: su tokenizer trae 514.653
  merges (Google quitó 219 tokens rotos el 2026-11-03; antes, 514.906) y la prueba acepta los dos. Con él
  pasan las pruebas de Gemma y del runtime (texto e imagen, ~90 tok/s en la 4070 Ti): con `main` en
  `21b8cc8` y `HELIOS_TEST_GEMMA4_HNF` apuntando a él, 67 pruebas, 59 pasan y 8 se saltan.
- `FlashDecodeDefaultTest` vigila que todo motor nazca con la atención rápida y que el decode use flash desde el primer token
  (`flash_decode_min_seq` ≤ 64). El kernel se elige al empezar cada turno: con el
  umbral antiguo (1024) las conversaciones cortas se quedaban con la referencia y
  el E4B bajaba de 84 a 73 tok/s conforme crecía el contexto (2026-12-07).
- `Gemma4TokenizerModelTest` pasa los vectores de referencia del tokenizador con el E4B y
  comprueba la caché de BPE por trozo (mismos ids con y sin ella). Cada turno se
  tokeniza el prompt entero; sin la caché, un mensaje de ~25k tokens costaba ~4 s antes
  del primer token en cada turno siguiente (ahora ~0,1 s). El primer turno sigue
  pagando el BPE en frío, cuadrático en cada trozo (`merge_piece`).
- Las pruebas con pesos reales cargan un modelo en la GPU: para antes cualquier
  `helios_server` que esté corriendo (con 8 GB no caben dos).
- Una prueba que no está en CTest se queda atrás sin que nadie lo note: las que
  necesitan modelo se registran con `helios_model_test` en `cmake/tests_model.cmake`; las demás, con
  `helios_test` en `cmake/tests.cmake`.
- La página `tools/helios_server.html` va incrustada en el ejecutable: tras
  cambiarla hay que recompilar `helios_server`, y antes pararlo.
- **Configura y compila desde la misma consola** (2026-12-04). Este Visual Studio
  solo tiene el idioma español, y el aviso de `/showIncludes` («Nota: inclusión
  del archivo:») lleva una «ó» cuyos bytes dependen de la página de códigos de la
  consola. CMake guarda el aviso al configurar y Ninja lo compara byte a byte al
  compilar: si las dos consolas no coinciden, cada objeto sale con cero
  dependencias, un cambio que solo toca un `.hpp` no recompila nada y
  `cmake --build` dice «no work to do». Pasó aquí; se arregló reconfigurando con
  `cmake --fresh` desde la consola de Claude (UTF-8, 65001), que es desde donde
  se compila. Para comprobarlo: `ninja -C build -t deps
  CMakeFiles/helios-engine.dir/src/inference/inference_session.cpp.obj` tiene que listar
  cabeceras. Si sale `#deps 0`, `cmake --fresh` con las mismas opciones y
  compilar entero. `VSLANG=1033` no sirve mientras no se instale el paquete de
  idioma inglés de Visual Studio; con él el aviso sería ASCII y el problema
  desaparecería del todo.
- Binario para varias series de RTX: `-DHELIOS_CUDA_ARCHITECTURES="75;86;89;120"`.

## Publicar una versión del motor para Hex

Hex no mira los commits: descarga `engine-windows-x64.json` de la **última
release** de este repositorio (`releases/latest`) e instala el motor si su
versión es más nueva que la que tiene. Un cambio en `main` no llega a nadie hasta
que se publica una release; pasó el 2026-12-06 con el commit que quitó la K de
los formatos HQS.

1. Fusiona en `main` lo que va a salir y súbelo. La release sale de un commit
   publicado; el script se niega si hay cambios sin commit.
2. Compila `helios_runtime` en Release para las cuatro series, en una carpeta
   aparte (un worktree en ese commit sirve):
   `cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release "-DHELIOS_CUDA_ARCHITECTURES=75;86;89;120"`
   y `cmake --build build-rel --target helios_runtime` (unos 10 minutos).
3. Pruébalo con un modelo real antes de publicar: que cargue con `--ctx auto` y
   responda a un turno de texto y a uno con imagen.
4. Empaqueta: `python tools/package_engine_windows.py build-rel <salida> <versión>`.
   La versión es la fecha con puntos (`2026.12.06`); si ese día ya hay una, se
   añade un número (`2026.12.06.1`). Hex compara por números, así que la nueva
   tiene que ser mayor que todas las anteriores.
5. Publica con la etiqueta `engine-<versión>`, como release normal marcada como
   la última (no prerelease), con todos los ficheros de `<salida>`:
   `gh release create engine-<versión> --target <commit completo> --title "Héctor engine <versión> (Windows x64)" --notes-file <notas> --latest <salida>/*`.
   Las notas llevan una parte en inglés y otra en español.
6. Comprueba que `https://github.com/andres-agv/Hector-engine-v1.1/releases/latest/download/engine-windows-x64.json`
   ya da la versión nueva: GitHub tarda unos minutos en mover `latest`. En Hex,
   Ajustes › Motor y modelo la ofrece entonces.

Si cambia el protocolo de `helios_runtime` (`ready.protocol`), sube también
`PROTOCOL` en el script: Hex no carga un motor de otro protocolo.

**Linux x86-64**, a la misma release: Hex en Linux lee `engine-linux-x64.json`.
Se compila en el Ubuntu 22.04 de WSL del PC de Windows (ve la GPU por el driver de
Windows; CUDA 13.3 del repositorio `wsl-ubuntu` de NVIDIA en `/usr/local/cuda-13.3`,
patchelf y libxxhash-dev de apt), con el mismo `cmake` de arriba y desde el mismo
commit. Luego `python3 tools/package_engine_linux.py build-rel <salida> <versión>`:
mete el runtime, cudart, cuBLAS y libxxhash con RPATH `$ORIGIN`, comprueba que todo
se resuelve desde la carpeta y escribe el manifiesto. Pide glibc 2.34 (Ubuntu 22.04,
Debian 12, Fedora 35 o posteriores). Pruébalo copiado a otra carpeta y con
`env -i`, sin el Toolkit a la vista, y sube sus ficheros con
`gh release upload engine-<versión> <salida>/*`.

## Estructura

- `src/`, `kernels/`: el motor, en carpetas por función desde el 2026-12-31 (qué hay en cada una, en el README).
  `src/inference/inference_session.*` es la ruta única de generación; todo lo nuevo va sobre ella.
  - Las cabeceras se incluyen por su nombre, sin carpeta (`#include "engine.hpp"`): no repitas un nombre en dos
    carpetas, y si añades una, va también en `HELIOS_INCLUDE_DIRS` (`CMakeLists.txt`).
  - Un modelo nuevo de imagen o vídeo va en su carpeta de `src/diffusion/`; uno de texto con clase propia, en la suya de
    `src/`; sus kernels, en `kernels/models/`.
  - Los ficheros se movieron sin cambiar de nombre: para el historial de uno, `git log --follow`.
- `tools/helios_server.*`: servidor HTTP local y su página; sus piezas, en `tools/server/`.
  `tools/helios_runtime.cpp`: servicio NDJSON que usa Hexos; sus piezas, en `tools/runtime/`.
- El resto de `tools/` va en subcarpetas: `hnf/` (inspección y refinado),
  `gemma4/`, `qwen35/`, `qwen4/`, `flux2/`, `inkling2/`, `glimmer/`, `minicpm5/` (volcados y referencias en Python), `bench/`,
  `quant_bench/` y `ejecutor/` (banco de encadenar herramientas con un plugin MCP). En la raíz de `tools/` solo
  queda lo que sirve modelos.
- `CMakeLists.txt` y `cmake/`: en la raíz, las versiones, las arquitecturas CUDA, las listas de fuentes del motor y
  la biblioteca. Un `.cpp` o `.cu` nuevo del motor se añade ahí. En `cmake/`: `compiler.cmake` (opciones de cada
  compilador), `dependencies.cmake`, `helpers.cmake` (`helios_program`, `helios_standalone`, `helios_test`, `helios_model_test`),
  `programs.cmake` (lo que se reparte y lo heredado), `tools.cmake`, `tests.cmake` y `tests_model.cmake`. Se incluyen con
  `include`, así que las rutas siguen siendo relativas a la raíz del repositorio.
- `tests/`: todas las pruebas. `tests/sesiones_test.cpp` (aislamiento entre
  sesiones) está en CTest como `SessionIsolationTest`, con el Gemma 4 pequeño.
- `informes/`: planes, notas de diseño, mediciones internas y comparativas. **No se publica**: es un
  enlace (en `.gitignore`) a `../Docs_helios_project/hector/informes`, el repositorio privado de
  documentación (`andres-agv/Docs_helios_project`, con `hector/`, `convertidor/` y `hex-core/`). No lo
  añadas a Git ni enlaces a él desde ficheros publicados. Su índice es `informes/ESTADO_ACTUAL.md`.
- **Las comparativas con otros motores y formatos** no van en los
  repositorios públicos (motor, conversor, Hex-core: los tres son públicos), ni en README, CLAUDE.md,
  docs ni mensajes de commit: van al repositorio privado (decidido el 2026-12-09, para comparar sin
  malentendidos con la comunidad). En lo público, solo lo propio: recetas, propiedades y mediciones
  frente al original.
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
- **El conversor es una herramienta aparte** (`../Hector-convert-v10`, en Rust): no se integra en la página.
- **La plantilla sale del HNF**: `helios_runtime` anuncia `chat_template_bytes` en
  `ready` y devuelve la plantilla Jinja del HNF con la petición `chat_template`
  (2026-12-04). El motor no la interpreta. `ready` anuncia también `bos_token` y
  `eos_token`, leídos del tokenizer del HNF, que son los valores que la plantilla
  espera, `thinking`, las marcas entre las que el modelo razona (o `null`), con las
  que el cliente separa el razonamiento de la respuesta, y `tools`, cómo llama el
  modelo a herramientas (sintaxis y marcas, o `null`), que saca `detect_tool_format`
  (`src/tokenizer/tool_format.hpp`) de la plantilla y del tokenizer (2026-12-05). Lo usa `Hex-core` (`andres-agv/Hex-core`), el cliente nuevo; `hexos-core`
  sigue con su fichero `.jinja` suelto.
- **Las imágenes procesadas cuentan para el prefijo** (2026-12-04): un adjunto
  queda anotado en el seguimiento del KV como su marcador más relleno, así que
  un prompt preformateado reenviado entero lo reaprovecha y solo se adjuntan las
  imágenes nuevas. Un marcador que no está en el KV y no trae adjunto es
  `image_marker_mismatch`. Un turno admite varios adjuntos: cada adaptador sigue
  procesando uno por llamada y la sesión recorre el prompt de marcador en
  marcador (`inference_session_turn.cpp`). Contrato en `tools/RUNTIME_PROTOCOL.md`,
  comprobado con el E4B en `tests/test_runtime_cancellation.py` (un adjunto) y
  en `test_runtime_real` de Hex-core (varios). Sin probar con Qwen 3.5 ni con el
  Gemma 26B.
- **Copias del estado lineal donde se aparta la plantilla** (2026-12-05): en la
  familia Qwen3.5 rebobinar vuelve a la copia del estado más cercana por debajo.
  La plantilla del 3.5/3.6 quita el razonamiento de los turnos ya contestados, así
  que el turno siguiente se aparta en la marca `<think>` del anterior; sin copia
  ahí, cada turno volvía al principio del anterior (con Hex-core y el 35B,
  0 reaprovechados). Ahora hay ancla antes de esa marca (`thinking_anchor`) y
  antes del último token de una respuesta cortada por longitud.
  `Qwen35SessionTest` comprueba los puestos exactos. Partir el prefill en la
  marca cambia el redondeo: en casi empates el texto a temperatura 0 puede
  cambiar respecto a versiones anteriores (medido: «Cat, Dog» / «Dog, Cat»). Las
  pruebas comparan texto solo entre caminos con las mismas tandas.
- **Copias en los comienzos de turno y anillos propios en préstamo** (2026-12-07,
  rama `anclas-fondo`): el extractor de memoria de Hex manda en su sesión de fondo
  las mismas instrucciones con otro mensaje cada vez y solo el E4B reaprovechaba.
  En Qwen la copia más cercana estaba en 0: ahora el prefill deja copia antes de
  los tres últimos `<|im_start|>` (`prefill_anchors`, `kTurnAnchors`). En el
  Gemma 26B la sesión de fondo toma prestados los anillos de `"0"` y el runtime la
  vaciaba en cada turno: ahora guarda sus anillos al acabar y los recupera en el
  siguiente (`tools/runtime/sesiones.cpp`, una copia más en RAM). Medido con
  `test_runtime_real` de Hex-core en E4B, 9B, 26B y 35B: el segundo extracto
  reaprovecha 323–328 tokens en los cuatro; el chat principal no cambia de
  velocidad. Pruebas: el caso nuevo de `Qwen35SessionTest` y el del invitado en
  `test_borrowed_rings`.
- **Copia fija al final de las instrucciones** (2026-12-21): con el contexto lleno Hex suelta
  los turnos antiguos y reenvía el `system` con los últimos, y en la familia Qwen3.5/Qwen4 se
  reaprovechaba 0 (en el portátil, 10k tokens releídos en 51 s): de las 8 anclas
  (`LinearState::kMaxAnchors`) se desaloja la más antigua, y la del final del `system` caía a
  los pocos turnos. Ahora, cuando el prefill empieza la conversación, `leading_system_end` busca
  el primer turno que no es `system`, deja ancla ahí (`instructions_end`) y `LinearState::keep`
  impide desalojarla. Sirve también al cambiar a otra conversación con las mismas
  instrucciones. `Qwen4QsaTest` lo vigila con el sintético (con el código anterior, 0 de 12).
- **Se mira la RAM antes de anclar** (2026-12-04): `Model::load` compara lo que
  va a RAM anclada con la disponible y se niega con «no hay RAM suficiente»
  (`src/core/host_ram.hpp`, `HELIOS_RAM_RESERVA_MB`). Nace de dos caídas del equipo
  Linux con el Qwen 3.6 35B forzado a 64 huecos: anclaba la copia completa de
  los expertos (~20 GB) y encima la reserva (~13,7 GB) en 30 GB.
- **Los expertos fuera de VRAM van donde quepan** (2026-12-04, rama
  `engine/safe-moe-memory`): `choose_expert_memory` elige copia completa (solo
  con holgura: margen más un quinto de la RAM, mínimo 4 GiB, y desde el 2026-12-15 como
  mucho la mitad de lo que ancla la copia), reserva leída del
  fichero (el cargador no lee esos expertos; la caché los trae a VRAM y a la
  reserva con `pread`, así que nunca se juntan copia y reserva) o fichero mapeado
  (solo Linux). `HELIOS_EXPERTOS_RAM` fuerza un modo. El plan del Qwen baja ya
  hasta top-k + 8 huecos, como el de Gemma (antes, la mitad: el 35B no cargaba en
  12 GB). Comprobado en Linux, 4070 Ti y 2080 Ti, con el 35B y el 26B en los tres
  modos y con 8 GiB simulados: texto idéntico en todos los modos, pico de 15,9 GB
  con el 35B automático (antes caía el equipo). Cifras en el README («Memoria»).
  En Windows (8 GB, 26B con 22 de 128 huecos) cargan y dan el mismo texto la
  reserva, que es la que elige el automático (13-15 tok/s), y la completa
  forzada (17-18); allí no hay modo fichero y la reserva se lee con
  `std::ifstream` en vez de `pread`. Una carga de unas quince falló al anclar
  la reserva (9,9 de 11,2 GiB, con 15,9 disponibles) y la siguiente entró. Causa
  probable, no demostrada: otra sesión estaba cargando el E4B en ese momento y
  se llevó RAM que ya se había contado como libre (la comprobación mira la RAM
  una vez, al empezar). No se reprodujo con la caché de disco llena, con 15 GiB
  de RAM ni con 10 GiB de compromiso libre. Queda un reintento por parte
  (`kPinAttempts` en `expert_cache.hpp`) que no se ha visto actuar. Decidido
  con el usuario: no perseguirlo ahora; si vuelve a saltar sin otra carga a la
  vez, entonces sí. Las cargas que no pasan por
  `Model::load` (pruebas que usan `HnfLoader` a pelo) no tienen esta comprobación.
- **En Windows lo anclado tiene un tope propio** (2026-12-05, rama
  `engine/moe-memoria-windows`): la RAM de `cudaHostAlloc` cuenta como memoria
  compartida de la GPU, que WDDM limita a la mitad de la RAM. El Qwen 3.6 35B en
  la 5070 Laptop (8 GB, 31,6 GiB) pasaba la cuenta de RAM y fallaba al anclar la
  reserva a los 14.394 MiB, con 15.414 de presupuesto de DXGI. Ahora
  `Model::load` lee ese presupuesto (`platform::gpu_shared_budget_bytes`, por
  LUID de la tarjeta) y `choose_expert_memory` no elige un modo que no entre
  (`host_pin_limit`, 256 MiB de margen; `HELIOS_ANCLABLE_MB` lo simula). El 35B
  se niega en 2 s diciendo por qué. Puede explicar también el fallo suelto del
  26B de arriba (otra carga a la vez se come el mismo presupuesto). Que el 35B
  cargue aquí pide no anclar los expertos de RAM: diseño en
  `informes/DISENO_MOE_MEMORIA_2026-12-05.md` (no se publica).
- **Modo mapeo de los expertos** (2026-12-05, pieza A de ese diseño): los que no
  están en VRAM se quedan en el fichero mapeado (el cargador no los lee) y solo se
  ancla un anillo del tamaño de una capa (`E - huecos` expertos, unos 360 MiB en el
  35B). Los kernels de expertos (`run_moe_experts_reference` y
  `launch_moe_experts_decode`) paran tras el router y llaman al enganche de la capa
  (`kernels::set_moe_fetch_hook`, por puntero del mapa); `ExpertCache::fetch` pide los
  trozos al sistema de golpe (`platform::prefetch`: `PrefetchVirtualMemory`, de 1,4 a
  3,2 GB/s en frío), los copia con la CPU y apunta el mapa. En decode los sube además
  a la VRAM en ese momento (LRU), para que cada uno se lea del fichero y cruce el PCIe
  una sola vez; en el prefill se leen del anillo. Con el enganche puesto el decode MoE
  no va en CUDA Graph (`has_host_synchronized_op`); la espera cuesta unos 77 µs por
  capa. El automático lo elige detrás de la reserva y del fichero (en Linux con HMM
  no cambia nada); `HELIOS_EXPERTOS_RAM=mapeo` lo fuerza. El tensor de expertos de
  cada capa apunta al anillo con `TensorRegistry::point_storage` (no es suyo). Medido
  en la 5070 Laptop con el Qwen 3.6 35B: carga sola con contexto de 4096 anclando
  1.458 MiB (antes se negaba) y va a 13-18 tok/s la primera vez y a 18-23 la
  segunda, con más fichero en la caché de disco; con 2048 y
  `HELIOS_VRAM_RESERVA_MB=700`, mismos 62 huecos, el texto es idéntico al de la
  reserva y va a 24,1/21,5 tok/s contra 23,2/16,2 (la reserva hace dos copias por
  fallo). Con poca RAM libre el fichero no cabe en la caché de disco y se lee del
  disco: con 14 GB libres bajó a 12-14 tok/s. Verificado en Linux el 2026-12-06 (4070 Ti,
  35B en el disco externo, `helios_runtime`, dos turnos a temperatura 0):
  - el automático sigue eligiendo la reserva;
  - texto idéntico en automático, reserva, fichero y mapeo forzado;
  - mapeo: 12,7/10,0 tok/s, 1,4 GB anclados, carga en 13 s;
  - reserva: 35,2/24,9 tok/s, 11,9 GB anclados, 64 s;
  - fichero: 2,5/2,9 tok/s.

  Con el Qwen4 no se ha probado el mapeo (allí el automático elige la reserva).
- **La ventana automática mira la VRAM libre de verdad** (2026-12-09): el 9B en una 2060 SUPER
  de 8 GB (Windows) elegía 28k, llenaba la tarjeta y generaba a 35 tok/s, cuando por ancho de
  banda le tocan unos 60 (la 2080 Ti da 84). `--ctx auto` usaba `cudaMemGetInfo`, que en Windows
  no siempre ve a los demás procesos; ahora usa `free_vram_bytes()` (`src/core/vram_budget.hpp`), como
  FLUX y hex-image, y el registro dice «libres X de Y que ve CUDA» cuando difieren. En Linux no
  cambia nada (comprobado). Sin probar en Windows: que la causa fuera esa está por confirmar. Una
  3060 Ti (mismo ancho de banda) con el motor 2026.12.09 eligió 27.648 y fue a 60,6 tok/s, así que
  el tamaño de la ventana por sí solo no lo explica: falta mirar en la 2060 SUPER el estado de la GPU
  (P4) y si crece la memoria compartida.
- **Un solo grupo de opciones de atención** (2026-12-30; `AttentionOptions`, `src/core/attention_options.hpp`): lo llevan
  `EngineConfig::attention` y `Model::Config::attention`, con los mismos valores, todo encendido. Antes el modelo las traía
  encendidas y el motor apagadas, y lo que no pasaba por `Model::load` iba por los kernels de referencia sin querer: el
  codificador de Qwen-Image, `qwen35_refine`, los volcados y `quant_bench`. `gemma4_moe_generate` y `hnf_refine` se habían
  quedado con el umbral viejo de 1024. Quien quiera la referencia (pruebas) la pide: `AttentionOptions::reference()`.
  - En una RTX 5070 Laptop, el codificador de Qwen-Image-2512 con 489 tokens de prompt pasa de 345 a 220 ms; con 23, igual
    (170 ms). Las imágenes cambian en detalles, con la misma escena y calidad (24,0 y 16,7 dB entre antes y después). FLUX.2,
    idéntica bit a bit. Texto igual que en la 2026.12.29 en seis modelos.
  - Los volcados y refinados hechos antes no se reproducen bit a bit. Sin probar: una Turing, donde el codificador iría por los
    GEMM de cuBLAS y su memoria de trabajo; Qwen-Image-2.1; y los refinadores con un modelo.
  - `RuntimeExpertosDiscoTest` pide 12 huecos, para el sintético: con el MiniCPM5 real falla al cargar. A mano, con 64, pasa.
- **La carga, por familias** (2026-12-30; sin cambios de comportamiento): `Model::load`
  (`src/inference/inference_model.cpp`) es una lista de pasos y lo propio de cada modelo va en su `ModelFamily` (`src/inference/model_family.hpp`):
  plan de memoria, qué se monta tras los pesos, visión, tamaño del estado y qué `SessionState` usa. Gemma 4 y los demás del
  GraphBuilder, en `inference_model_graph.cpp`; Inkling 2, en `inference_model_inkling2.cpp`; los pasos comunes, en
  `inference_model_memory.cpp` (RAM y ventana) e `inference_model_info.cpp` (muestreo y lo que se anuncia). Un modelo nuevo
  añade su familia y su línea en `make_model_family`, no ramas en la carga.
  - Comparado con la 2026.12.29 en una RTX 5070 Laptop: mismo `ready`, mismos avisos y mismo texto en el Qwen 3.5 9B (ventana
    automática, fija, partido con `HELIOS_REPARTO_FORZADO` y con foto), MiniCPM5 y los dos Qwen4, y los mismos errores de
    carga. Y en Linux con el Qwen4 hq4-hq8: 4070 Ti + 2080 Ti repartido, y cada una sola. En
    el portátil, también con Gemma E4B, Gemma 26B e Inkling 2 Mini, con foto, y sus pruebas de ctest. Sin probar: Gemma 12B y
    un Gemma repartido entre dos GPUs (`HELIOS_REPARTO_FORZADO` no vale para Gemma).
  - **Fallo anterior, conservado a propósito:** el plan de un Gemma se hace siempre con la tanda de texto (1024), aunque la
    torre del E2B/E4B empuje 6144 de una vez: `is_gemma4` aún valía `false` al planificar, así que el arreglo del
    2026-12-14 (`2c6fa93`) no llegaba al plan. Está en `kPlanTanda` (`inference_model_graph.cpp`). Hoy lo tapa la reserva de
    1.400 MiB: con el E4B y la ventana fija, lo que se gasta pasa del plan en 878 MiB con texto (8k y 32k, medido) y unos
    1.140 con foto (estimado). Con una `HELIOS_VRAM_RESERVA_MB` menor sí puede faltar sitio.
- **Ventana automática de 40k en los que no caben enteros** (2026-12-28, en la release 2026.12.29; `src/inference/auto_window.hpp`): los
  repartidos y los que van con caché de expertos se quedaban en 8.192, y en Hex una tarea con herramientas los llenaba. Ahora
  buscan 40.960; bajan hasta 32.768 si por la ventana se pierde más de un cuarto de los huecos que habría con 8.192, y de ahí
    solo si se pierde más de la mitad (menos de 30k se llena con una búsqueda en la web); suben hasta 65.536
  si no falta ningún experto. Inkling 2 usa la misma regla.
  - Medido con el Qwen4 35B hq4-hq8 (de 8k a 40k, seis preguntas cortas): 4070 Ti + 2080 Ti, 215 a 205 huecos, misma
    velocidad (~90 tok/s); 4070 Ti sola, 101 a 91, un 3-4 % menos; 8 GB simulados con la CPU, 54 a 44, sin diferencia
    apreciable. Con `--ctx auto` y 29.557 tokens de prompt responde bien en los tres (76, 67 y 38 tok/s); leerlos cuesta 30,
    39 y 125 s.
  - En Windows lo anclado tiene tope, y con 32k la reserva del Qwen4 hq3-hq8 no entra en una RTX 5070 Laptop con 32 GB: pasa
    al mapeo, a 24 tok/s en vez de 37. Por eso, sin `HELIOS_EXPERTOS_CPU`, el que acaba en el mapeo usa la CPU si la cuenta
    dice que compensa (`ExpertCpuRequest::SiFalta`; 0 la quita). Medido allí (2026-12-29): hq3-hq8, 37 con 8k y 37 con 32k;
    hq4, 21 y 36; MiniCPM5, 91 con 8k y 74-79 con 40k, sin CPU.
  - `AutoWindowTest` prueba la regla sin modelo. En 8 GB, el Gemma 26B real coge 32.768. Sin probar: el Qwen 3.6. Con la ventana mayor se ancla hasta 0,8 GB más de RAM en la reserva.
  - **Inkling 2 en 8 GB** (2026-12-30, después de la 2026.12.29, que se queda en 2.048 tokens): su plan daba por no válida
    toda ventana con menos de 32 huecos, y con 8.192 hay 29. Ahora basta con que cargue y decide la regla común: 32.768, con 22.
    En la RTX 5070 Laptop genera a 12,3-14,6 tok/s (con 8.192, 13,9-16,7) y lee igual de rápido; 18.102 tokens de prompt, 90 s,
    y encuentra la clave del principio. Con foto también va.
- **Qwen 3.5 9B para 6 GB** (2026-12-09): `qwen3.5-9b-hq31-vision.v10.hnf` en `hex-community/qwen3.5-9b-vision`,
  convertido con `--escalones todo=hq44,mlp=hq31_g16` e importancia (el conversor admite `hq31_g16` con
  importancia y el grupo `mlp_down` desde la rama `qwen-hq31`). 5,64 GB con visión, 4,9 GB de VRAM con 8k.
  Pierde 4,7 puntos de acierto frente al HQ44 (88,9/88,7 %; `docs/HNFV10.md` §17 del conversor). Lo
  carga el motor 2026.12.08.1 en adelante (comprobado con el de 2026.12.09: mismos tokens). En Turing va
  más lento que el HQ44 (72 frente a 84 tok/s en la 2080 Ti); en Ada, más rápido (88 frente a 81).
- **Reserva con intercambio antes de calcular** (2026-12-07, `expert_cache_policy.cpp`,
  `fetch_reserve`): si caben en VRAM menos de cinco sextos de los expertos (la mitad hasta
  el 2026-12-15; el MiniCPM5 gana con 90-130 de 160 huecos y pierde con 142), la reserva usa
  el enganche del mapeo y sube los que faltan antes de cada capa, en vez de leerlos
  del host con el kernel y cambiarlos después (tres cruces del PCIe por fallo). Gemma
  26B en la 5070 Laptop (21 de 128 huecos): 10-12 a 17-21 tok/s, texto idéntico; el
  decode pierde el CUDA Graph. `HELIOS_RESERVA_PREVIA=1` / `HELIOS_RESERVA_DIRECTA=1`
  lo fuerzan; `RuntimeReservaTest` compara los dos textos. Sin medir en el sobremesa
  ni en Linux.
- **Expertos en la CPU** (2026-12-17, en pruebas, apagado): con `HELIOS_EXPERTOS_CPU=auto`, si la
  regla de `host_ram.hpp` lo ve bien (o con `1`, siempre que se pueda), en decode los expertos que no están en VRAM los calcula la CPU
  leyéndolos del fichero mapeado, a la vez que la tarjeta hace los suyos. `kernels/moe/moe_host.cu`
  parte la capa tras el router, `src/experts/moe_cpu.cpp` es el producto AVX2 (hq44 y hq52; nvfp4 y mxfp8 en
  `moe_cpu_fp4.cpp`; se mira la CPU al ejecutar), `src/core/cpu_pool.cpp` los hilos y `src/experts/expert_cache_cpu.cpp` la política: un fallo no
  sube nada, y tras cada token suben los pocos que se usan bastante más que el menos usado de su
  capa (cuenta con olvido; `HELIOS_EXPERTOS_CPU_SUBIDAS`, 16 como mucho por token).
  `HELIOS_EXPERTOS_CPU_HILOS` cambia los hilos (uno por núcleo rápido, hasta 8). En la 5070 Laptop,
  en caliente, el Gemma 26B de 16-19 a 37-52 tok/s, el Qwen4 35B de 19-29 a 34-51 y el Inkling de 10 a 20.
  Pide que los expertos quepan en la RAM libre: con 6 GB de menos el Qwen4 bajó a 10-38, porque la
  CPU espera al disco. Por eso la regla solo la usa si los expertos que no están en VRAM entran en
  la RAM disponible (18,4 GB en el Qwen4), y no toca los modelos que van completos con la mitad de los
  expertos en VRAM (MiniCPM5). Decide al cargar; si la RAM se llena después, no cambia. El prefill va
  como antes, por el anillo. El redondeo depende de dónde se calcule cada experto, así que a
  temperatura 0 el texto puede variar entre repeticiones. `MoeCpuTest` lo compara con la GPU.
  Falta: medir la calidad contra la referencia, la 2080 Ti, contexto largo, los modos completa y
  reserva, y hq31 (MiniCPM5 hq31e).
  **`auto` mira además si compensa** (2026-12-20; `src/experts/expert_cpu_rule.*`):
  - al cargar mide el enlace (una copia de 64 MiB a la tarjeta) y la CPU (24 expertos hq44 con sus hilos), y
    estima los megas de expertos por token que faltan en VRAM según cuántos caben. Usa la CPU solo si
    calcularlos sale un 15 % más barato que subirlos; el registro dice las cifras y la decisión. `1` la sigue
    forzando;
  - sale de cuatro casos medidos en la 4070 Ti (PCIe 3.0, 12,2 GiB/s) con el Ryzen 7 5700X (36 GiB/s), ocho
    preguntas, y simulando 8 GB con `HELIOS_VRAM_RESERVA_MB=5000`: Gemma 26B con 25 de 128 huecos, de 40 a
    55 tok/s con la CPU; Qwen4 hq3 con 49 de 256, de 43 a 54; Qwen4 hq4 con 89, empate (+5 %); Qwen4 hq3 con
    104, pierde un 5 %. La regla elige la CPU en los dos primeros y no en los otros dos, ni en el Gemma 26B
    con 58 de 128 (ese no se midió con la CPU);
  - por qué Gemma 26B va peor que el Qwen4 con poca VRAM: falla las mismas veces, pero su experto ocupa el
    doble (3,6 frente a 1,7-1,9 MiB) y por el enlace pasa el doble. Con 12 GB va más rápido que el Qwen4;
  - `HostRamTest` lleva los casos, y que no se dé por buena con una CPU lenta ni sin medida. Sin probar en
    el portátil, la 2080 Ti, Linux ni con expertos NVFP4 (la CPU se mide siempre en hq44). Con la CPU el
    prompt corto tarda el doble (1,0 frente a 0,55 s en el Gemma) y el primer turno lee del disco.
- **Perfil de expertos y precarga** (2026-12-18, en `main` desde el 2026-12-19;
  `src/experts/expert_cache_profile.cpp`):
  - Perfil: `HELIOS_PERFIL_EXPERTOS_GUARDAR=<fichero>` cuenta en decode los usos de cada experto y los
    guarda al cerrar; `HELIOS_PERFIL_EXPERTOS=<fichero>` llena la VRAM al cargar con los más usados de
    cada capa (sin perfil, eran los primeros) y siembra la cuenta de la CPU.
  - Precarga: en mapeo, un hilo trae a la caché de disco los que no están en VRAM, sin pasar de la RAM
    disponible menos el margen. `HELIOS_EXPERTOS_PRECARGA=0` la apaga.
  - Medido en la 2080 Ti con el Gemma 26B y la CPU (8 preguntas): en frío, de 55,0 a 59,4 tok/s, y la
    primera pregunta de 32 a 50. Las cuatro últimas no cambian (68). La copia completa sigue en 66, por
    delante.
  - Con el Qwen4 35B, lo que gane la CPU depende de lo que haya en la caché de disco. Con otro modelo
    cacheado, el sistema echaba las páginas del Qwen4 y la CPU bajaba a 14-22 tok/s.
  - Llenar primero con los de siempre y cambiarlos después sale peor: lo cambiado sale de la caché de
    disco (los expertos se leen con `POSIX_FADV_DONTNEED`).
  - `RuntimeMiniCPM5Test` carga un perfil en completa, reserva y mapeo y exige el mismo texto.
- **Intercambio sin parar la GPU** (2026-12-19, en `main`): con reserva o copia
  completa e intercambio antes de calcular (`fetch_reserve`, `fetch_complete`):
  - el experto que sale baja a la reserva por un stream propio y se queda legible en su hueco hasta que acaba
    (`settle_downs`); cada capa deja dos huecos libres en vez de uno. `HELIOS_RESERVA_BAJADA=0` vuelve a lo de antes;
  - la subida va por otro stream y la capa de expertos se hace en dos pasadas (`kernels/moe/moe_split.cu`): primero los
    puestos que ya estaban en VRAM y, tras esperar en la GPU al evento de la subida (`MoeFetchResult`), los demás.
    La suma ponderada va en el orden original de los puestos: el resultado es el mismo bit a bit.
    `HELIOS_RESERVA_SOLAPE=0` lo apaga;
  - el enganche (`MoeFetchHook`) recibe ahora un `MoeFetchResult*` donde dice qué puestos siguen subiendo.
  - Medido en la 2080 Ti (P2, ~1.930 MHz, ventana 4096, 8 preguntas de 200 tokens, mismo texto): Qwen4 35B en
    reserva de 46,7 a 60-62 tok/s; Gemma 26B en reserva de 46,9 a 61,7 y con la copia completa de 63,0 a 67,5.
    Perfil del Qwen4 antes: un tercio de cada token eran copias síncronas por PCIe (subir y bajar ~28 expertos).
  - Probado y descartado: subir solo los expertos muy usados y leer el resto de la RAM en el kernel. Falla el
    doble (un experto recién usado suele volver enseguida) y queda igual.
  - Pruebas: `Gemma4MoeTest` compara las dos pasadas con la pasada única en cinco repartos, con la subida
    retrasada a propósito (sin la espera al evento falla); `RuntimeReservaTest` exige con el Gemma 26B el mismo
    texto intercambiando antes y después.
- **Prefill corto con los expertos de RAM en la CPU** (2026-12-19, en `main` desde el 2026-12-20, **apagado por
  defecto**; `HELIOS_PREFILL_CPU=1` lo enciende):
  - en un prompt corto casi todos los expertos de cada capa salen elegidos y la GPU leía los que no están en VRAM
    por PCIe dentro del GEMV: ~0,6 de los ~1,1 s que tardaba un mensaje de 40 tokens con el Qwen4 en la 2080 Ti;
  - ahora `run_moe_experts_reference` deja esos expertos a la CPU (`kernels/moe/moe_prefill_host.*`), lanza los demás en la
    GPU sin esperar y al final suma lo de la CPU. La CPU lee cada experto una vez para todos sus tokens
    (`moe_cpu::run_batch`, `src/experts/moe_cpu_batch.cpp`; dónde está cada experto lo sabe `src/experts/expert_cache_prefill.cpp`);
  - el formato va por capa: el Gemma 26B «d52» mezcla `down` en HQ52 y en HQ44, y tomar el de la primera capa para todas
    daba NaN y lecturas fuera de sitio. Si el tamaño de los expertos no cuadra con su formato, se para con un error;
  - medido en la 2080 Ti (8 preguntas, 38-52 tokens): Qwen4 35B de 1,10 a 0,61 s; Gemma 26B de 0,42 a 0,27 s en
    copia completa y en reserva; el decode no cambia;
  - hasta dónde: cada capa usa la CPU mientras a cada experto le toquen de media menos de `MOE_GEMM_MIN_ROWS` (9)
    tokens, L·K/E. Es el límite en que la GPU pasa del GEMV por token a descomprimir y GEMM, y desde ahí cada token
    más le cuesta muy poco. Medido por longitud en la 2080 Ti: la CPU deja de ganar a ~305 tokens con el Qwen4 (256
    expertos, ~9,5 por experto) y a ~140 con el Gemma 26B (128, ~8,8); un tope fijo de 256 hacía perder al Gemma entre
    140 y 256 (a ~290 tokens, 1,38 frente a 0,77 s). `HELIOS_PREFILL_CPU_MAX=N` fija en su lugar un tope en tokens;
  - los expertos de la CPU redondean distinto (3-5e-4 por capa frente a la GPU): el texto a temperatura 0 puede
    cambiar (con el Qwen4, 2 de 8 respuestas en una tirada, ninguna en otra). Por eso va apagado hasta decidirlo;
  - pruebas: `MoeCpuTest` compara `run_batch` con el `Runner` de un token (iguales bit a bit). El sintético del
    MiniCPM5 no lo prueba (sus expertos no van en HQ44/HQ52).
- **Prefill: los expertos de RAM pasan por un búfer de VRAM** (2026-12-20, sobre `main` el 2026-12-25; `HELIOS_PREFILL_SUBIDA=0` lo
  apaga):
  - con el Qwen4 35B en la 4070 Ti (Windows, 89 de 256 huecos) el prefill tenía la tarjeta a 50 W de 285: en cada
    tanda `run_moe_experts_reference` leía desde el kernel los expertos que no están en VRAM, y un kernel que lee RAM
    anclada cruza el PCIe a unos 4 GB/s (0,50 ms por experto de 1,9 MB en el decode con `HELIOS_RESERVA_DIRECTA=1`);
  - ahora suben con `cudaMemcpyAsync` por otro stream a un búfer de 16 sitios (`kernels/moe/moe_prefill_stage.*`, unos
    30 MiB) mientras la tarjeta calcula los anteriores; cada sitio se reutiliza cuando su ocupante ha acabado (dos
    eventos por sitio). Si el búfer no cabe, se lee de la RAM como antes;
  - la caché lo registra por capa solo si la copia de RAM es memoria anclada: reserva, anillo del mapeo o copia
    completa (`cudaHostGetFlags`). Con el fichero mapeado (Linux, HMM) no cambia nada;
  - medido en esa 4070 Ti (placa B450, PCIe 3.0), mismo binario con y sin: 4.239 tokens de 10,3 a 6,5 s en reserva y
    de 18,8 a 14,4 s en mapeo; un mensaje de 38 tokens de 1,2 a 0,88 s. Mismo texto con y sin, y que la release
    2026.12.15.1. El decode no pasa por aquí;
  - en la RTX 5070 Laptop (Windows, PCIe 5.0 x8, Qwen4 hq3 con mezcladores HQ8, dos rondas), en segundos y con el mismo
    texto. Reserva, ventana 4096: 2.954 tokens de 9,7 y 9,1 a 3,9 y 3,9; 988, de 5,4 y 5,2 a 2,3 y 1,8. Disco con 10 GB,
    ventana 8192: 3.968 tokens de 15,5 y 13,3 a 12,3 y 8,3; 988, de 6,9 y 6,5 a 4,5 y 3,9. MiniCPM5 hq44 en copia
    completa (una ronda): 3.651 de 3,8 a 2,3;
  - en modo disco vale igual: `fetch_disk` trae toda la capa a la RAM antes de calcular y sus sitios no cambian hasta
    que la capa acaba;
  - lo que queda es ancho de banda: cada tanda de 1.024 tokens vuelve a subir los 167 expertos que faltan por capa
    (13 GB por tanda, a ~12 GB/s de PCIe 3.0). Bajarlo pide tandas más largas (más VRAM de trabajo, menos huecos);
  - pruebas: `Gemma4MoeTest` compara el búfer, bit a bit, con todos en VRAM y con leer de la RAM (32 expertos por 16
    sitios). Sin probar: Linux, dos GPUs de verdad, Inkling 2 (NVFP4) y junto a `HELIOS_PREFILL_CPU=1`.
- **Lo que describe al modelo va en el HNF** (decidido el 2026-12-04): el motor lo
  lee y lo cuenta, no lo lleva escrito. Aplicado a los modelos ChatML el 2026-12-05:
  el conversor (Hector-convert-v10) guarda las marcas del chat como propiedades `chat_*`
  (turno, pensamiento, cómo empieza la respuesta con y sin presupuesto, y el `system`
  de esfuerzo del Qwen4; tabla en `docs/HNFV10.md` del conversor) tras comprobar que
  la plantilla las escribe, y `encode` las lee, con las de la familia Qwen3.5 si el
  HNF no las trae (el 3.6 y los demás ya convertidos siguen igual). Desde el
  2026-12-07 Gemma lee las mismas propiedades, sin respaldo: un Gemma sin
  `chat_turn_open`, `chat_turn_close` y `chat_assistant_role` no carga (los Gemma
  anteriores se reconvierten), y hay tres más: `chat_assistant_role` (`assistant`/`model`),
  `chat_image` y `chat_audio` (lo que el prompt lleva en el sitio de cada adjunto; sin
  ellas el turno sin preformatear de Qwen con imagen fallaba). `ready.chat` las anuncia.
  Pendiente en el conversor: que Gemma las escriba y que todas escriban las tres nuevas.
  Sigue escrito con `is_gemma4` el formateador propio de Gemma (el `system` solo al
  principio) y el token final de reserva. El conversor nunca se ha compilado en Windows.
- **Qwen4 MoE, en curso** (empezado el 2026-12-05). El plan va en cinco pasos:
  sintético, conversión del grande con la tabla mapeada, plantilla contra
  `encoding_qwen4.py`, QSA y banco contra el 3.6. Hecho el primero:
  - lo propio del modelo está en `src/graph/graph_qwen4.cpp` y `kernels/models/hyper_conn.cu`;
    el estado de la PLE va en `LinearState`;
  - el conversor es `../Hector-convert-v10` (andres-agv, historial nuevo desde el
    2026-12-05; el viejo `helios_convert_v10` de andresgv-beep ya no se trabaja);
  - `tools/qwen4/qwen4_sintetico.py` y `qwen4_ref.py` usan transformers main en el
    entorno `~/.local/share/hector-ref` del equipo Linux.
  Comprobado contra la referencia capa a capa, en prefill y token a token, y con
  turnos y rebobinado por `helios_runtime`.
  Paso 2 hecho (2026-12-05): el checkpoint está en `Nuevo vol/Qwen4-35B-A3B` y el
  HNF en `../helios_convert_v10/output/qwen4-35b-a3b-sh8-iq4nl-vision.v10.hnf`
  (`--escalones todo=hq8,head=hq44,experts=hq44,ple=iq4nl --vision`, 34,7 GB, 33 min).
  - La tabla de n-gramas se llama `ple.ngram_table`, va en `iq4nl_b32` o `q8_b32`
    (formatos de bloques de 32, como los GGUF) y el cargador la mapea del fichero.
    `kernels::PleStaging` espera a los ids, pide sus filas al sistema de golpe, las copia con la
    CPU a un búfer anclado pequeño y el kernel lee de ahí (2026-12-05). Ese paso sincroniza: el
    decode va en CUDA Graph por tramos, entre las esperas a la CPU. `HELIOS_PLE_TABLA=anclada`
    la ancla entera donde no hay HMM; `=gpu` hace que con HMM (Linux) la lea el kernel del mapeo.
    **Desde el 2026-12-20 la CPU es lo de siempre también en Linux** (rama `ple-tabla-cpu`): con
    HMM cada fila que no está en la caché de disco era un fallo de página que traía mucho más de
    lo que pide. Qwen4 hq3 en 4070 Ti + 2080 Ti (232 de 256 huecos, 30 GB de RAM, motor
    2026.12.20.2, 8 preguntas nuevas de 200 tokens por tanda): leyendo la GPU, 41-54 tok/s y
    107-176 MB del disco por turno; la CPU, 87-96 tok/s y 8-11 MB. Repitiendo las mismas
    preguntas, ~99 los dos. En Windows no cambia nada: allí ya iba así.
  - La referencia del grande es `tools/qwen4/qwen4_ref_grande.py` (una capa cada vez,
    filas de la tabla sueltas). `qwen35_dump` lo carga con
    `HELIOS_EXPERTOS_GESTIONADOS=1`; con `QWEN35_FORZAR=<volcado>` da el error de
    cada capa con la entrada de la referencia.
  - Medido con 12 tokens: la parte nueva (atención, DeltaNet, mezcladores, PLE) se
    aparta 0,04-0,12 % por capa con los pesos densos en FP16; la capa entera, 0,5-3 %
    (los expertos en hq44), como el 3.6. Pero el Qwen4 acumula más: 13 % en los
    logits frente al 6 % del 3.6 con los mismos escalones, y no baja con lo denso en
    FP16. Es sensibilidad a los expertos de 4 bits, no un fallo; la tabla en iq4nl
    pone un 6 % propio en la capa 1. Se mide en el paso 5.
  - El tokenizer y la plantilla Jinja vienen en `tokenizer-compat/` (la referencia es
    `encoding_qwen4.py`); el conversor los toma de ahí. La plantilla abre el turno del
    asistente con `<think>` y, sin razonar, `</think>` pegado, sin saltos de línea.
  Paso 3 (plantilla): `tools/qwen4/qwen4_plantilla.py` compara la plantilla Jinja del HNF
  con `encoding_qwen4.py`. Mismos tokens en 11 de 13 casos (niveles de esfuerzo,
  razonamiento conservado o quitado, herramientas con resultados reordenados), con el
  tokenizer de Hugging Face y con el del HNF. Los otros dos: marcas especiales escritas
  por el usuario, que la referencia tokeniza como datos y un prompt preformateado como
  tokens (pasa igual con el 3.6). El formato propio del motor (`encode`, sin
  `preformatted`) aún escribe el del 3.6 y no sirve para el Qwen4: le falta el sistema
  «Reasoning effort is set to …» y pone `<think>\n\n</think>\n\n` en vez de
  `<think></think>`. Hex-core tiene que pasar `reasoning_effort` (off, low, high,
  xhigh) a la plantilla del Qwen4 en vez de `enable_thinking`.
  Visión y modelo repartido en dos GPUs: el reparto funciona (35B en 2080 Ti + 4070 Ti,
  214 de 256 expertos por capa en VRAM); la visión está escrita pero sin probar.
  Probado el 2026-12-10 con el HNF publicado (`hex-community/qwen4-35b-a3b-vision`,
  `qwen4-35b-a3b-hq4-vision.v10.hnf`, 36 GB) y `main` en `3d24424`, `--ctx auto`, decode de 256:
  - 4070 Ti sola: reserva (13,8 GB anclados, 91 de 256 huecos), 62 tok/s en caliente. Los primeros turnos
    tras cargar leen la tabla de n-gramas y los expertos del disco: 25 s de prefill para 614 tokens y
    20 tok/s, hasta que están en la caché de disco;
  - 4070 Ti + 2080 Ti: 209 de 256 huecos, 4,8 GB anclados, 65-81 tok/s, el mismo texto que en una;
  - visión, repartido en las dos: lee bien una pizarra con tres productos y sus precios.
  Decode perfilado (nsys, las dos GPUs, unos 12 ms por token): el enrutador softmax lo hacía un solo hilo
  (25,8 µs por capa, 1 ms por token) y la suma del experto compartido leía de uno en uno (8,9 µs por
  capa). Ahora un warp por token (`launch_moe_route_softmax`, `kernels/moe/moe_route.cu`, hasta 256 expertos)
  y vectorizada (`kernels/moe/moe_shared.cu`): de 81 a 90 tok/s en las dos GPUs; el Qwen 3.6 35B en la 4070 Ti
  sola, de 71-80 a 75-85. Comunes al Gemma 26B (enrutador). Pruebas en `Gemma4MoeTest`. Lo que queda: los
  81 mezcladores de las hyper-connections (~2,7 ms por token) leen 650 MB de pesos FP16 por token
  (`down` y `up` de 256×8192); cuBLAS ya va al 67-72 %, así que lo grande sería guardarlos en HQ8 (pide
  reconvertir). La tabla de n-gramas cuesta ~0,55 ms por token, igual leyéndola la GPU o la CPU.
  **GEMV FP16 propio (2026-12-14)**: en la 2080 Ti sola cuBLAS hacía los mezcladores a 100-170 GB/s
  (`down` 40,8 µs con 64 bloques de 32 hilos, `up` 25,2, `inject` ~5): 6,5 ms de ~28 por token.
  `launch_matmul_fp16` va ahora, con hasta 4 filas, por `kernels/matmul/gemv_fp16.cu`: cargas de `half2`,
  y las filas largas partidas en trozos de K cuyo último bloque suma los parciales en orden (determinista;
  contadores en memoria `__device__` que vuelven a cero, así que vale en CUDA Graph). 4 ms por token;
  decode del Qwen4 de 32,5 a 35,5 tok/s alternando con `HELIOS_GEMV_FP16_CUBLAS=1`, misma fidelidad
  (KL 0,0630 frente a 0,0618 por `forward_one`, McNemar p = 0,56). Sin medir en Ada/Blackwell, donde
  cuBLAS ya iba mejor. Ojo en esa 2080 Ti: las cargas de 16 bytes leen a la mitad que las de 4
  (~225 frente a ~460 GB/s en trozos contiguos; escribir da 536) y más cargas en vuelo por hilo la
  empeoran; no se sabe si es de Turing o de esa tarjeta, y los GEMV HQ también cargan de 16 en 16.
  `KernelTest` lo compara con la CPU y con cuBLAS.
  Las proyecciones de los mezcladores van sin fusionar (siete operaciones por
  mezclador); fusionarlas es trabajo de velocidad pendiente, no de corrección.
  **QSA hecho (2026-12-13)**: el indexador de cada capa de atención (`attn.indexer.*`, ya en el HNF
  publicado) puntúa los grupos de 4 tokens y cada consulta mira los 512 mejores más su grupo sin
  completar, como `Qwen4MoeTextQSAIndexer`. `kernels/attention/qsa.cu` (ops `qsa_index`, `qsa_compress`,
  `qsa_select`: puntuar con un warp por grupo y elegir el umbral por radix sobre los bits), el estado
  por sesión en `src/inference/qsa_state.hpp` (clave de cada token y de cada grupo, posiciones en tres ejes,
  máscara y lista; va por posición, así que rebobinar es mover la posición). El prefill por GEMM lee la
  máscara y el flash decode la lista de elegidos (con QSA el decode va siempre por flash y el prefill
  siempre por GEMM).
  `HELIOS_QSA=no` lo apaga. Medido:
  - sintético con `--presupuesto 64` (`~/Documentos/ref_qwen4/`): decode y prefill al 0,1 % de
    transformers con QSA, el mismo ruido que sin QSA frente a la atención completa; sin QSA se aparta un
    4 %. `Qwen4QsaTest` (`HELIOS_TEST_QWEN4_QSA_HNF`) mira rebobinar tras un turno largo, CUDA Graph y
    que el QSA cambie el texto;
  - el 35B, 4.096 tokens de texto forzado (los dos corpus y `RUNTIME_PROTOCOL.md`), puestos 2.052-4.095,
    contra `qwen4_ref_grande.py` en FP32 (CPU, ~6 min) y el motor por la sesión (`argmax_sesion` con
    `ARGMAX_LOGITS`): la referencia sin QSA frente a con QSA, KL 0,0163 y 95,2 % el mismo token; el motor
    frente a la referencia con QSA, KL 0,0402/92,3 % con QSA y 0,0429/92,1 % sin él (McNemar p = 0,76:
    a 4k manda la cuantización). Con 30k no se puede medir: la referencia sin QSA no cabe en RAM;
  - velocidad en la 2080 Ti (79 de 256 huecos, prompt de 9.896 tokens): igual con y sin QSA
    (prefill 310-367 s, decode 12-15 tok/s, mismo texto). Ese prefill de 6 minutos es del modelo en una
    tarjeta de 11 GB (cada tanda lee casi todos los expertos de la RAM), no del QSA.
  **Decode con contexto largo (2026-12-21)**: el flash decode leía todo el KV en cada token y ponía a
  −∞ lo no elegido, así que el QSA no ahorraba nada y el decode caía con el contexto. Ahora
  `qsa_select` deja en el decode la lista de grupos elegidos en orden (`qsa_list`, [G, n, grupos…]) y el
  flash decode solo recorre esas claves y las del grupo sin completar (`FdKeys` en
  `attention_flash_decode.cu`). La elección iba en un bloque de 256 hilos con bisección de 31 pasadas y
  pesaba ~1 ms por token a 58k: ahora 1.024 hilos, umbral por radix (4 pasadas de 8 bits, histograma por
  warp) y cada warp con su tramo de la máscara; misma elección, de 2,5 a 3 veces más rápida que la
  bisección con la misma estructura. Medido con el hq3 en 4070 Ti + 2080 Ti, `--ctx 102400`, una
  conversación que crece de 12k en 12k con el texto del repositorio, 256 tokens de decode:
  | Contexto | 12k | 25k | 37k | 48k | 59k | 69k | 79k | 91k |
  |---|---|---|---|---|---|---|---|---|
  | Antes | 71 | 72 | 66 | 61 | 56 | 51 | 47 | 43 |
  | Ahora | 83 | 87 | 88 | 88 | 87 | 88 | 87 | 87 |

  Fidelidad, contra `grande-qsa` (FP32, 4.096 tokens, puestos 2.052-4.095) por `argmax_sesion`: KL
  0,0494/0,0485 y 92,0 % el mismo token antes y ahora (McNemar p = 1). Cambia el orden de las sumas: entre
  los dos motores, KL 0,0090 a 4k y 0,0095 a 13k (no crece con el contexto), y el texto a temperatura 0
  cambia desde unas decenas de tokens. Con el sintético, 239 (antes) y 238 (ahora) de 240 tokens como
  transformers.
  `QsaKernelTest` (sin modelo) compara la elección con la de la CPU (con empates) y el decode con la
  lista contra FP64; `test_qsa_kernels bench` mide la elección. Sin medir en una GPU sola ni en Windows.
  Ojo al comparar: `build-main` y `build-qsa` compilan el mismo árbol, así que un «antes» de verdad sale
  de otra copia (`git worktree`).
  Ojo con la referencia: `--presupuesto` muy grande agota la RAM (transformers rellena los índices
  hasta él); para la atención completa, la longitud de la secuencia. Y Hex prestando el motor a otro
  equipo carga un modelo sin avisar: quitarlo antes de medir.
  **Capa MTP: en la rama `qwen4-mtp`, sin fusionar** (2026-12-14, en el motor y en el conversor).
  - Qué hay: el conversor la guarda con `--mtp`, el motor la corre y propone tras cada token
    (`argmax_sesion` con `ARGMAX_MTP`), y `tools/qwen4/qwen4_mtp_ref.py` la monta como vLLM.
  - Aciertos: en el motor, 90 % en código, 81 % en una explicación y 54 % en un cuento, como la
    referencia FP32.
  - Por qué no se fusiona: en la 2080 Ti verificar dos tokens costaba 97 ms frente a 28 de uno, y la
    especulación habría ido a la mitad. Con solo un tercio de los expertos en VRAM, verificar pide casi el
    doble desde la RAM; subirlos antes fue a peor (125 ms).
  - Decidido con el usuario no incorporarla y guardarla aparte, por si vale en modelos que caben enteros
    (Qwen3.5 9B, MiniCPM5 y Qwen 3.6 también traen MTP) o con 24 GB.
  - Estudio y medidas: `informes/ESTUDIO_MTP_QWEN4_2026-12-14.md` (no se publica).
- **Los formatos se llaman sin K** (2026-12-06): `hq44`, `hq52`, `hq8`, `hq31`…, en el motor,
  el conversor y las docs. La K venía de v9.1, imitaba a las K-quants de llama.cpp y solo
  decía «superbloque de 256». Los HNF de antes la llevan escrita en cada tensor
  (`hq44k_g16`, `hq52k`, `hq8k`); `DTypeRegistry::canonical_name` los traduce al leer
  (`hnf10.cpp` y el lector v9) y el conversor hace lo mismo con `canonical_dtype` donde
  interpreta un dtype, sin tocar lo leído (la identidad del fichero se calcula con lo
  escrito). Comprobado: mismo HNF sintético del Qwen4 convertido con los dos nombres, tensores
  idénticos y mismos volcados en el motor. Orden al publicar: primero el motor (Hex-core lo
  actualiza desde GitHub) y después los modelos convertidos con los nombres nuevos.
- **`hq31_g16`** (2026-12-08, para el DiT de Qwen-Image-2512): el HQ31 con grupos de 16,
  120 B por 256 pesos (3,75 bits). Misma fórmula y mismos códigos de 3 bits; la cabecera
  baja a 24 B (16 escalas y 16 mínimos de 4 bits). `kernels/matmul/matmul_hq31.cu` es una plantilla
  por tamaño de grupo para los dos: GEMV por debajo de 9 filas y, desde ahí, descuantizar a
  FP16 + cuBLAS (el HQ31 de grupos de 8 también lo gana). `test_hq31_g16` los compara con un
  decodificador en CPU escrito desde la descripción del formato.
- **Qwen-Image-2512 con Lightning** (2026-12-08, rama `formato-hq31-g16`): genera de principio a
  fin. HNF del conversor (`hnf10 convert --lora ... --pasos 8`, su docs/HNFV10.md §22): LoRA
  fusionada, modulación en tablas por paso y bloques en `hq31_g16`. Su DiT no cabe en FP16: el
  residuo llega a 1e9 y q, k, v, o, `mlp_up` y `mlp_down` salen de la GEMM en FP32; v y la capa
  oculta de la MLP vuelven a FP16 bajadas con una potencia de 2 (`kernels/models/dit_f32.cu`). Sin la
  escala de la MLP, la indicación larga del retrato salía en negro (paso 6, bloque 33, corriente de
  texto). `QImage2512PipelineTest` (`HELIOS_TEST_QIMAGE2512_HNF`) lo vigila. Referencia:
  `tools/qimage/qimage2512_ref.py`, volcados en `~/Documentos/ref_qimage2512/` del equipo Linux;
  `dit_check.cu` de esa carpeta corre el DiT del motor con la entrada de la referencia. Con el DiT
  en HQ8 se aparta un 0,45 % en el primer paso; con `hq31_g16`, un 9-22 % (cuantización), y a ojo
  las imágenes salen bien. A 1024² en la 4070 Ti, 9,1 s el DiT. Sin probar en 8 GB ni en Windows.
- **Tres niveles: VRAM, RAM y disco** (2026-12-22, en `main`;
  `src/experts/expert_cache_disk.*`, `src/io/direct_file.*`): si la reserva no cabe en la RAM, el modo `disco` la usa entera como
  segunda caché y deja el resto en el fichero.
  - Es la reserva con menos sitios que expertos: el intercambio con la VRAM sigue siendo `fetch_reserve`, y
    `fetch_disk` trae antes los que faltan. Sale el que lleva más tiempo sin usarse de todas las capas con expertos de
    ese tamaño (el Qwen4 hq3 y el Gemma 26B llevan dos tamaños, cada uno con su RAM). El prefill también mueve la RAM; en
    las tandas largas sale antes lo de la capa que se acaba de calcular.
  - Lee sin caché de disco (`O_DIRECT`) con ocho hilos en trozos de 256 KiB: 1,5-2 GB/s de expertos sueltos en el NVMe
    del equipo Linux, 0,8 con un hilo.
  - Medido con el Qwen4 35B hq3 en la 4070 Ti (60 de 256 huecos, `HELIOS_VRAM_RESERVA_MB=5000`), 8 preguntas de 200
    tokens y la RAM del proceso limitada con un cgroup, caché de disco incluida. Con 6 GiB, 34,8 tok/s de media (el mapeo,
    2,3-3,9 en las tres que acabó); con 9 GiB, 44,9 (el mapeo, 3,5-5,5 en cuatro). Prompts de 38-52 tokens: 1-3 s frente a
    12-19.
  - Política, simulada sobre 1.616 tokens de ese modelo (`HELIOS_EXPERTOS_TRAZA=<fichero>` apunta lo que elige cada capa):
    las políticas por frecuencia no mejoran al más antiguo; una RAM común lee un 3-11 % menos que repartida por capas, y
    que el prefill la mueva, un 13-18 % menos en decode. Conociendo el futuro se leería la mitad.
  - El automático lo elige detrás de la reserva y delante del fichero. En Windows, si los
    expertos que no están en VRAM caben en la caché del sistema, se queda en el mapeo.
  - Con la VRAM entera y el modo automático, con 6 y 9 GiB: 4070 Ti (115 huecos) 56,1 y 68,6 tok/s; 2080 Ti (93) 38,9 y
    46,6. Las dos juntas (244 huecos) no usan el disco: la reserva son 0,9 GB y van a 92,6 con 4, 6 o 9 GiB. La reserva entera va igual que antes (63,7 tok/s en la 4070 Ti).
  - La RAM se llena en segundo plano al cargar (`start_disk_preload`: por uso si hay perfil; si no, los primeros de cada
    capa) y en decode el disco se lee desde `up_stream_` (`cudaLaunchHostFunc`) mientras la tarjeta calcula los expertos
    residentes; un fallo de lectura queda en `failed` y acaba en error. `HELIOS_EXPERTOS_PRECARGA=0` y
    `HELIOS_RESERVA_SOLAPE=0` los apagan. Medido con la VRAM entera y 15 s entre la carga y la primera pregunta (media de 8,
    tok/s: sin nada / leer solapado / más precarga / más perfil): 4070 Ti con 6 GiB 54,7/55,8/56,0/57,6 y con 9 GiB
    66,6/68,4/70,6/74,3; 2080 Ti con 9 GiB 46,2/46,5/47,2/49,0. Donde se nota es en la primera pregunta (4070 Ti, 9 GiB: 46, 47,
    61 y 77 tok/s; prefill 2,4, 2,4, 1,4 y 1,0 s). Preguntando nada más cargar, la precarga sin perfil estorba al primer
    prompt (2,8 en vez de 2,5 s).
  - **En Windows, nada mapeado ni abierto con caché sobre el HNF** (2026-12-22, medido en la RTX 5070 Laptop con un
    programa aparte): si lo hay, la lectura directa se queda en ~1 GB/s; sin eso, 4,3-4,5. Por eso allí, en este modo, la tabla de
    n-gramas se lee fila a fila con lectura directa y una caché propia (`src/io/file_rows.*`; `HELIOS_PLE_TABLA=directa|mapeada`
    lo fuerzan), y el cargador suelta el fichero (`HnfLoader::release_file`; `load_block` lo reabre mientras lee). La prueba
    mira en `/proc` que no quede otra cosa abierta. La precarga va por tandas de ocho expertos en trozos de 1 MiB y los hilos
    que leen no se atan a un núcleo. En Linux la tabla sigue mapeada: la directa va menos de un 1 % peor (4070 Ti con 6 GiB, 55,3
    frente a 55,8 tok/s); la prueba la fuerza. La precarga pasa de 1,4 a 1,9 GB/s.
  - **En Windows los pesos se cargan sin la caché del sistema** (`src/io/bulk_reader.*`, 2026-12-25; `HELIOS_CARGA_DIRECTA=0` lo apaga):
    ocho trozos de 1 MiB a la vez, para todos los modelos y para los expertos que lee `ExpertCache`. Con caché el SSD daba 1 GB/s y a
    veces 0,1; sin ella, hasta 6. `load_block` suelta el fichero en todos los modos y lo abre directo solo mientras lee. Si el disco
    no lo admite, o una lectura falla, sigue la de siempre. En Linux no cambia nada. Carga en la RTX 5070 Laptop, antes y después, con
    la misma respuesta: Qwen 3.5 9B 5,3 y 2,9 s; MiniCPM5 8,6 y 4,2; Qwen4 hq3-hq8 con reserva 28,2 y 12,2, disco 11,1 y 4,4,
    mapeo 9,6 y 5,5 (estas dos, una tirada). La primera imagen: FLUX.2 5,0 y 3,2 s;
    Qwen-Image-2512 14,0 y 9,4. Una de diez tiradas directas de Wan 2.2 leyó a ~0,7 GB/s, sin causa conocida.
  - En la RTX 5070 Laptop (Windows, 44 huecos, ventana 4096, Qwen4 hq3, seis preguntas y dos rondas, tok/s; RAM bloqueada por
    otro proceso, aunque en la fila de 6 GB casi todas las tiradas empezaron con unos 8): con 6 GB libres, mapeo 17,2 y 17,7 y disco 27,2 y
    30,0; con 10 GB, 17,4 y 18,5 y 28,9 y 31,2. El motor lee los expertos a 2,6-2,9 GB/s; con la tabla mapeada, a 0,9 y 18-20
    tok/s. Con imagen tampoco queda nada mapeado. Gemma 26B con 6 GB
    (una ronda): mapeo 13,4 y disco 19,4. Sin medir allí: un SSD más lento.
  - Frente a los expertos en la CPU (`HELIOS_EXPERTOS_CPU=1`, que lee del fichero mapeado y no se junta con este modo),
    Qwen4 hq3, media de 8. Con 9 GiB: 4070 Ti recortada (60 huecos) 45,0 en disco y 18,2 con la CPU; 2080 Ti, 47,2 y 25,5. Con
    6 GiB la CPU no acabó en 200 s. Con 22 GiB (reserva): 62,7 y 55,0; 2080 Ti, 54,5 y 51,7; quitando los primeros turnos, que
    en la CPU leen del disco, empatan. En la RTX 5070 Laptop, en cambio, el usuario midió 33-36 sin CPU y 50-51 con ella
    (48 con 4.530 tokens delante): juntar CPU y disco solo se puede valorar allí.
  - `RuntimeExpertosDiscoTest` exige el mismo texto que con la reserva, con la RAM mínima (MiniCPM5 sintético, también
    repartido). A mano, lo mismo con el Qwen4 35B (4 turnos, uno de 2.531 tokens) y el Gemma 26B.
  - Suite en Linux con los sintéticos de MiniCPM5, Inkling 2 y Qwen4 y el Gemma 26B: 79 pruebas, 59 pasan, 18 se saltan y
    2 fallan, ninguna por esto: `RuntimeMiniCPM5Test` (repartido en una GPU, otro texto; falla igual con el motor del
    2026-12-21) y `Gemma4VisionRunner26BTest` («cannot load visual block»; falla igual con `main` en `7246948`
    recién compilado, pero pasa con el binario de `build-qsa`). Sin mirar la causa.
- **Generación de imagen, en curso** (empezada el 2026-12-06): FLUX.2 [klein] 4B, Apache 2.0,
  elegido por el usuario para tarjetas de 8-12 GB; después, Qwen-Image-2512 (Apache) para las
  grandes. FLUX.3 klein tiene licencia «FLUX Kommunity» (no comercial, exige filtro de
  contenido): solo como opción aparte. Idea: Hex da a cualquier modelo de texto una herramienta
  `generate_image`; el modelo escribe la descripción y el motor genera con el modelo de imagen.
  Hecho: referencia (`tools/flux2/flux2_ref.py`, diffusers main en `~/.local/share/hector-ref`,
  con `--imagen` para editar a partir de fotos) y conversión (`src/flux2.rs` del conversor,
  componentes 5 difusión y 6 autoencoder, §18 de `docs/HNFV10.md`). En el motor, el codificador
  de texto (`src/diffusion/flux2/flux2_text_encoder.*`, bloques `BLOCK_DIFFUSION` y `BLOCK_AUTOENCODER` en el
  cargador): los rellenos solo ven el prompt real (`KVCacheParams::key_limit`,
  `launch_attention_prefill_limited_fp16`). `flux2_dump <hnf> <volcado de la referencia>` lo
  compara: 0,1-0,2 % en los reales y 0,2-0,95 % en el relleno; los rellenos son tan sensibles que
  transformers en fp16/bf16 se aparta un 10-34 % de su fp32, así que no es un fallo. El DiT
  (`src/diffusion/flux2/flux2_dit.*`, `kernels/models/flux2.cu`, prueba `Flux2KernelsTest`): `flux2_dump <hnf> <ref> dit`
  da 0,04-0,17 % por bloque y ~0,5 % en los latentes finales a 512². La atención es la flash de
  HD128 con un modo sin máscara (bloque bidireccional que cubre toda la secuencia), que también
  corre en Turing: allí el mma m16n8k16 se hace con dos m16n8k8 (`device_has_mma_turing`); el DiT
  la pide con `flash` en el comando aunque el motor tenga `attention.flash_prefill` apagado. VAE (`src/diffusion/flux2/flux2_vae.*`, `kernels/models/flux2_vae.cu`): activaciones FP32 en un arena (cada
  salida al extremo contrario de su entrada; una pasada en seco calcula el pico), GroupNorm dentro
  del im2col como afín por canal, columna FP16 con los pesos FP16 del HNF en las convoluciones con
  norma y TF32 en las demás, y el atajo 1×1 que reduce canales escrito encima de su entrada. Pico a
  1024²: 1,5 GB (antes 3 GB más 200 MB de copias FP32 de los pesos). 88 dB con la referencia (con
  SGEMM FP32 daba 116). `src/diffusion/flux2/flux2_pipeline.*` lo junta y `flux2_generate` genera de principio a
  fin (ids del tokenizer iguales a los de diffusers). Con HQ8 (7,6 GB, `--escalones todo=hq8`),
  a partir de la segunda imagen y sin recargar nada: 1024² en 2,6 s en la 4070 Ti (pasos del DiT
  0,52 s, VAE 0,45 s) y 3,9 s en la 2080 Ti; 512² en ~1 s. Si no cabe, el pipeline suelta primero
  los búferes del DiT, luego el codificador de texto y por último el DiT.
  Edición (`flux2_generate ... --ref foto`): la foto se prepara como en diffusers (a 1024² de área
  con Lanczos si pasa, `resize_rgb_lanczos`, compatible con Pillow: 75 dB; luego recorte al centro a
  múltiplos de 16 sin redimensionar, que es lo que hace el `_resize_and_crop` propio de
  Flux2ImageProcessor, no el genérico), pasa por el codificador del VAE (0,04 % con la referencia)
  y sus latentes van al DiT detrás de la imagen, con t = 10·(n + 1) en el RoPE. Con el E30 a
  1024×432 (`flux2_dump <hnf> <ref> dit|vae|ref`): 0,8 % en los latentes finales, 50 dB la imagen
  entera. Editar la foto original (1376×592 de salida, 3.182 tokens de referencia): 3,9 s en la
  4070 Ti y 6,1 s en la 2080 Ti, sin recargas.
  Variante pequeña para 8 GB: `--escalones todo=hq8,text=hq44,dit=hq44` (4,4 GB). A ojo, misma
  calidad que FP16 y HQ8 (la composición se mueve, como con cualquier cambio de pesos), y los
  pasos van más rápidos que en HQ8 (1,49 frente a 2,07 s a 1024²). Con 7,3 GB libres (lastre en la
  4070 Ti): 1024² en 2,1 s, o 3,4 s cuando recarga el codificador de texto (una imagen de cada dos);
  HQ8 recarga dos bloques por imagen (7,6 s). Los dos HNF, con ficha y licencia Apache, están en
  `hex-community/flux2-klein-4b` (subidos el 2026-12-06). `Flux2PipelineTest` (CTest,
  `HELIOS_TEST_FLUX2_HNF`) prueba la preparación de fotos, la ida y vuelta del VAE, texto a imagen
  (misma semilla, mismos bytes) y una edición a blanco y negro.
  **Windows, 8 GB de verdad (RTX 5070 Laptop, 2026-12-06)**: HQ44 a 1024² en 9,5 s (pasos 3,2 s,
  tres cargas), 2048² en 27 s, edición con fotos (JPEG, PNG con alfa, gris, CMYK, 4000×3000,
  panorámicas, tres referencias) bien. El fallo era la VRAM de **otros procesos**: en Windows
  `cudaMemGetInfo` (y el presupuesto de DXGI) solo ven el proceso propio, así que con 2,5-3 GB
  ocupados por otro programa el pipeline creía tener 7 GB, dejaba el codificador y el DiT juntos y
  WDDM ponía lo que no cabía en la RAM del sistema sin dar error: 150-280 s por imagen en vez de 10.
  Ahora la VRAM libre sale de `free_vram_bytes()` (`src/core/vram_budget.hpp`, común a FLUX y
  hex-image): lo menor entre lo que dice CUDA y «memoria dedicada de DXGI menos el uso de toda la
  tarjeta» (contador «GPU Adapter Memory»). Restar a CUDA solo lo de los demás no vale: CUDA unas
  veces sí ve a los demás procesos (un motor con los pesos fijos) y otras no (el lastre de prueba),
  y cuando los ve se contaban dos veces. Las piezas cuentan lo que ocupan al trabajar (`kEncoderExtra`,
  `kDitExtra`, medidos), `check_fits` se niega al empezar con un mensaje claro si ni cargando de una
  en una cabe, y `Flux2Image::spilled_bytes` dice si aun así algo cayó a la RAM
  (`flux2_generate` avisa). Con un modelo de texto parado en otro proceso, WDDM a veces lo aparta y
  FLUX va bien, y a veces no (con un proceso de prueba parado, no): no se cuenta con ello, Hex tiene
  que soltar el modelo de texto antes de generar. `HELIOS_FLUX_TRAZA=1` imprime la VRAM libre en
  cada fase (también en hex-image).
  **hex-image en 8 GB**: el codificador (4,7 GB al trabajar) va entero solo si cabe junto al DiT, y
  el DiT (4,3 GB) solo si cabe junto al VAE (3,1 GB a 1024²); si no, sus capas o bloques se cargan
  en RAM anclada (`HnfLoader::set_host_ram_filter`) y
  `HostWeightStreamer` (`src/hnf/host_weight_streamer.hpp`) los sube a dos ranuras de VRAM, la
  siguiente mientras la tarjeta calcula la actual. La copia por paso (~0,2 s en el PCIe del
  portátil) queda escondida tras el cálculo (1,2 s), así que es más rápido que turnarlas y
  recargarlas del disco: 1024² en 11 s por imagen tras la primera (antes 19), y con 3 GB ocupados
  por otro programa 15 s (antes 602). La imagen sale idéntica bit a bit. Una pieza que va así no se suelta para hacer
  sitio: apenas ocupa VRAM y recargarla del disco cuesta 4 s. El VAE, si entero no cabe, va por trozos solapados (`QImage21Vae::decode_tiled`, como
  `tiled_decode` de diffusers), los más grandes que quepan; solo se niega si ni el de 256 px cabe.
  Frente a la pasada entera: trozos de 768 px 52,7 dB, 512 px 42,8 dB, 256 px 36,2 dB, sin
  costuras visibles. Con 4 GB ocupados por otro programa, 1024² sale en 13 s (antes se negaba);
  con 3 GB, 14,5 s (antes 22, soltaba el codificador). Con 5 GB no cabe ni el DiT por bloques.
  FLUX.2 con 4 GB ocupados se sigue negando a 1024²: ahí lo que no cabe es su DiT (2,3 GB + 0,6 de
  trabajo), no el VAE. `HELIOS_QIMAGE_DIT_RAM=1` y
  `HELIOS_QIMAGE_ENCODER_RAM=1` fuerzan el modo por fases para probarlo con la tarjeta libre, y
  `HELIOS_QIMAGE_VAE_TILE=N` los trozos del VAE (N latentes de 16 px).
  Petición `image` en `helios_runtime` hecha (2026-12-06, la instancia de Windows). PNG comprimido
  con un deflate propio (`src/diffusion/png_write.cpp`, sin zlib): un 1024² fotográfico ocupa 1,4 MB (antes
  3,1), a un 2-5 % de zlib nivel 6; `PngWriteTest` lo lee con stb_image. Checkpoint en `~/Documentos/modelos/FLUX.2-klein-4B`; plan en
  `informes/PLAN_FLUX2_KLEIN_2026-12-06.md` (no se publica).
- **Qwen-Image-2.1-Turbo como «hex-image», en curso** (empezado el 2026-12-06). El modelo más capaz
  para el ecosistema, decidido con el usuario aunque su licencia es la Qwen Research License (solo
  investigación o evaluación, sin uso comercial).
  - **Al redistribuir:** licencia, aviso de cambios y el NOTICE que pide, y nunca «Qwen» como nombre
    principal (por eso «hex-image»). Hex no cobra; si algún día cobrara, este modelo no valdría.
  - **Checkpoint y referencia:**
    - checkpoint en `Nuevo vol/Qwen-Image-2.1-Turbo`;
    - referencia en `tools/qimage/qimage21_ref.py`: pesos bf16 y cálculo FP32 capa a capa con
      ganchos; pide torchvision en el entorno;
    - volcados en `~/Documentos/ref_qimage/`.
  - **Conversor (`src/qimage21.rs`, §19 de `docs/HNFV10.md`):**
    - el texto del Qwen3-VL (36 capas sin norma final), la torre de visión con nombres de Qwen3.5 y
      deepstack, el DiT y el VAE;
    - las plantillas del prompt van en crudo en propiedades.
  - **Motor:**
    - codificador: `src/diffusion/qimage/qimage21_text_encoder.*`;
    - DiT: `src/diffusion/qimage/qimage21_dit.*`;
    - VAE: `src/diffusion/qimage/qimage21_vae.*`;
    - pipeline: `src/diffusion/qimage/qimage21_pipeline.*`;
    - herramientas: `qimage21_generate` y `qimage21_dump` (modos texto/dit/vae).
  - **Medido a 512² contra la referencia, en HQ8:**
    - ids iguales;
    - codificador: 0,5 % tras la capa 0 y 3 % al final; crece por capas, es cuantización acumulada
      con el residuo en FP16;
    - DiT: 0,08-4 % por bloque y 2,4 % en los latentes finales;
    - VAE: 75 dB;
    - DiT y VAE juntos: 40,6 dB.

    Las piezas de FP16 (codificador 16,6 GB, DiT 14,2) no caben en 12 GB: se compara en HQ8.
  - **El DiT:**
    - el prefijo (el texto, con la modulación de t = 0) pasa una vez por los 32 bloques y guarda su
      K/V por bloque;
    - cada paso solo corre la imagen, con la atención flash sin máscara sobre [prefijo | imagen];
    - los sigmas son los 8 fijos del HNF: el programador del checkpoint no los desplaza.
  - **El VAE:**
    - es 2D: con un cuadro, las convoluciones temporales no corren y el DupUp se queda con la última
      copia temporal;
    - la norma RMS por píxel va dentro del im2col (`VaeConvNorm::pixel_scale`);
    - la atención del bloque medio (1152 canales) va en FP32 con cuBLAS;
    - arena con asignador de primer hueco y pasada en seco.
  - **Variantes:**

    | Variante | Escalones | Tamaño | 1024² en la 4070 Ti |
    |---|---|---|---|
    | HQ8 | `todo=hq8` | 17,5 GB | ~18 s: codificador y DiT se turnan |
    | HQ44 | `todo=hq8,text=hq44,dit=hq44` | 10,6 GB | ~7 s, pasos 5,3 s |

    A ojo, las dos dan la misma calidad. Por eso en `hex-community/hex-image` solo se publica la
    HQ44 (decidido con el usuario el 2026-12-06, para ahorrar espacio; la HQ8 se borró del repo).
  - **Edición (etapa B, hecha el mismo día):**
    - la torre es la de Qwen3.5 (`Qwen35VisionRunner`) con deepstack: tras las capas 8, 16 y 24,
      su fusionador (norma tras juntar 2×2) da una salida que el codificador suma a los puestos de
      la imagen tras sus capas 0, 1 y 2;
    - `Qwen35VisionConfig::read` lee también las claves de hex-image (el HNF ya publicado usa las
      suyas), con un tope de parches de 1,25 × (resolución / 16)² para no reducir lo que diffusers
      no reduce;
    - el RoPE 3D del codificador usa `axes3_limit`: en Qwen3-VL, las frecuencias desde 3 × la sección
      de alto (60 de 64) son del eje temporal; Qwen3.5 las repartía todas por turnos;
    - el DiT recibe el prefijo en tramos (`QImage21Segment`): texto causal y cada foto como bloque
      bidireccional, con atención tramo a tramo; cada puesto de la torre son 2×2 latentes;
    - el codificador del VAE suma el AvgDown3D, que promedia también el cuadro de ceros con que se
      rellena el tiempo;
    - las referencias van a la resolución de salida con su aspecto (`calculate_dimensions`, round de
      Python) con Lanczos, y la salida toma por defecto el tamaño de la última. Con otro tamaño de
      salida, el modelo recompone la escena: no es un fallo.
  - **Medido en la edición (E30 a 512, HQ8):**
    - ids iguales;
    - torre: 3 % en la salida y 0,4-1,5 % en el deepstack;
    - texto del codificador: 3 %;
    - codificador del VAE: 0,05 %;
    - DiT con la foto: 2 % en los latentes;
    - imagen: 37 dB.
  - **`QImage21PipelineTest`:** en CTest, con `HELIOS_TEST_QIMAGE21_HNF` apuntando a la HQ44; texto
    a imagen y una edición a blanco y negro. Con la HQ8, la edición a 1024² no cabe en 12 GB: el DiT
    (7,6 GB) más sus búferes con la foto (unos 5 GB, sobre todo la caché K/V del prefijo) dan un error
    de memoria limpio. Que funcione aunque no quepa es el reparto VRAM/RAM que lleva la sesión del
    portátil.
  - **Transparencia** (2026-12-06): el cuarto canal del VAE es alfa de verdad. Una foto opaca sale
    con el alfa entre 252 y 255 y el fondo de un recorte a 1 (diffusers igual); al sacar el alfa se
    redondean a 255 y a 0 (`kAlphaFull` 252, `kAlphaEmpty` 3), que es lo que espera quien recorta o
    mira si un píxel está vacío (lo vio la sesión de Windows). Pidiendo «transparent background»,
    recortes limpios.
    `QImage21Image::transparent` (más de un píxel de cada mil por debajo de 250) decide si se guarda
    RGBA. Referencias con alfa como en diffusers: Pillow redimensiona RGBA en premultiplicado (con
    la división truncada al volver), la torre ve la foto sobre blanco (BLEND de Pillow) y el VAE los
    cuatro canales; comprobado a 70-82 dB de Pillow. En `helios_runtime`: adjuntos `rgba8` (un modelo
    de texto los recibe sobre blanco, como `convert_to_rgb` de transformers; FLUX.2 tira el alfa, como
    su `convert("RGB")`), `alpha: true` en `image` y `transparent` en `image_result`;
    `RuntimeImageTest` lo prueba de punta a punta.
  - **Perfil del DiT a 1024²** (4070 Ti, HQ44, 0,68 s por paso): GEMM de cuBLAS 62 % a ~135 TFLOPS
    (85 % del pico FP16 con acumulación en FP16; `cublasHgemm` elige `h1688` para q/k/v/o y
    gate/up y `h16816` para down, y van igual de rápidas), atención flash 21 % (~62 TFLOPS, 77 % del
    pico con acumulación FP32), descuantizar HQ44 6 % (al límite del ancho de banda: los pesos FP16
    no caben residentes) y elemento a elemento 11 %. Sin huecos entre kernels. No hay arreglo
    barato: FP8 en Ada/Blackwell sería lo grande; fusionar elementales, un 5-10 %. No se ha hecho.
  - **Pendiente:** varias referencias, escrito pero sin probar.

  Plan en `informes/PLAN_QWEN_IMAGE21_2026-12-06.md` (no se publica).
- **Vídeo con Wan 2.2 I2V-A14B (foto + texto), en curso** (retomado el 2026-12-26 a petición del usuario; motor y conversor, en `main` desde ese
  día). Es lo que quería para Hex: dar una foto y decir qué pasa. Usa todo lo del T2V de abajo; lo propio:
  - Conversor: acepta `WanImageToVideoPipeline`, funde también las `.diff*` de las LoRA de I2V (1022 de lightx2v), incluye el
    codificador del VAE y escribe `dit_in_channels` 36 y `dit_out_channels` 16 (el motor sabe por ahí que es I2V). Con
    `transformer_2/PENDIENTE` espera antes de leer el segundo DiT, para convertir con poco disco. §27 de `docs/HNFV10.md`.
  - HNF en `~/Documentos/modelos/hnf/wan2.2-i2v-a14b-4steps.v10.hnf` del equipo Linux (27,3 GB, receta del T2V, importancia medida con cuatro
    fotos en `~/Documentos/ref_wan22_i2v/importancia`). Publicado el 2026-12-26 en `hex-community/wan2.2-i2v-a14b` (SHA-256 `9068ad55…`). Del checkpoint quedan las LoRA y `REVISION`.
  - Motor: `src/diffusion/wan22/wan22_photo.*`, `src/diffusion/wan22/wan22_vae_encode.cpp`, op `wan_put_columns`; `--foto` en `wan22_generate`; en `helios_runtime`,
    `attachment_ids` con una foto y `photo_required` en `ready`.
  - Contra diffusers (`wan22_ref.py --foto`, por partes con `--etapa high|low`; volcados en `~/Documentos/ref_wan22_i2v/ref_*`): codificador
    del VAE 0,03-0,05 %; DiT en FP16 0,07-0,08 % en los dos primeros bloques; con el HNF, velocidad forzada 3,3/1,5/2,0/1,7 % (ruinas, pequeño),
    3,6/2,0/2,5/2,5 % (chica) y 6,6/2,9/3,1/3,0 % (caballero).
  - A 480×832×81 en la 4070 Ti: foto 8,5 s, codificador 7, pasos 69, VAE y H.264 16, y ~30 de leer los DiT la primera vez. Mirados por cuadros:
    la chica conserva la cara; el caballero ataca, pero su espada pierde los dientes al moverse (en diffusers también).
  - A 1280×720×81: foto 20 s, pasos 265, VAE y H.264 37; pico de 7,2 GB contando el escritorio. El T2V publicado sigue pasando sus dos
    pruebas con estos cambios (`Wan22PipelineTest` y `RuntimeVideoTest`, a mano).
  - En el portátil de 8 GB (Windows, 2026-12-26): 480×832×81 en 4 min 11 s (sin la carga directa) y 1280×720×81 en 10 min 7 s, con picos de 6,3 y 6,7 GB y sin
    desbordar. A 720p faltaban 82 MiB al final: el codificador del VAE seguía en la VRAM. Ahora solo se carga la mitad que toca.
  - La LoRA de mentira de `Wan22PipelineTest` es pequeña: con foto se mira el cuadro que más cambia (28,8 dB), no el 8 (50,5). Medido en
    los DiT, el cambio tras el bloque es proporcional a la fuerza en los dos modelos.
  - Falta: que la instancia de Hex ponga la foto en su interfaz, y probar una LoRA de I2V de verdad.
- **Vídeo con Wan 2.2 T2V-A14B (solo texto), aparcado** (empezado el 2026-12-24):
  - Aparcado el 2026-12-26, decidido con el usuario tras probarlo en el portátil: funciona, pero el resultado no es el que
    esperaba, por límites del modelo y no del motor. Tampoco se hace la edición. El código está en `main` y en
    las releases desde la 2026.12.25 (el I2V lo usa); fuera del catálogo de Hex desde el 2026-12-26. No retomarlo hasta que lo pida.
  - El HNF local del equipo Linux se borró ese día; el mismo fichero (SHA-256 `2b7bfd5b…`) está en
    `hex-community/wan2.2-t2v-a14b`, privado desde el 2026-12-26. Hace falta bajarlo para `Wan22PipelineTest` y `RuntimeVideoTest`.
  - Hecho: texto a vídeo en 4 pasos de principio a fin, hasta MP4 (`wan22_generate`). Apache 2.0. Piezas y
    cifras en el README; HNF en el §27 de `docs/HNFV10.md` del conversor. Volcados en
    `~/Documentos/ref_wan22/` del equipo Linux. El checkpoint se borró el 2026-12-25 por espacio: en
    `~/Documentos/modelos/Wan2.2-T2V-A14B` quedan las LoRA y `REVISION` (repositorio, commit y tipos de los pesos), para
    volver a bajarlo si hay que reconvertir o sacar otra referencia.
  - El «MoE» es por pasos: dos DiT de 14B, cada uno con los suyos. Nada que ver con la caché de expertos: los
    bloques van siempre desde la RAM con `HostWeightStreamer`, y tenerlos en VRAM no lo haría más rápido.
  - Receta de los DiT (2026-12-25, idea del usuario: HQ52 en las capas delicadas): HQ8, HQ52 o HQ44 por matriz y tramo de
    cinco bloques (`recetas/wan22-t2v-a14b.txt` del conversor), con importancia: 27,2 GB. El usuario prima que los vídeos salgan bien
    sobre el tamaño. Los bloques 0-14 ponen el 92-97 % del error (`wan22_sensibilidad.py`). Con esos 15 en HQ52 y el resto en
    HQ44, 24,3 GB y algo peor: es la opción para menos RAM. HQ31 en los últimos, descartado. Tabla en el §27.
    Las cuentas del motor no pesan: con los mismos pesos, la referencia en FP32 se aparta casi lo mismo.
  - El UMT5 va en **HQ8**. En HQ44 su salida se apartaba un 16-35 % y cambiaba la escena
    (costa, mismo ruido que diffusers: latentes al 89 %; con HQ8, 63 %, y con el texto exacto, 64 %).
  - El DiT en HQ44 se aparta de la trayectoria de la referencia: los latentes finales no sirven de listón;
    sí la velocidad con la entrada forzada (`WAN_FORZAR=1`) y mirar los cuadros. «Drone shot» mete un
    dron en el plano también en diffusers: es del modelo.
  - El H.264 es NVENC cargado al vuelo del driver (`src/diffusion/video_h264.*`): sin ffmpeg ni dependencias nuevas.
  - Los 4,1 GB libres se midieron con todo el DiT en HQ44: con esta receta los dos bloques en VRAM ocupan unos 300 MB más.
  - **Atención con las sumas en FP16** (2026-12-25, `launch_attention_cross_flash_fp16(..., fp16_sums)`, solo la
    pide Wan; `HELIOS_WAN_ATENCION_FP32=1` vuelve a FP32): las puntuaciones y P·V se acumulan en FP16 dentro de cada bloque de 64
    claves; entre bloques, en FP32 (con 32.000 claves desbordaría). De paso, las lecturas de K y V del kernel son
    asíncronas desde Ampere, para todos los modelos que lo usan (head_dim 128), con los mismos bits que antes en FP32 (397 casos
    comparados entre la 4070 Ti y la 2080 Ti). La atención de 32.760 puestos pasa de 333 a 229 ms en la 4070 Ti y de 723 a 635 en
    la 2080 Ti; los pasos a 480p, de 84 a 69 s. La velocidad forzada da el mismo error que en FP32 en las cinco
    referencias, y el PSNR también. La unidad tensorial va al 63 %: queda margen, pero pide rediseñar el kernel.
    Al tocarlo: que el compilador no fusione las multiplicaciones del softmax (`__fmul_rn`), o cambian los bits.
  - **LoRA al generar** (2026-12-25, `src/diffusion/wan22/wan22_lora.*`): los factores van en FP16 en RAM anclada con el prefijo de su bloque, así
    que los sube `HostWeightStreamer`; la op `wan_lora` suma `factor · up·(down·x)` tras cada matriz. Se niega entera si trae algo que
    no se sabe aplicar (imagen a vídeo, `diff`, tablas de tiempo). Se cuentan en la RAM y en la VRAM antes de empezar y se quedan
    cargadas mientras se pidan las mismas; cambiar la fuerza no las relee. Comprobado con
    `YarnwovenStyle-Redmond` (CC0, `lora-lana/` del checkpoint) contra diffusers en FP32 (`wan22_ref.py --lora`,
    `WAN_LORA=high,low` en `wan22_dump`, volcados en `ref_wan22/lana`): 7,2/6,5/5,6/3,4 % por paso, y 54/50/33/37 % sin aplicarla.
    `Wan22LoraTest` (sin modelo) cubre los nombres de kohya y diffusers, `alpha` y los rechazos; `Wan22PipelineTest`, que al
    quitarla el vídeo vuelve byte a byte. Sin probar: ficheros reales de kohya y de diffusers, y dos LoRA reales a la vez.
  - **En `helios_runtime`** (2026-12-25, `tools/runtime/video.cpp`): `ready.model.kind: "video"`, petición `video` con sus `loras`, MP4
    pegado a `video_result`, progreso y cancelación por bloque (`Wan22Request::on_block`: un paso dura hasta un minuto).
    Contrato en `tools/RUNTIME_PROTOCOL.md`; `RuntimeVideoTest` (Python, 320×192) lo prueba de punta a punta. La parte de Hex la lleva otra instancia.
  - Publicado (2026-12-25) en `hex-community/wan2.2-t2v-a14b`: `wan2.2-t2v-a14b-4steps.v10.hnf`, 27,2 GB. Pide un motor con Wan (rama
    `wan22`; aún sin release).
  - **720p en 8 GB** (2026-12-25, RTX 5070 Laptop, Windows 11): la tabla de puntuaciones de la atención del VAE (P² en FP32, 791 MiB) va
    por tandas de consultas de hasta 160 MiB (`HELIOS_WAN_VAE_TROZO_MB`); sin ellas faltaban 121 MiB. A 832×480 cabe entera y no
    cambia nada. Partirla cambia el redondeo de TF32: con tandas de 40 MiB, el 99,76 % de los valores RGB iguales y el resto ±1, menos de
    lo que TF32 se aparta de FP32. 1280×720×81 en 585 s (pasos 500, VAE y H.264 55), pico de 6,7 GB; 832×480×81, 178 s.
  - En Windows, codificador y DiT se leen del disco en cada vídeo: unos 10 s con la carga directa (antes 21, y 84 cuando se atascaba).
- **El servidor no lleva herramientas**: se quitaron las de búsqueda web
  (2026-12-04), que iban escritas a mano solo para Gemma 4. Declarar y ejecutar
  herramientas es cosa del cliente (Hexos). No volver a meterlas en
  `helios_server` mientras el motor no interprete la plantilla del HNF.
- **Descarga de modelos**: se hará (Hugging Face o servidor propio), pero no se
  implementa hasta que el usuario lo pida.
- **Inkling 2 Mini, en curso** (empezado el 2026-12-09, rama `inkling2`): el checkpoint está en
  `Nuevo vol/Inkling-2-Mini` (nombres originales `model.llm.*`; expertos en NVFP4 y MXFP8). Los modelos
  tienen que funcionar en todas las series RTX, así que los expertos se descuantizan y van a HQ44 (el
  NVFP4 nativo solo lo calcula Blackwell).
  - Conversor: `src/inkling2.rs`. Motor: clase propia `Inkling2Model` (`src/inkling2/inkling2_model.*`,
    `kernels/models/inkling2.cu`, ops `ink_*`), con el residuo en FP32; el MoE usa los kernels de siempre con
    `MoeActivation::inkling` (SwiGLU con softcaps).
  - Sintético (`tools/inkling2/`, `inkling2_dump`): la primera pasada del bucle va al 0,1-0,7 % por capa y
    el resto crece como la propia referencia con un 0,1 % de ruido (el sintético es caótico). Con top-4
    los empates del enrutador cambian algún experto: para comparar sin eso, `--top-k 16`.
  - Primera conversión del real (`todo=hq8,experts=hq44`, 16,8 GB; desechada, ver abajo) contra
    `inkling2_ref_grande.py` (CPU, 18 GB de RAM): 4-12 % por capa, 6,7 % en los logits y los 8 tokens
    iguales.
  - Fidelidad (2026-12-09) con el texto forzado: `inkling2_ref_grande.py --todos` da los logits de cada
    puesto e `INK_TODOS=1` de `inkling2_dump` los compara (KL de la referencia al motor, el más probable,
    los cinco primeros). 735 tokens de prosa en inglés, en español y código, puestos 16-734:

    | Qué se compara | KL media | El más probable igual | De los 5 primeros |
    |---|---|---|---|
    | Motor (HQ8 + expertos HQ44) frente a la referencia | 0,0067 | 96,7 % | 4,67 |
    | Motor con lo denso en FP16 frente a la referencia | 0,0076 | 96,2 % | 4,67 |
    | Referencia con los expertos del HNF en HQ44 (`--expertos-hnf`) frente a la normal | 0,0078 | 95,8 % | 4,66 |
    | Motor frente a esa referencia en HQ44 (solo las cuentas del motor) | 0,0033 | 97,1 % | 4,81 |

    - Casi todo el error viene de recuantizar a HQ44 los expertos, que ya venían en NVFP4: cada experto
      se aparta un 5,9 % de su original (todas las capas, gate_up y down). Lo denso en HQ8 no se nota.
    - Las cuentas del motor (activaciones en FP16, amplificadas por las tres pasadas) ponen menos.
    - El decode coincide con la pasada forzada del motor (0,1-0,9 % en los logits) y la referencia con
      caché con la suya (0,0000): los pasos del decode que se apartaban un 27 % y un 52 % lo hacen igual
      en la pasada forzada, con KL de 0,035 y 0,0004. El error relativo de los logits engaña aquí (lo
      pone la cola de 200.000 tokens): para la fidelidad, la KL y los primeros.
  - La primera conversión (expertos recuantizados a HQ44) se desechó: los expertos ya venían en NVFP4 y
    recuantizarlos los aparta un 5,9 %, que se notaba en la fidelidad. Las comparaciones con otros formatos
    y motores no van en los repositorios públicos: están en `informes/COMPARATIVAS_INKLING2_2026-12-09.md`.
  - **El HNF de verdad** (2026-12-09, `Nuevo vol/hnf/inkling-2-mini-q8-nvfp4-vision.v10.hnf`, 17,2 GB; conversor
    `--escalones todo=hq8,experts=original,mxfp8_gate_up=hq52`), convertido entero de una vez:
    - **Expertos tal cual** (`kernels/moe/moe_fp4.cu`, dtypes `nvfp4` y `mxfp8`): cada fila, sus códigos y
      detrás sus escalas, sin relleno (18 y 33 B por 32 pesos); el factor FP32 de cada experto NVFP4 va en
      `layerN.moe.expert_factors.{gate_up,down}` (fuera de `.moe.experts.` para que la caché no lo tome por
      un experto) y se aplica en FP32: en el GEMV, al final; en el prefill, como alpha de cuBLAS (sin él,
      los pesos llegan a 6·448 y la GEMM en FP16 desbordaría). Código · escala es exacto en FP16, así que
      la descompresión no pierde nada. Las filas con columnas múltiplo de 128 se leen por palabras; las
      demás, byte a byte. `MoeFp4Test` lo compara con la CPU.
    - Las capas 20-23 vienen en MXFP8 (8,25 bits): su `down` va tal cual y su `gate_up` en HQ52 (5,75 bits),
      0,8 GB menos. Con el `gate_up` en MXFP8 la KL era 0,0048 frente a 0,0051: la diferencia no es medible
      (McNemar p = 0,37).
    - **Visión** (`src/inkling2/inkling2_vision.hpp`, `kernels/models/inkling2_vision.cu`; estudio en
      `informes/INKLING2_VISION_2026-12-09.md`): sin redimensionar (relleno a múltiplos de 40 con -1), CLS,
      posición 32×32 interpolada, RoPE por pares (ancho primero), layer scale, GELU exacta y proyector sin
      sesgos; los pesos se leen del fichero capa a capa, como la de Qwen3.5. Tope de 2.304 parches
      (`HELIOS_VISION_MAX_PARCHES`); transformers no tiene tope. Los vectores van sobre los embebidos ya
      normalizados (`Inkling2Model::ImageRows`, op `ink_put_rows`). Referencia: `inkling2_vision_ref.py`;
      el sintético lleva una torre pequeña. Medido con una foto de 300×218 (6×8 tokens): vectores al
      0,11 % (sintético) y 0,66 % (real, FP16 frente a FP32); tras la imagen, KL 0,0048 y el mismo token
      siguiente que transformers.
    - Fidelidad con el texto forzado (los cuatro textos del banco, 2.997 puestos): KL media 0,0051 y el
      más probable igual que el original en el 97,4 % de los puestos.
    - Decode (4070 Ti, `INK_DECODE=128`): 34,2 tok/s con 64 huecos y 43,7 con 80 (con HQ44 eran 34,6 y
      46,6: el GEMV de NVFP4 es algo más lento que el de HQ44). Con 48 huecos cabe un prefill de 1.025
      tokens con los logits de todos los puestos; con 64, no (los expertos de las capas 20-23 ocupan más).
    - **Marcas del chat:** no van en el HNF. El turno de Inkling (`<|message_user|><|content_text|>…`, un
      token por rol y otro por contenido, el razonamiento en su propio mensaje, el esfuerzo en un `system`)
      no cabe en el esquema ChatML de `chat_*`; la plantilla va entera y el lado Jinja lo lleva otra
      instancia. El MTP tampoco va: el motor no lo usa.
  - **En `helios_runtime`** (2026-12-09; el texto lo integró otra instancia en `2d9d4cd`, release
    2026.12.09.1): plan, formato y sesiones en `src/inference/inference_model_inkling2.cpp` y
    `src/inference/session_state_inkling2.cpp`.
    - Prefill: los expertos con hasta 16 tokens se multiplican sobre los códigos
      (`launch_matmul_fp4_few`), sin descomprimirlos a FP16; con más, la descompresión va un hilo por byte.
      Antes se llevaba el 85 % del tiempo. Los trozos son de 1024 filas, que leen menos expertos de la RAM.
      En la 4070 Ti con 63 huecos: 28 tokens de 1,85 a 0,71 s y 1046 de 11,4 a 3,2 s. La fidelidad no
      cambia: KL 0,0059 y 96,4 % en el texto técnico, igual que antes (McNemar p = 1).
    - Visión: `Inkling2VisionAdapter` (`src/inkling2/inkling2_vision_adapter.*`). Cada imagen va en su mensaje
      (`<|message_user|><|content_image|><|unused_200054|><|end_message|>`) delante del último de la
      persona; `ready.chat.image` es el marcador. Con el prompt de `inkling2_vision_ref.py` el prefill son
      los mismos 62 tokens que la referencia. `RuntimeInkling2Test` (sintético) compara el formato del
      motor con el preformateado.
    - RAM (simulado en la 4070 Ti con 32 huecos): con un tope de anclaje de 15 GB elige la reserva
      (11,7 GB anclados, 14,7 tok/s); la copia completa con subidas en segundo plano daría 16,2, poca
      ganancia para tocar la reserva. Con 16 GB de RAM carga en fichero mapeado (Linux, 0,9 GB anclados) o en
      mapeo (Windows, 1,6 GB anclados; 6-16 tok/s de decode).
    - Subida antes de calcular (`ExpertCache::set_upload_before`, por defecto en Inkling con la copia
      completa): el decode estaba atado al PCIe (GPU ocupada el 88 %, la mitad en los GEMV de expertos
      leyendo de la RAM) y cada fallo cruzaba dos veces. Ahora una: 34,9 → 38,6 tok/s con 63 huecos y
      15,4 → 22,6 con 32, texto idéntico. No llega a la reserva: el portátil (anclable 15 GB, la copia
      completa no cabe) sigue en la reserva con intercambio previo, a ~14,7 simulado. `HELIOS_INKLING_SUBIDAS=fondo`
      vuelve a las de segundo plano; `Inkling2CacheTest` compara los logits de los cuatro caminos.
    - **Prefill roto en Turing hasta el 2026-12-13**: con más de ~16 tokens por experto, el `down` NVFP4 va
      por descomprimir + `launch_matmul_fp16_cublas_scaled` (pesos sin su factor, hasta 6·448, y el factor
      ~1e-4 como alpha). En la 2080 Ti cuBLAS partía K y juntaba los trozos en FP16 antes de aplicar alpha:
      salía infinito, el enrutador sigmoide recibía NaN y daba «MoE expertos: índice fuera de rango». Con
      cualquier prompt largo, siempre (el de 64 tokens del banco, uno de 1.600 por `helios_runtime`); en la
      4070 Ti cuBLAS no elegía ese reparto. Ahora esa función pide la reducción en FP32
      (`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`); `MoeFp4Test` lo vigila (falla con el código
      viejo en Turing). La usan también el prefill de los expertos HQ44/HQ52 y las matrices FP16: el
      MiniCPM5 tarda un 1,4 % más en el prefill (1.783 tokens, 843 frente a 831 ms), mismo texto. Lo vio Hex
      en remoto (motor de Linux prestado) con un prompt de 10 tokens según su registro, que por ese camino no
      pasa: esa cifra no cuadra y no se ha reproducido.
    - Velocidad en la 2080 Ti (2026-12-13, decode de ~250 con 8k de contexto, 49 de 128 huecos): 22-25 tok/s.
      Perfil (`nsys`): ~19 ms por token subiendo expertos (39 por token, PCIe 3.0 a 12-13 GB/s), ~8 ms en el GEMV
      NVFP4 (al ~25 % del ancho de banda en Turing), ~5 ms en lo denso HQ8 y ~8 ms en el resto. Con 30k de
      contexto (lo que le daba Hex) el KV ocupa 5,6 GB, quedan 10 huecos para los 12 expertos que pide una capa
      por token (tres pasadas de cuatro) y baja a 4-7 tok/s.
    - **Anillo en las capas locales** (2026-12-13): 40 de sus 48 capas efectivas solo miran 1024 tokens atrás
      y guardaban todo el contexto. Ahora guardan ventana + tanda (2048 puestos; `Inkling2Model::ring`, los
      kernels `ink_head_norm` e `ink_attention` con `ring`), y con 30k el K/V baja de 5.760 a 1.280 MiB. En la
      2080 Ti con `--ctx 30720` (lo que le da Hex), decode de ~250 en tres turnos: 11 → 52 de 128 huecos,
      expertos leídos de RAM de 55k/48k/39k a 9,6k/8k/6,4k por turno y de 8,2/7,4/6,9 a 21,2/18,6/17,1 tok/s,
      con el mismo número de tokens y el mismo comienzo del texto. Para rebobinar, cada ancla guarda en RAM
      su ventana local (160 MiB, las cuatro últimas, `session_state_inkling2.cpp`); una copia de paso solo
      sirve si el anillo no la ha pisado. `Inkling2RingTest` (logits con y sin anillo, bit a bit) y el caso del
      anillo de `RuntimeInkling2Test` (volver a un ancla tras un turno más largo que el anillo) lo vigilan
      sobre el sintético. Con el real, `HELIOS_INKLING_ANILLO=no` guarda todo como antes para compararlo: dos
      conversaciones como las de Hex (preformateadas, `reuse_prefix`, razonamiento quitado de los turnos ya
      contestados; un documento de 5.000 tokens, una imagen y respuestas de hasta 2.500 tokens) dan con y sin
      anillo el mismo texto y los mismos tokens reusados y generados en los diez turnos, y en la segunda la
      ventana se recupera de su copia tres veces (el registro lo dice: «ventana local de N recuperada»). Los demás MoE grandes ya llevaban
      poco K/V con 30k (Qwen 3.6/Qwen4 ~0,6 GB, MiniCPM5 ~0,8, Gemma 26B con sus anillos ~1): esto solo le
      tocaba a Inkling.
    - Falta: dos GPUs, decode en CUDA Graph y atención flash.

  Plan en `informes/PLAN_INKLING2_MINI_2026-12-09.md` (no se publica).

- **LoRA de la cabeza dentro del HNF** (2026-12-29; en el conversor, `hnf10 add-lora`):
  - Nace del fallo del Qwen4, que a veces mete una palabra en chino al hablar en español. La LoRA
    `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0, rango 37, 18 MB) solo toca `lm_head`. El usuario la quería en el HNF.
  - `hnf10 add-lora <hnf> <carpeta PEFT>` la añade al final del propio fichero en segundos; `remove-lora` la quita (§28 de su `docs/HNFV10.md`). Va
    como recurso opcional sin tensores: el motor 2026.12.26 abre el fichero y la pasa por alto (comprobado con el sintético);
    con tensores de un tipo desconocido, se negaría.
  - Motor: las familias que la aplican lo dicen con `accepts_head_lora` (`model_family.hpp`). `load_head_loras` la sube a la GPU de la
    cabeza antes de detectar la arquitectura y `GraphBuilder::add_head` pone
    la op `head_lora` tras la matmul. `HELIOS_LORA=no` la apaga, con los mismos logits bit a bit que sin ella. Gemma e
    Inkling 2 no la aplican y lo avisan. Con el sintético, igual que fundida en los pesos: 0,04 % en los logits y el mismo
    token en 300 de 300 puestos. `HeadLoraTest` compara el kernel con la CPU, sin modelo.
  - LoRA fuera del HNF: `--lora <carpeta PEFT>` en `helios_runtime` y `helios_server` (`src/inference/peft_lora.cpp`), que se puede repetir.
    La del HNF va siempre y las sueltas se suman: los rangos van seguidos en los mismos dos tensores. `ready.loras` dice cuáles
    hay. Se niega antes de cargar los pesos si no es de ese modelo o toca algo más que la cabeza. `RuntimeLoraTest` lo prueba con
    el Qwen4 sintético: una LoRA y su contraria dejan el texto de siempre. A mano, dentro del HNF y suelta dan el mismo texto, y
    dentro más suelta, el de la suelta puesta dos veces. En `helios_server` solo se ha comprobado que la carga.
  - Medido con el Qwen4 35B hq4-hq8 en 4070 Ti + 2080 Ti, 48 respuestas en español sin razonar (31k tokens): con caracteres
    de otro alfabeto, 4 sin la LoRA y 0 con ella; 93,2 y 92,9 tok/s. Con texto en español forzado, la probabilidad media de un
    token en chino, japonés o coreano baja de 2,7-2,8e-3 a 0,6-0,9e-4 en los dos corpus. El más probable no cambia en el
    97-99 % de los puestos en español, código, inglés y chino, y la perplejidad queda igual (±1 %; en chino, un 2,5 % peor).
    A temperatura 0, dos de cinco respuestas de control salen idénticas y tres cambian la redacción.
  - El tamaño y el SHA-256 del fichero cambian: Hex da por instalado un modelo por su tamaño exacto, así que al publicarlo
    hay que actualizar su catálogo.
  - En una RTX 5070 Laptop de 8 GB con Windows y el Qwen4 hq3-hq8 (2026-12-30), 48 respuestas en español sin razonar (15k
    tokens): con otro alfabeto, 3 sin la LoRA y 0 con ella; mediana de 42,7 y 42,8 tok/s y la misma ventana, 32.768. Van bien las
    llamadas a herramientas, razonar y un prompt de 13.633 tokens. Con `HELIOS_LORA=no`, el mismo texto que el motor 2026.12.29,
    que abre el fichero y la pasa por alto. Sin probar: con foto, y si dentro del razonamiento aparece otro alfabeto.
- **Muse Glimmer 1.5 30B, en curso** (empezado el 2026-12-31, en `main` de motor y conversor desde ese día; aún sin release): el checkpoint INT4 de
  Meta en `Nuevo vol/Muse-Glimmer-1.5-30B-INT4` y el HNF en `Nuevo vol/hnf/muse-glimmer-1.5-30b-int4-vision.v10.hnf`. Hecho el
  texto, el borrador y las imágenes; falta la K/V de 4 bits (sobre la pieza común que hace la instancia de Windows).
  - Motor: `src/glimmer/glimmer_model.*`, `kernels/matmul/matmul_fq4.cu` (`fq4_g256` tal cual lo publica Meta),
    `kernels/models/glimmer.cu`, la carga en `src/inference/inference_model_glimmer.cpp` y la sesión en
    `session_state_glimmer.cpp`. Las capas de ventana guardan un anillo de 7.168 puestos: ventana, tanda y 4.096 para rebobinar.
  - Fidelidad (`glimmer_dump` contra `glimmer_ref.py`, FP32 en la CPU): KL 0,024 y ~93 % el mismo token con 2.600 tokens. No es
    un fallo que la capa 0 ya se aparte un 1,4 %: la referencia con solo las matrices redondeadas a FP16 se aparta igual, porque
    un redondeo mínimo cambia códigos INT8 de la entrada. Con la entrada forzada, 1-3,8 % por capa.
  - La K/V es la `KVCache` común (`GlimmerShape::kv_layers`): anillos en FP16 y, en las capas globales, el formato de `HELIOS_KV`.
    Desde `76031ef` de `main` son 8 bits si no se pide otra cosa; las medidas de aquí anteriores a la unión son en FP16. Repetidas las dos el
    2026-12-31, KL y mismo token contra la referencia, FP16 y 8 bits: técnico (2.600 tokens) 0,0238/93,2 % y 0,0241/92,7 %, código 0,0521/92,1 %
    y 0,0522/92,9 %, explicación 0,0894/87,2 % y 0,0876/86,9 %, tras una foto 0,0221/97,1 % y 0,0198/95,0 % (133 de 140). Con 65.536 tokens
    la K/V baja de 1.105 a 715 MiB; misma velocidad con el borrador (código 98 y 95 tok/s, explicación 48 y 48, 15.075 tokens de prompt en 12 s).
    `fq4` en la atención no lo ha empezado nadie: avisar a la instancia de Windows antes de ponerse.
  - Velocidad en 4070 Ti + 2080 Ti: 32 tok/s y 15.075 tokens de prompt en 11,3 s (15,5 antes del prefill flash de cabezas de 128). Las
    matrices van por cuBLAS desde 160 filas; `HELIOS_FQ4_GEMM=N` cambia el corte. En el prefill las dos tarjetas trabajan una detrás de otra: solaparlas está por hacer.
  - Las respuestas son mensajes con destinatario (`message_channels.hpp`); las marcas salen de las propiedades `channel_*` del
    HNF. Las etiquetas de las llamadas a herramientas (`atem_xml`) son texto, no tokens.
  - Borrador (DFlash-2, el que publica Meta; `src/glimmer/glimmer_draft.*`, `kernels/models/glimmer_draft.cu`): cinco capas que, con
    las salidas de cinco capas del modelo, proponen de golpe los 15 tokens siguientes. El modelo calcula los 16 en un paso, se
    muestrea puesto a puesto como siempre (`step` en `session_state_glimmer.cpp`) y se sigue sin calcular mientras lo elegido
    coincida con lo propuesto. Va en la tarjeta principal y ocupa 1,8 GB. Si no cabe se queda fuera y el registro lo dice;
    `HELIOS_BORRADOR=no` lo apaga.
    - 4070 Ti + 2080 Ti, tok/s sin y con él: código 32 y 100, explicación 32 y 48, cuento 32 y 42, con 14.000 tokens delante 30 y 54.
      Cada paso cuesta 44 ms, 36 de ellos en las matrices del modelo.
    - A temperatura 0 el texto no es idéntico al de sin él: 16 filas redondean distinto que una. No pierde fidelidad: por la sesión y
      contra la referencia FP32, KL 0,052 con él y 0,054 sin él en código, y 0,088 y 0,091 en la explicación. La referencia en FP16
      se aparta de la de FP32 tanto como el motor (KL 0,023 y 0,022 en el texto técnico).
    - Contexto largo (2026-12-31): con 21.000 tokens cada paso subía de 45 a 61 ms, porque el kernel de prefill da un CTA por cabeza a las 16
      filas y recorre con él todas las claves. `kernels/models/glimmer_attention.cu` las parte en trozos (hasta 32) y las une después; va en los
      pasos de 2 a 16 filas del modelo y en el borrador. Por capa global con 21.000 claves: 0,86 a 0,19 ms en la 4070 Ti y 1,50 a 0,35 en la 2080 Ti.
      `HELIOS_GLIMMER_ATENCION_PREFILL=1` vuelve al kernel de prefill en el modelo.
    - Si viene acertando poco (media de menos de 3,5 tokens por paso) comprueba 8 en vez de 16: un 10 % menos por paso y los mismos aciertos en prosa.
    - tok/s con las dos cosas, motor 2026.12.31 y ahora, a temperatura 0. Con ~21.000 tokens delante: cuento 25 y 38, charla 28 y 42, resumen 39 y 59,
      código 79 y 119. Con pocos: cuento 38 y 40, código 140 y 135. KL y mismo token contra la referencia, sin el kernel nuevo y con él: código
      0,0536/92,1 % y 0,0529/91,7 %, explicación 0,0868/86,9 % y 0,0895/86,9 %, técnico 0,0235/93,8 % y 0,0240/93,0 %.
    - `GlimmerAttentionTest` (sin modelo) compara la atención con la CPU; con `bench`, sus tiempos con los del kernel de prefill.
    - `completed.draft` cuenta los pasos y los tokens que salieron de más.
    - Pruebas: `GlimmerDraftKernelsTest` (sin modelo) y `GlimmerAheadTest` (los logits de cada puesto con y sin él; con el código roto
      a propósito de dos maneras, falla).
  - Visión (2026-12-31; `src/glimmer/glimmer_vision.*`, `glimmer_vision_adapter.*`, `kernels/models/glimmer_vision.cu`):
    - Residuo en FP32: la última capa lo lleva a 200.000 y la salida de su MLP tampoco cabe en FP16 (va por 1/16 y se deshace al sumar).
      Las cabezas de 96 se rellenan hasta 128 para la atención flash sin máscara, que vale en todas las RTX.
    - Rarezas del modelo que hay que copiar: la tabla de posiciones se lee con filas y columnas cambiadas (`i / filas`, `i % filas`), y los
      cuatro parches de cada token se juntan con las columnas intercaladas.
    - En una foto cuadrada empatan dos rejillas y transformers se queda con la que le toque del `set`; aquí, siempre la mayor.
    - La torre corre en la tarjeta con más sitio y su memoria (634 MiB como mucho) no se cuenta en el plan: cabe en la reserva de 1.400 MiB.
      Con las dos tarjetas llenas al límite con un lastre y una foto de 4.096 tokens sobraron 390 MiB, con y sin borrador.
    - Torre contra transformers en FP32 (`glimmer_vision_dump`): 0,03 % por capa hasta la 30 y 1-2,5 % desde la 33, donde se encienden unos
      pocos parches de activación enorme, sensibles a cualquier redondeo; vectores, 1,2-1,5 %. Texto tras la foto (`glimmer_dump`, 140
      puestos): KL 0,022 y 97 %. Los logits de los puestos de la propia foto difieren mucho más, y no se usan.
    - A mano con el real: copia sin errores una lista de precios, una captura de 18 líneas y un inventario de 20 en una foto de 4000×3000, y lee
      dos fotos en un turno. Leer la foto grande con su prompt, 5,4 s.
    - Pruebas: `GlimmerVisionKernelsTest` (sin modelo, también las rejillas de transformers) y las fotos en `RuntimeGlimmerTest`.
    - Sin hacer: vídeo.
  - Pruebas con el sintético (`glimmer_sintetico.py`, 150 MB, con borrador): `GlimmerRingTest`, `GlimmerAheadTest` y `RuntimeGlimmerTest`. El anillo no da los logits
    bit a bit porque el prefill suma por puesto: la prueba lo compara con lo que cambia una ventana con un token menos.
  - Windows (2026-12-31, RTX 5070 Laptop de 8 GB, CUDA 13.5): compila desde cero y las siete pruebas de Glimmer pasan, con el sintético. El modelo
    real no se ha cargado allí.
  - Sin probar: serie 30 y una sola tarjeta de 16 GB o más.
  - Suite en Linux (2026-12-31, con el borrador y la visión, 4070 Ti + 2080 Ti, 104 pruebas; con el E4B, FLUX.2, Wan I2V y los sintéticos de Glimmer, Qwen4 y
    MiniCPM5): con `main` (`76031ef`) unido, 89 pasan, 15 se saltan y no falla ninguna. Con la atención de pocas filas (105 pruebas): 90 pasan, 15 se saltan y no falla ninguna.
    `RuntimeCancellationTest` fallaba con «invalid device ordinal» en la visión de Gemma por la compilación, no por el motor: con CUDA 12.2 y
    13.1 instalados se compilaba con el 13 y se enlazaba con las bibliotecas del 12 (`/usr/lib`), y `cudaMemAdvise` cambió de firma. Ahora
    `CMakeLists.txt` las toma del CUDA del compilador; las carpetas `build` de antes hay que reconfigurarlas con `cmake --fresh`. El motor publicado
    2026.12.26 llevaba ya las del 13.
    El Qwen4 35B da el mismo texto que antes y a la misma velocidad.
- **MiniCPM5 MoE, en curso** (empezado el 2026-12-10, rama `minicpm5` en motor y conversor):
  `openbmb/MiniCPM5-15B-A2.5B`, Apache 2.0, solo texto (no hay visión sobre esta base; si hace falta,
  Hex la cubre con otro modelo que describa la imagen). Checkpoint en `Nuevo vol/MiniCPM5-15B-A2.5B`.
  Va por el camino general (GraphBuilder): todas las capas de atención con puerta (la de Qwen3.5, sin
  normas de q y k), la capa 0 densa (8192) y las demás MoE de 160 expertos, 16 activos, con un compartido
  sin puerta y más estrecho (512, búferes `sh_*`); el enrutador es el de Inkling 2, ahora común
  (`kernels/moe/moe_route.cu`, op `moe_route_sigmoid`). El formato propio escribe `<s>` al empezar
  (`chat_begin`). Conversor: `src/minicpm5.rs` (§24 de su `docs/HNFV10.md`), junta los expertos sueltos.
  Herramientas en `tools/minicpm5/`: sintético, referencia capa a capa con las clases de transformers (el
  modelo en BF16 no cabe en 30 GB de RAM; comprobada contra el modelo entero en el sintético, 3e-7) e
  importancia por experto. Sintético contra la referencia (`qwen35_dump`): 0,1 % por capa, las mismas
  rutas y los mismos tokens, en decode y en prefill. `RuntimeMiniCPM5Test` (`HELIOS_TEST_MINICPM5_HNF`,
  el sintético) prueba `<s>`, formato del motor, reaprovechar y caché de expertos. El listón es el Q4_K_M
  oficial de openbmb (9,12 GB, con imatrix; Unsloth no lo ha publicado), que lleva Q4_K en casi todo y
  Q6_K en la cabeza, la mitad de `v` y el `down` de los expertos de 13 capas.
  - Importancia en `~/Documentos/modelos/MiniCPM5-15B-calibracion` (los textos del 9B); referencia FP32 de
    los dos corpus del banco y logits en `~/Documentos/ref_minicpm5/`. HNF en `Nuevo vol/hnf/minicpm5-*`.
  - La atención es lo sensible: en HQ44 cada capa de atención se aparta un 7-15 % (entrada forzada), en HQ8
    un 1-2,5 %, así que las cuentas del motor están limpias. Recetas medidas (texto forzado, técnico/narrativa):
    `todo=hq44,head=hq8,experts=hq44` 9,05 GB, KL 0,096/0,091; `todo=hq8,experts=hq44` 9,58 GB, KL
    0,032/0,039; **`todo=hq44,attn=hq52,head=hq52,experts=hq44` 9,05 GB, KL 0,058/0,071, 90,8/89,0 %**, la
    candidata. Comparación con el GGUF en `informes/` (privado).
  - Velocidad de la candidata (`helios_runtime`, `--ctx auto`, decode de 256): al convertirla, 187 tok/s en
    la 4070 Ti (ventana 56k) y 163 en la 2080 Ti. Simulando 8 GB (`HELIOS_VRAM_RESERVA_MB=4300`, 122 de 160
    huecos) 133-146 tok/s; 6 GB (79 huecos) 70-73. Mismo texto. Sin probar en Windows.
  - Decode afinado (2026-12-10, perfil con nsys y ncu): 208 tok/s en la 4070 Ti y 192 en la 2080 Ti, misma
    fidelidad (McNemar p = 1 y 0,65). El `down` de los expertos (filas de 512, dos superbloques) iba al 47 %
    del ancho de banda: ahora un GEMV de filas cortas (`kernels/matmul/hqs_v4_short.cuh`, cada warp dos filas con
    sus cuatro superbloques en vuelo) va al 83 %; sirve también al Qwen 3.6. Además `argmax` (1024 hilos
    con float4: de 111 µs a unos pocos), `moe_logits` (un warp por experto) y `fused_add_rmsnorm`
    (vectorizado), comunes a todos los modelos. Pruebas en `KernelTest` y `Gemma4MoeTest`.
  - Prefill caliente: 682 tokens en 0,17 s en la 4070 Ti y 0,28 en la 2080 Ti (igual con la atención en HQ44).
    El primer turno tras cargar tarda el doble (sintonizador y cuBLAS): no confundirlo con el prefill.
  - Herramientas: `detect_tool_format` reconoce `minicpm_xml` (`<function name="x"><param name="k">v</param>
    </function>`, sin envoltorio; `<function`, `</function>` y `<tool_response>` son tokens). Con el real, por
    el runtime y la plantilla del HNF: llama a la herramienta, recibe el resultado y contesta.
  - Publicado (2026-12-10) en `hex-community/minicpm5-15b-a2.5b`: `minicpm5-15b-a2.5b-hq44.v10.hnf` (la receta
    de atención y cabeza en HQ52, 9,05 GB, la recomendada) y `minicpm5-15b-a2.5b-hq44-dense8.v10.hnf` (lo
    denso en HQ8, 9,58 GB; 179/172 tok/s en 4070 Ti/2080 Ti). La ficha pide el motor de `main` desde
    `d9c70df` (el tokenizer arreglado); la primera release que lo lleva es `engine-2026.12.10.1`.
  - En 8 GB (RTX 5070 Laptop, Windows, 2026-12-10): 95-98 de 160 huecos en VRAM y unos 21 fallos por token.
    Leer los que faltan desde la RAM dentro del kernel daba 71-77 tok/s; con la copia completa en RAM y una
    sola tarjeta, el camino general sube ahora los que faltan antes de cada capa
    (`ExpertCache::set_upload_before`, como Inkling): 92-100 tok/s, mismo texto. `HELIOS_SUBIDAS_SINCRONAS=1`
    vuelve a lo anterior. Subirlos en segundo plano sin salir del CUDA Graph no ganaba nada (más fallos).
    Vale también para los demás MoE del camino general. Qwen 3.6 35B (`hex-community/qwen3.6-35b-a3b-sh8-vision`)
    en la 4070 Ti con `--ctx auto` (109 de 256 huecos), 2026-12-10, mismo texto en los tres casos: el automático
    elige la reserva (11,6 GB anclados) y no cambia, 71-80 tok/s; con `HELIOS_EXPERTOS_RAM=completa` (19,6 GB
    anclados de 30), 74,5-83,8 tok/s con las subidas síncronas y 86,0-91,9 con las de antes de cada capa. En
    este equipo el automático no elige la copia completa (le falta holgura); en uno con más RAM, sí.
  - **Fallo en dos GPUs en `engine-2026.12.10.1`** (desde `b4c1fa7`, arreglado el 2026-12-10): para saber qué
    capas son MoE, `detect_architecture` miraba si cada capa traía enrutador, pero con el modelo repartido se
    detecta en la principal, que solo tiene sus capas: las de la otra GPU se daban por densas y se saltaban
    los expertos. El Qwen 3.6 35B en 4070 Ti + 2080 Ti decía basura y MiniCPM5 repartido daba un acceso
    ilegal a memoria. Ahora una capa solo es densa si trae su MLP y no enrutador. `RuntimeMiniCPM5Test`
    reparte el sintético (con el código viejo da `<s><s><s>…`). Medido tras el arreglo: el
    35B en las dos (236 de 256 huecos, reserva de 1,5 GB) a 97-107 tok/s, frente a 71-80 en la 4070 Ti sola
    y 57 en la 2080 Ti sola; MiniCPM5 repartido a la fuerza, 196 tok/s (208 en la 4070 Ti sola).
  - **Detección sobre las dos tarjetas** (2026-12-10, después de `engine-2026.12.10.2`): repartido, el
    camino general detecta sobre los dos motores juntos (`TensorLookup` en `graph_builder.hpp`), no solo en
    la principal. Así ve cada capa entera: MoE vuelve a ser «trae enrutador», y una capa sin enrutador ni MLP
    para la carga en vez de adivinar. Cubre también lo que aún no había fallado: la tabla PLE del Qwen4 se
    buscaba en la principal (si su capa caía en la segunda, no cargaba) y las capas se contaban solo allí.
    La fusión opcional (`HELIOS_FUSE_QKV`, `HELIOS_FUSE_GATE_UP`) no se aplica repartido: paraba en la primera
    capa que faltaba y la segunda tarjeta quedaba sin fusionar. `RuntimeMiniCPM5Test` reparte siempre, con
    una sola GPU también (los dos motores en ella), así que el fallo lo coge cualquier equipo. Con el MiniCPM5
    real en la RTX 5070 Laptop (`HELIOS_EXPERTOS_CACHE=40`), cortes 2 y 16: mismo texto que sin repartir; el
    binario de `engine-2026.12.10.1` con el corte 16 da `<s><s><s>…`. Qwen4 35B en una GPU: mismo texto. Sigue
    exigiéndose que la principal llegue a la primera capa de atención: la detección ya no lo necesita, pero
    repartir con menos no se ha probado.
    Verificado en 4070 Ti + 2080 Ti (Linux, 2026-12-10): el Qwen 3.6 repartido da el texto de la 4070 Ti sola,
    a 110-122 tok/s; el Qwen4, 90 tok/s. En el Qwen4 la capa PLE es la 1 y la primera de atención la 3, así
    que su capa PLE cae siempre en la principal: el corte en 1 se rechaza («fuera de rango»).
  - **GPUs de distinta generación redondean distinto**: el Qwen4 en 4070 Ti + 2080 Ti no da el texto de la
    4070 Ti sola (sus mezcladores van por cuBLAS, que elige otros kernels en Turing; la 2080 Ti sola también
    da otro), y el reparto no tiene nada que ver: forzado con los dos motores en la misma 4070 Ti, el texto es
    el de sin repartir. Para comprobar un reparto, fórzalo sobre una sola GPU. `RuntimeMiniCPM5Test` exige el
    mismo texto así; entre dos GPUs, solo si son de la misma generación (`compute_cap` de nvidia-smi), y si no,
    solo que no salga roto, para no fallar en equipos mixtos sin haber nada mal.
  - **Tokenizer arreglado** (2026-12-10): su pretokenizador aparta los números en grupos de hasta tres cifras
    antes de la regex de tipo GPT; el conversor lo tomaba por el de Qwen y el motor los partía cifra a cifra.
    El texto decodificado salía igual, pero el modelo leía mal los números (en HumanEval, «fib(8) → 2» donde
    ponía 21). Ahora `pre_tokenizer_type` 3 (`pretokenize_digits3` en `src/tokenizer/htf_pretokenizer.cpp`, sin NFC):
    mismos ids que transformers en 170 textos (los dos corpus, los enunciados de HumanEval y números raros).
    `MiniCPM5TokenizerTest` lo vigila. Los dos HNF publicados se reconvirtieron y se volvieron a subir.
    Las medidas de fidelidad no cambian (sus ids salían del tokenizer de transformers).
  - **Expertos en 3 bits** (2026-12-12, para que quepa entero en 8 GB): el MoE lee `hq31_g16`
    (`launch_gemv_hq31_g16_indexed` en `kernels/matmul/matmul_hq31.cu`; en el prefill, el GEMV de siempre o
    descomprimir + cuBLAS; caso nuevo en `HQ31G16Test`) y el conversor lo acepta en `experts`. Receta: la de
    la candidata con `experts=hq31_g16` e importancia, 7,35 GB, publicada el 2026-12-12 en `hex-community/minicpm5-15b-a2.5b`
    como `minicpm5-15b-a2.5b-hq31e.v10.hnf` (la ficha avisa de que pide el motor desde `b7b8ffa`, aún sin release). Con el texto forzado pierde 6 puntos frente a la de HQ44 (85,2/83,1 % el mismo token, KL
    0,119/0,149; McNemar p < 1e-4), pero HumanEval da 93,9 % sin razonar y 95,7 % razonando (la de HQ44, 92,7 y
    96,3 % con el mismo arnés) y el banco de herramientas, 16 de 19 las dos. En la 2080 Ti, 187-190 tok/s con todo en VRAM, igual
    que la de HQ44: el decode no está atado al ancho de banda (los expertos leen ~120-150 GB/s de 616), y el
    primer kernel, de superbloque en superbloque, iba a 178. Con 8 GB simulados (`HELIOS_VRAM_RESERVA_MB=3076`)
    cabe entero con una ventana automática de 5.120 tokens, a 187-190 tok/s (la de HQ44: 134 de 160 huecos,
    150-158); con 6 GB, 118 huecos y 141-147 tok/s (HQ44: 93 huecos, 103-106). Sin probar en Windows.
    Ojo al medir: `HELIOS_VRAM_RESERVA_MB=0` no apaga la simulación, fija la reserva a cero, y la ventana
    se come la VRAM que el prefill necesita.
  - HumanEval (164 problemas, pass@1 greedy, `helios_runtime`, el HNF `hq44`; dataset y resultados en
    `~/Documentos/humaneval/`): con el tokenizer roto 90,2 %; arreglado, 92,7 % sin razonamiento y 97,6 % con
    razonamiento (tope de 4.096 tokens, 1.533 de media, 30 llegan al tope). El arnés pone siempre el enunciado
    delante (trae funciones auxiliares, como `encode_cyclic`).
- **Muestreo por turno** (2026-12-12): `generation` admite `top_k`, `top_p` y `repetition_penalty`
  además de `temperature` (`GenConfig`, `tools/runtime/turno.cpp`, y el servidor); 0 o ausente, lo del
  modelo (`HELIOS_TOPK`, `HELIOS_TOPP`, `HELIOS_REP`), y valen solo para ese turno. Hex los necesita
  para dar a cada modelo el muestreo que pide su fabricante. `top_k` se recorta a 64 (`kMaxTopK`,
  `effective_top_k` en `src/inference/sampler.hpp`): por encima el top-k caía en el kernel de un solo hilo
  (13 ms por token frente a 1) y `sample_topk_gpu_kernel` escribía fuera de su tabla de 64; `top_k` 0
  es 50, no «sin límite». Subir el tope es ampliar esa tabla y la memoria compartida del top-k
  paralelo, y medirlo. `SamplerTest` lo vigila sin modelo y `test_runtime_cancellation.py` por el
  protocolo (con un candidato, la temperatura alta da lo mismo que greedy). Comprobado en Windows con
  el Qwen3.5 9B: 71 pruebas, 52 pasan y 19 se saltan por modelos que no están en este equipo.
- **El muestreo del fabricante va en el HNF** (2026-12-23): el conversor lo guarda en propiedades `sampling_*`
  (del `generation_config.json`; §26 de su `docs/HNFV10.md`) y el motor lo usa en lo que el turno no pide
  (`src/inference/model_sampling.hpp`). Manda el turno, luego `--temp` y `HELIOS_TOPK/TOPP/REP`, luego el HNF y al final el
  motor (0,7/50/0,9; Gemma 64 y 0,95). `sampling_no_thinking_*` son los de los turnos sin razonar, que Qwen y
  MiniCPM5 piden distintos. `ready.sampling` lo anuncia. A un HNF ya convertido se le escribe en el sitio con
  `hnf10 sampling`, sin tocar pesos (cambian su tamaño y su SHA-256: hay que actualizar el catálogo de Hex).
  `min_p` y `presence_penalty` se guardan, pero el motor no los aplica y lo avisa al cargar. `GenConfig` y
  `Config` llevan ahora temperatura -1, «la del modelo». La página de `helios_server` sigue mandando siempre la
  suya (0,7). Pruebas: `ModelSamplingTest`; con los sintéticos de MiniCPM5, Qwen4 e Inkling, a mano, el mismo
  texto que pidiendo esos valores en el turno. Sin probar en Windows ni con un modelo real que los lleve.
- **Las marcas de adjuntos no se generan** (2026-12-13): el Gemma 4 12B (`hq44i-v52`, por Hex en el
  móvil) soltó un `<image|>` en mitad de una frase («¿En qué puedo<image|>ayudarte?»); el motor pasa al
  texto todo token generado. Ahora el muestreo veta los tokens que solo escribe el prompt
  (`Sampler::set_banned_tokens`, `launch_ban_tokens`): los ids de adjuntos de cada bloque del HNF
  (`image/boi/eoi/audio/boa/eoa/video/vision_start/vision_end_token_id`) y lo que escriben `chat_image` y
  `chat_audio` si son tokens añadidos; nunca fin, turno ni razonamiento (`src/tokenizer/prompt_only_tokens.hpp`).
  La carga los lista en el registro («tokens vetados al generar»). Cuesta una copia de los logits por
  token (antes solo con penalizaciones). `SamplerTest` lo vigila sin modelo. Con el 12B en la 2080 Ti, a
  temperatura 0, la release 2026.12.13 saca el `<image|>` («¿En qué puedo<image|>ayudarte hoy?»: ahí es el
  token más probable) y el motor nuevo no; vetados `<|image>`, `<|image|>`, `<|audio|>` y `<image|>`; los
  otros turnos, idénticos y a la misma velocidad (49-54 tok/s). Pasan las pruebas de sesiones y runtime con
  modelo (imagen incluida). Un Gemma convertido sin bloque de visión no veta `<|image>`/`<image|>` (sus ids
  van en ese bloque).
- **El plan de carga mide la VRAM libre de verdad** (2026-12-12): `usable_vram` (`src/gemma4/gemma4_split.cpp`)
  usaba solo `cudaMemGetInfo`; ahora se queda con lo menor de eso y `free_vram_bytes()`, como la ventana
  automática. Ese plan es el de todo contexto fijado a mano y el de todo modelo con caché de expertos o
  repartido, también con `--ctx auto`. Con contexto fijo el prefill sí tiene su sitio: el plan cuenta el KV
  de esa ventana y aparta 1.400 MiB fijos (`VRAM_RESERVE`), y si no cabe quita huecos de expertos hasta
  top-k + 8 antes de negarse. Medido en un portátil con una RTX 5070 de 8 GB (Windows) y el MiniCPM5
  `hq44`, con un prompt de 8.691 tokens: con `--ctx 20000`, 89 de 160 huecos, prefill en 6,6 s y 6.036 MiB
  usados; con `--ctx 60000`, 66 huecos, 7,4 s y 6.052 MiB; `--ctx auto` fija 8.192 y deja 95 huecos. El
  búfer de descompresión del prefill (`dequant_scratch`) se pide en el primer prefill, no al cargar: si
  otro programa llena la VRAM entre la carga y el primer turno, ese turno da error (sin caerse). Sin
  reproducir: otro programa ocupando VRAM que CUDA no vea (en ese portátil la tarjeta está vacía).
- **La VRAM se mira en cada turno** (2026-12-12): `completed` lleva `vram` (`free_mib`, `others_mib`,
  `spilled_mib`; `tools/runtime/salida.cpp`), para el caso de quien abre un juego con el modelo ya cargado:
  el motor no puede impedirlo, pero el cliente puede enterarse. `spilled_mib` es lo que crece la memoria
  compartida del proceso desde `ready`. Medido en el portátil de 8 GB (Windows) con el MiniCPM5 cargado y
  otro proceso que pide 3 GB con `cudaMalloc`: libre pasa de 1.093 a 0 MiB, los demás de 4 a 1.845 y lo
  desalojado de 2 a 66, y al cerrarlo todo vuelve; el decode siguió a 110-117 tok/s porque WDDM desalojó
  al otro proceso, que estaba parado. Con un juego dibujando no se ha medido. Un segundo `helios_runtime`
  no sirve para probarlo: se niega a cargar él solo. Pendiente: pedir el búfer de descompresión del
  prefill al cargar (hay que saber qué matrices se descomprimen; un tamaño mal calculado desperdicia
  cientos de MiB en una tarjeta de 8 GB).
- **El cierre del razonamiento también se busca en el texto** (2026-12-20, rama `cierre-razonamiento`):
  Hex vio con el MiniCPM5 15B, en modo agente y en un turno largo con herramientas, la respuesta cortada a
  media palabra y seguida de la frase del límite de razonamiento («El proyecto es una aplicación Java c I
  have reached my thinking limit…»). Esa frase solo sale a la vista por la rama `inline_think` del turno
  (`generation.thinking_open`), así que el motor seguía dando el razonamiento por abierto mientras el modelo
  ya contestaba. En el tokenizer de MiniCPM5 `</think>` es un token añadido que no es especial, y el modelo
  puede escribirlo con trozos corrientes; el motor solo miraba el id. Ahora `ThinkCloseText`
  (`src/tokenizer/think_close_text.hpp`) mira además el texto de los tokens, en las dos ramas (`inline_think` e
  `in_think`), y el registro dice «razonamiento cerrado por el texto de la marca» cuando actúa.
  `ThinkCloseTest` lo prueba sin modelo. Con el Qwen4 hq3, razonando con presupuesto de 48 y de 1.500, todo
  sigue igual y no actúa. **Sin reproducir el fallo** (en este equipo no está el MiniCPM5): que la causa sea
  esa es una hipótesis; si el modelo no escribe ningún cierre, esto no lo arregla.
- **Gemma 4: su razonamiento cuenta y tiene presupuesto** (2026-12-20):
  Hex vio que todas las peticiones de Gemma decían «0 pensando» y que el 26B razonó 4 × 1.024 tokens seguidos
  sin escribir nada visible. `finish_graph_model` no fijaba `think_open`/`think_close` en Gemma (había un
  `if (!s.is_gemma4)`), así que ni contaba ni cortaba, tampoco con `thinking_open` (las continuaciones de Hex).
  Ahora se fijan (`<|channel>` y `<channel|>`). En Gemma el razonamiento que abre el modelo sigue a la vista
  (el cliente lo separa por las marcas) y va por la rama `inline_think`; con `max_thinking_tokens` a 0 no se
  toca. De paso, el formato propio sin razonar pone ya en el prompt el canal vacío (`chat_assistant_no_thinking`)
  y la respuesta no empieza con las marcas. Probado con el 26B por `helios_runtime`: continuación abierta con
  tope 40, cortada a los 41 con la frase y el cierre, y la respuesta detrás; con tope 2.000 cierra sola (145
  contados); abriendo el modelo, 2 contados (el 26B apenas razona con esa pregunta). Sin pasar las pruebas de
  Gemma de CTest (piden el E4B, que no está en este equipo): `SessionIsolationTest` y las del runtime pueden
  notar el cambio del prompt sin razonar.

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
3. Ficheros largos: partidos el 2026-12-07; `FileSizeTest` falla si un fichero
   propio pasa de 700 líneas (ver «Reglas de trabajo»).

Velocidad en dos estados (medido el 2026-12-03 en la RTX 5070 Laptop, Windows):
tras unos 30 s sin trabajo la GPU baja a P4 y la generación token a token no la
saca de ahí (1130 MHz, 39 W, ~52 tok/s con el E4B). Un prefill denso de unos
0,6 s (unos 2.000 tokens) la sube a P0 (2590 MHz, 112 W, ~80 tok/s) y se queda
arriba mientras haya actividad. Con 0,3 s no basta. No es temperatura, límite de
potencia ni el autoajuste de kernels. Al medir velocidad, anota el estado de la
GPU (`nvidia-smi --query-gpu=pstate,clocks.gr,power.draw`) o despiértala antes
con un prompt largo. El usuario lo ha visto también en una 4070 Ti y una
2080 Ti (también en Linux), sin medir aún si es el mismo mecanismo. Arreglo
propuesto y **aplazado por el usuario**: ráfaga densa al empezar un turno si la
GPU está en estado bajo. No implementarlo hasta que lo pida.
