# HELIOS Engine — Héctor

Motor de inferencia local C++/CUDA para modelos HNF. El agente, las herramientas,
el historial y la interfaz React viven en el repositorio `hexos-core`.

**Estado revisado el 2026-09-19; descompresión HQ4.2/HQ5.2 vectorizada validada sobre `93afc47`.**
**Corregidos el 2026-11-12 dos límites caducados: el reparto en dos GPUs y la
comparación de contexto largo.** El resto del documento no se ha vuelto a auditar.
Consulta [estado actual e índice documental](informes/ESTADO_ACTUAL.md) para distinguir
capacidades implementadas, límites y resultados de campañas históricas.

## Qué funciona

- Carga HNFv10 (contenedor de `helios_convert_v10`), tokenizer HTF, detección de
  configuración y construcción del grafo. Solo el 26B MoE está ya en HNFv10. Los HNFv9
  de los demás modelos no cargan: `hnf10 migrate` pasa texto, tokenizer y configuración,
  pero todavía no bloques de visión.
  Hay rutas específicas por arquitectura; no se admite cualquier transformer
  únicamente por reconocer nombres de tensores.
- Texto Gemma 4 E2B/E4B y 12B unified. Qwen3 utiliza la ruta Qwen con Q/K norm.
  La evidencia de modelos y sus límites se detalla en el [estado actual](informes/ESTADO_ACTUAL.md).
- Visión Gemma 4 con torre (E2B/E4B), una imagen por turno, mediante adaptador
  persistente. La visión encoder-free del **12B unified sigue sin estar integrada**.
- Pesos compartidos entre sesiones, KV separado, anillo local Gemma 4,
  reutilización de prefijo textual y decode con CUDA Graphs.
- Reparto de Gemma 4 entre dos GPUs por capas enteras (`src/gemma4_split.*`), con
  el plan decidido antes de cargar pesos y la torre visual en la secundaria cuando
  cabe ahí. Cada tarjeta conserva su CUDA Graph. La segunda da memoria, no
  velocidad: el token avanza en serie.
- Runtime NDJSON con fragmentos `text_delta`, progreso opcional de prefill,
  cancelación dirigida, métricas y capacidad de contexto por sesión.
- Puente `helios_formatted` compatible con clientes antiguos, sin entrega
  progresiva ni orden de cancelación. La ruta nativa actual de Hexos usa NDJSON.

Atención local HD256 con acumuladores compactos: prefill largo del 12B un
14–15 % más corto y del E4B un 10–11 % en la campaña local, frente al kernel
coalescido previo. [Mediciones y límites](informes/PREFILL_COMPACTO_HD256_2026-09-19.md).

Descompresión HQ4.2/HQ5.2 con escrituras vectorizadas integrada en el prefill,
sin modificar pesos ni GEMV de decode. [Mediciones y alcance](informes/MATMUL_CUANTIZADO_2026-09-19.md).

## Compilación

Linux, CMake >= 3.18, compilador C++17 y CUDA Toolkit compatible con la GPU.
La campaña local del 19 de septiembre usa CUDA 13.1 y RTX 4070 Ti.

Desde la raíz de este repositorio:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
ctest --test-dir build --output-on-failure -j 1
```

Dos pruebas usan modelos que no viven en el repositorio y se saltan si no los
encuentran: `Gemma4VisionRunner26BTest` (`-DHELIOS_26B_VISION_HNF=...`) y
`ServerEndToEndTest`, que arranca `helios_server` sin modelo y repasa por HTTP la
carga, el contexto, los turnos, el streaming y el recorte
(`-DHELIOS_SERVER_TEST_HNF=<un Gemma 4 pequeño>.hnf`). Esta última carga el modelo
en la GPU: no convive con otro servidor que ya tenga uno cargado.

### Windows (experimental, sin certificar)

Requiere Visual Studio 2022 con el workload de C++ (`nvcc` solo admite `cl.exe`),
CUDA Toolkit y Ninja. Desde «x64 Native Tools Command Prompt for VS 2022»:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure -j 1
```

La configuración descarga xxHash 0.8.3 (fijado por commit) y usa un CRC-32
propio en lugar de zlib; con `-DHELIOS_SYSTEM_DEPS=ON` busca las de vcpkg.
Las tablas de embeddings que solo se consultan por filas van a RAM anclada en
los dos sistemas (`HELIOS_EMBED_IN_RAM=0` las deja en VRAM). `HELIOS_EMBED_MMAP`
depende del acceso de CUDA a memoria paginable, que solo ofrece el driver de
Linux: en Windows recae en esa misma RAM anclada. La torre de visión
se queda en RAM en los dos sistemas (`HELIOS_VISION_MMAP=0` la sube entera a
VRAM): en Windows es un mapeo corriente del que se copia cada fase. El
puente con HexOS queda desactivado. Lo dependiente del sistema está en
`src/platform.*`.

Por defecto se compila solo para la gráfica de la máquina
(`HELIOS_CUDA_ARCHITECTURES=native`). Para un binario que sirva en varias
generaciones se pasa la lista: 75 es RTX 2000, 86 RTX 3000, 89 RTX 4000 y 120
RTX 5000 (CUDA 13 no admite nada anterior a 75).

```bat
cmake -S . -B build-portable -G Ninja -DCMAKE_BUILD_TYPE=Release "-DHELIOS_CUDA_ARCHITECTURES=75;86;89;120"
cmake --build build-portable --target helios_server helios_runtime
```

Para repartirlo en Windows van junto al ejecutable `cublas64_13.dll` y
`cublasLt64_13.dll` (de `bin\x64` del CUDA Toolkit) y el runtime de Visual C++
(`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`); el equipo de destino
solo necesita un driver de NVIDIA que admita CUDA 13. Compilado y probado así
en una RTX 5070 (2026-12-03); en las series 2000, 3000 y 4000 está sin probar.
En Linux el binario sigue atado al procesador que compila (`-march=native`).

Los binarios con pesos reales requieren además un HNF; no todos forman parte
de CTest.

## Entradas de uso

```bash
# Capacidades del HNF sin cargar pesos ni crear contexto CUDA
build/helios_model_probe --json /ruta/modelo.hnf

# Chat de terminal heredado (bucle propio, sin lo nuevo de InferenceSession)
build/helios_chat /ruta/modelo.hnf

# Servicio de inferencia por stdin/stdout NDJSON
build/helios_runtime --model /ruta/modelo.hnf --ctx 16384|auto [--ctx-max N] --temp 0

# Servidor HTTP local con página de chat: abrir http://localhost:8080
build/helios_server [--model /ruta/modelo.hnf] [--models-dir carpeta] [--ctx auto|N] [--ctx-max 32768] --port 8080 [--web]
```

`helios_server` (experimental) sirve una página de chat con texto e imagen y
`POST /v1/chat/completions` compatible con OpenAI, con o sin `stream`. No tiene
dependencias externas ni autenticación: escucha en `127.0.0.1` y rechaza
peticiones con `Host` u `Origin` que no sean locales. Guarda una sola
conversación en el KV; si la petición trae como prefijo lo que el KV ya
contiene, solo procesa los mensajes nuevos, y si no, lo vacía. Las imágenes
llegan en una URL `data:`: PNG o JPEG en base64, como los envían los clientes
de OpenAI (se decodifican con `third_party/stb_image.h`), o píxeles RGB8
(`data:image/x-rgb8;width=W;height=H;base64,...`), que es lo que envía la
página. No descarga imágenes de URLs http. Una imagen por turno.

Con `--web` (solo Gemma 4) el modelo puede buscar en la web y leer páginas
públicas: `web_search` y `web_read`, en [tools/web_tools.hpp](tools/web_tools.hpp).
Se activan por petición con `"web_tools": true` (la casilla «Buscar en la web»
de la página); el servidor ejecuta las llamadas y avisa de cada una en el campo
`tool_event` del stream. La descarga la hace el ejecutable `curl` del sistema
y la búsqueda sale a DuckDuckGo: con `--web` las consultas del modelo salen de
la máquina. Solo http/https en los puertos 80 y 443, nunca hacia direcciones
locales o privadas, con tamaño y tiempo acotados. El campo `tools` de OpenAI
(herramientas que ejecuta el cliente) no está implementado.

El botón «Ajustes» de la página abre un panel con los `.hnf` de la carpeta de modelos y el contexto, la
temperatura y el máximo de tokens, el monitoreo (VRAM, RAM del proceso, KV y
cifras de la última respuesta; `GET /monitor`) y el idioma (español o inglés). Cargar otro modelo
(`POST /models/load`) suelta el actual y vacía la conversación. Todavía no
descarga modelos: no hay HNF publicados.

`--model` es opcional. Sin él el servidor arranca vacío, la página abre Ajustes
y el modelo se elige allí. La carpeta de modelos es, por orden, la de
`--models-dir`, la del modelo de arranque o `models` junto al ejecutable (se
crea si falta). En Windows, sin ningún argumento (doble clic) abre además la
página en una ventana propia: Edge o Chrome en modo aplicación, con un perfil
aparte en `%LOCALAPPDATA%\Helios\ventana` y sin extensiones. Cerrar esa ventana
apaga el servidor. Si no hay ninguno de los dos se abre el navegador por
defecto, y si algo falla al arrancar la consola se queda abierta para leer el
mensaje. Con argumentos no abre nada: sigue siendo un servidor.

El contexto es automático por defecto (`--ctx auto`): al cargar, el motor mide
la VRAM libre con los pesos ya dentro y elige el mayor que cabe, hasta
`--ctx-max` (32768 en el servidor) y el máximo del modelo. Un modelo que no
cabe entero (repartido o con caché de expertos, como el 26B en 8 GB) se queda
en 8192 como mucho, porque ahí cada token de KV quita sitio a los pesos.
`--ctx N` lo fija. Se cambia también en Ajustes o con
`POST /models/load {"ctx": "auto" | N}`; como el KV se reserva al cargar,
cambiarlo recarga el modelo y vacía la conversación.

Cuando la conversación llena el contexto, el servidor descarta los mensajes más
antiguos (nunca el de sistema) hasta dejarla en media ventana, reprocesa el
resto y sigue; lo anuncia en `trimmed_messages`. Si aun así una respuesta se
corta por falta de sitio, `context_full` va a `true`. La página avisa de las
dos cosas y pinta el contador en naranja a partir del 85 %.

Hexos usa `helios_runtime` a través de su agente Python. No confundir
`helios_chat`, `helios_formatted`, `helios_runtime`, `helios_server` y los dos
backends HTTP de Hexos.

El [contrato NDJSON](tools/RUNTIME_PROTOCOL.md) describe peticiones, eventos,
KV y cancelación. El lanzador del agente está en `hexos-core/runtime/run-helios-native`.

## Cuantización y memoria

Los tipos compactos registrados incluyen HQ31K, HQ41K, HQ51K, HQ42K, HQ52K y
HQ62K. Las formas y bytes reales están en [dtype.cpp](src/dtype.cpp); el nombre
no indica el tamaño completo del HNF ni todos sus metadatos. HQ62K está
**descartado** desde el 2026-11-02 y solo se lee en HNF antiguos, como lookup de
embeddings. Lo sustituye HQ8K, que es la parte densa del 26B MoE. HQ42K/HQ52K se
usan en el 12B probado. Qué formatos valen: `helios_convert_v10/docs/HQS_FORMATOS.md`.
El conversor produce los pesos; Héctor los consume.

El prefill cuantizado puede descuantizar a FP16 y usar cuBLAS; no todas las
rutas mantienen cada operación fusionada. El KV y el scratch se reservan según
arquitectura/capacidad; las sesiones auxiliares se crean bajo demanda en los
clientes documentados. Varias sesiones comparten pesos y recursos de trabajo,
pero ejecutan inferencia en serie.

## Evidencia reciente

- [Cancelación, progreso y conexión con Hexos](informes/CANCELACION_RECURSOS_2026-09-19.md).
- [KV y CUDA Graphs](informes/OPTIMIZACION_KV_GRAFOS_2026-09-19.md).
- [Atención de decode](informes/OPTIMIZACION_ATENCION_2026-09-19.md).
- [Atención de prefill](informes/OPTIMIZACION_PREFILL_2026-09-19.md) y
  [regresión E4B](informes/OPTIMIZACION_PREFILL_E4B_2026-09-19.md).
- [Perfil y siguientes prioridades](informes/REVISION_ARQUITECTURA_ACTUAL_2026-09-19.md).

Los tiempos pertenecen al modelo, GPU, contexto y revisión de cada informe.
No se extrapolan como rendimiento garantizado ni como certificación de todas
las familias.

## Límites vigentes

Sin tensor parallelism ni continuous batching: el reparto entre dos GPUs existe,
pero es por capas enteras y no acelera un token. El E2B/E4B no reparte texto
—sus últimas capas leen el KV de capas anteriores—, aunque su torre visual sí
puede ir a la secundaria. Sin importación directa
de GGUF/safetensors: se requiere conversión a HNF. Audio y vídeo no tienen un
adaptador de inferencia operativo documentado. No hay soporte Windows certificado.
Cancelar no interrumpe un kernel CUDA a mitad de ejecución ni el interior del
preprocesado/encoder visual. Quedan optimizaciones numéricas de prefill y decode;
mostrar texto progresivo no aumenta por sí mismo los tokens/s.

## Código principal

- `src/inference_session.*`: modelo compartido, sesiones, KV y generación.
- `src/graph_builder.*`, `src/gemma4_kv_cache.hpp`: grafos y caché por arquitectura.
- `src/hnf_loader.*`, `src/htf_tokenizer.*`: pesos, metadatos y tokenizer.
- `src/model_capabilities.*`, `src/multimodal_adapter.*`: capacidades y adaptación visual.
- `kernels/`: operaciones CUDA, atención y multiplicaciones cuantizadas.
- `tools/helios_server.*`: servidor HTTP local y su página.
- `tools/helios_runtime.cpp`: frontera NDJSON.
- `tools/`: además, herramientas de inspección, volcado y calibración.
- `tests/`: todas las pruebas, también las que no entran en CTest.
- `informes/`: evidencia fechada, planes y notas de diseño. Empieza por
  [el estado actual](informes/ESTADO_ACTUAL.md).
- `heredado/`: el asistente de terminal antiguo (`helios_chat`, su política CK y
  sus scripts de calibración) y `helios_formatted`. Se siguen compilando, pero
  llevan su propia ruta de generación y no reciben lo nuevo; no partir de ellos.
  Detalle en [heredado/README.md](heredado/README.md).

## Licencia

MIT.
