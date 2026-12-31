# Contrato operativo de helios_runtime (NDJSON)

Revisado el 2026-12-25 contra `tools/helios_runtime.cpp`, `tools/runtime/` e
`src/inference/inference_session_turn.cpp`. `ready.protocol` sigue siendo **2**;
los eventos/campos opt-in posteriores amplían el contrato inicial.

## Transporte y sesiones

Una petición JSON por línea en stdin, un evento JSON por línea en stdout;
stderr contiene diagnóstico. Cada petición del cliente lleva un `request_id`
único. El proceso no ofrece HTTP. Un `attachment` añade bytes RGB8 (o RGBA8) después de
su cabecera y un salto de línea; el escritor debe enviar el frame sin intercalar
otras peticiones. Un salto de línea tras el payload es opcional: el runtime ya
no lo espera (antes se quedaba esperándolo y el adjunto no se confirmaba).

Si el modelo no carga, `ready` no llega: sale una sola línea,
`{"type":"load_failed","message":…}`, y el proceso termina con código 1 (desde el
2026-12-14; antes no salía nada por stdout). El mismo motivo sigue yendo a stderr como
`[runtime] no pude cargar el modelo: …`. Si lo que falla es la sesión por defecto, ya con
`ready` enviado, llega un `error: session_unavailable` con `request_id` vacío y también
termina con código 1.

`ready` anuncia arquitectura, `max_seq_len`, `multimodal` y `vision_adapter`.
`vision_dropped: true` dice que el HNF trae visión pero en esta carga no cupo en la VRAM:
no es que el modelo no vea, es que hay que liberar memoria y volver a cargarlo.
`bos_token` y `eos_token` son el token inicial y el final que declara el tokenizer del
HNF, en texto (`"<bos>"`), o `null` si no los declara: son los valores que la plantilla
espera en sus variables del mismo nombre. Un `ready` sin esos campos es de un runtime
anterior a este cambio (2026-12-04).
`thinking` son las marcas entre las que el modelo razona antes de contestar, tal como
están en el tokenizer del HNF: `{"open": "<think>", "close": "</think>"}` (o las de canal
de Gemma 4, `<|channel>` y `<channel|>`; `open` puede ser `null`), o `null` si el modelo
no razona. Son para el cliente, que separa con ellas el razonamiento de la respuesta en
el texto que recibe; el motor no cambia por anunciarlas. En Muse Glimmer no son un token cada una:
`open` es el final de la cabecera del mensaje que el modelo se escribe a sí mismo
(` to=self<|message|>`) y `close`, el fin de ese mensaje (`<|eom|>`).
`tools` dice cómo llama el modelo a herramientas, sacado de la plantilla y del tokenizer
del HNF, o `null` si su plantilla no sabe ofrecérselas (2026-12-05):

```json
"tools": {"syntax": "gemma4",
          "call": {"open": "<|tool_call>", "close": "<tool_call|>"},
          "response": {"open": "<|tool_response>", "close": "<tool_response|>"}}
```

`syntax` es cómo van el nombre y los argumentos entre las marcas de `call`:
`gemma4` (`call:nombre{clave:<|"|>texto<|"|>,n:3}`), `json`
(`{"name": "nombre", "arguments": {…}}`, Qwen 2.5 y 3) o `qwen_xml`
(`<function=nombre><parameter=clave>valor</parameter></function>`, Qwen 3.5 y
Qwen3-Coder y Qwen4) o `minicpm_xml` (MiniCPM5: `call` es `<function` … `</function>` y la
llamada entera, `<function name="nombre"><param name="clave">valor</param></function>`, sin
envoltorio; varias van una tras otra y un valor con `<`, `&` o saltos de línea va en
`<![CDATA[…]]>`) o `atem_xml` (Muse Glimmer: entre las marcas de `call`,
`<atem:invoke name="nombre"><atem:parameter name="clave">valor</atem:parameter></atem:invoke>`, y el
resultado vuelve en un turno `tool`). Las marcas de `call` son tokens del modelo, menos en
`atem_xml`, donde son texto corriente y no valen como `stop_tokens`; `response` es `null`
si las suyas no lo son o la plantilla no las escribe (el Qwen4 pone los resultados en
un turno `tool`). Las herramientas se declaran con el campo `tools` de la propia
plantilla, el prompt se envía preformateado y, si el modelo escribe la marca de
apertura de la respuesta justo tras la llamada (Gemma 4), el cliente la pone en
`stop_tokens` para cortar ahí. El motor no ejecuta herramientas ni cambia por
anunciarlo. Un `ready` sin `tools` es de un runtime anterior.
`chat` son las marcas con las que el motor formatea la conversación cuando no llega
preformateada (2026-12-07). Salen de las propiedades `chat_*` del HNF y, si el fichero
no las trae, de las de su familia (Gemma 4 o Qwen3.5):

```json
"chat": {"turn_open": "<|im_start|>", "turn_close": "<|im_end|>", "assistant_role": "assistant",
         "assistant_thinking": "<think>\n", "assistant_no_thinking": "<think>\n\n</think>\n\n",
         "system_thinking": null, "system_no_thinking": null,
         "image": "<|vision_start|><|image_pad|><|vision_end|>", "audio": null}
```

Un turno es `turn_open` + rol + `\n` + contenido + `turn_close` + `\n`; la respuesta
empieza con `turn_open` + `assistant_role` + `\n` y `assistant_thinking` o
`assistant_no_thinking`, según haya presupuesto para pensar. `system_*`, si no es `null`,
es un turno `system` al principio de la conversación (el Qwen4). `image` y `audio` son lo
que el prompt lleva en el sitio de cada adjunto, o `null` si esta carga no los admite.
Sirven para quien escribe el prompt sin la plantilla Jinja; Gemma 4 tiene además reglas
que las marcas no recogen (el `system` solo al principio). Un `ready` sin `chat` es de un
runtime anterior.
`chat_template_bytes` es el tamaño de la plantilla Jinja que viaja en el HNF (0 si
no trae). La petición `chat_template` la devuelve byte a byte en el campo
`chat_template` de su `result`. El motor no la interpreta: es para que el cliente
formatee con la plantilla del propio modelo y envíe el prompt con
`generation.preformatted=true`, sin llevar un fichero aparte.
La sesión predeterminada es `"0"`. Se pueden abrir otras sesiones sobre los
mismos pesos; solo una genera a la vez. Hay eventos de sesión sin `request_id`
(`session_opened`, `session_closed`, `session_paused`), distintos de los terminales.

| Petición | Campos adicionales | Terminal |
|---|---|---|
| `turn` | `session`, `messages`, `attachment_ids`, `generation` | `completed` o `error` |
| `session_open` | `session`, `max_seq_len` opcional | `result` o `error` |
| `session_close` | `session` (no se elimina `0`) | `result` o `error` |
| `reset`, `status` | `session` opcional | `result` o `error` |
| `chat_template` | — | `result` con `chat_template`, o `error: no_chat_template` |
| `attachment` | `kind: rgb8` o `rgba8`, `width`, `height`, `stride`, `bytes` + payload; o `kind: pcm_f32`, `sample_rate`, `channels: 1`, `bytes` + payload | `result` o `error` |
| `attachment_drop` | `attachment_id` | `result`; eliminación idempotente |
| `cancel` | `target`: ID de turno activo | `result` o `error: not_active` |
| `shutdown` | `immediate` opcional | `result` y cierre |

Solo `session_open` y `turn` abren una sesión que no existe. `status`, `reset`,
`chat_template` y `session_close` sobre una sesión desconocida devuelven
`unknown_session` sin reservarle un KV (desde el 2026-12-14; antes la abrían). `shutdown`
apaga siempre, nombre la sesión que nombre.

`shutdown` espera su turno en la cola: quien manda varias peticiones seguidas y un
`shutdown` al final recibe todas las respuestas antes del cierre, y un turno a medias se
termina de generar. Con `"immediate": true` (desde el 2026-12-14) no espera: el turno en
curso se cancela y acaba con `finish_reason: "cancelled"`, lo que estuviera en la cola se
contesta con `error: shutting_down` sin atenderlo, y después llegan el `result` del
`shutdown` y el cierre. Un runtime anterior ignora el campo y apaga como siempre.

La capacidad al abrir una sesión debe ser un entero positivo, no mayor que la
del modelo; cambiarla en una sesión existente devuelve `session_exists`.
Los estados de sesión informan su capacidad real, no siempre la global.

En Gemma 4, una sesión distinta de `"0"` usa los anillos de la ventana deslizante
de `"0"` en vez de reservar los suyos (salvo con `HELIOS_ANILLO_PROPIO`). El
runtime guarda en RAM los de `"0"` antes de cada turno de la otra sesión y los
devuelve al acabar; la otra sesión guarda también los suyos y los recupera en su
turno siguiente, así que las dos conservan su KV y siguen reaprovechando prefijo.
Antes la otra sesión se vaciaba en cada turno: con el Gemma 4 26B el extractor de
memoria de Hex no reaprovechaba nada; medido el 2026-12-07, el segundo extracto
reaprovecha 328 tokens y pasa de unos 13 s a unos 7 s.

## Turnos y prefijos

```json
{"type":"turn","request_id":"r1","session":"0","messages":[{"role":"user","content":"Hola"}],"generation":{"temperature":0,"max_visible_tokens":128,"max_thinking_tokens":0,"prefill_progress":true}}
```

Normalmente `messages` contiene mensajes nuevos y el motor aplica su formato, con las
marcas que trae el HNF (propiedades `chat_*`; sin ellas, las de la familia Qwen3.5).
En la familia Qwen, con `max_thinking_tokens` a 0 el motor cierra el pensamiento en el
prompt como la plantilla del modelo sin razonar (`<think>\n\n</think>\n\n` en el 3.5/3.6,
`<think></think>` en el Qwen4); con presupuesto, el 3.5/3.6 convertido antes de esas
marcas deja que el modelo lo abra, y el Qwen4 lo deja abierto y el turno empieza
pensando. El Qwen4 empieza además la conversación con un `system` que dice cuánto razonar
(«Reasoning effort is set to off.» sin presupuesto, «… high.» con él), como su codificador
de referencia.
El muestreo de un turno va en `generation`, todo opcional:

| Campo | Qué es | Si falta o vale 0 |
|---|---|---|
| `temperature` | 0 elige siempre lo más probable (el 0 sí se respeta) | si falta, la de `--temp` y, sin él, la del modelo |
| `top_k` | solo se elige entre los `top_k` más probables; de 1 a 64 | el del modelo |
| `top_p` | de esos, los que suman esa probabilidad; de 0 a 1 | el del modelo |
| `repetition_penalty` | más de 1 frena lo ya dicho en la ventana reciente | la del modelo |

Un `top_k` mayor que 64 se recorta a 64: es el tamaño de la lista de candidatos del
muestreador. Con `temperature` 0 no cuentan `top_k` ni `top_p`. Lo pedido vale para
ese turno: el siguiente que no lo mande vuelve a lo del modelo. Un runtime anterior al
2026-12-12 ignora los tres últimos sin dar error.

Lo «del modelo» es lo que recomienda su fabricante, que viaja en el HNF (propiedades
`sampling_*`), y `ready` lo anuncia en `sampling`:

```json
"sampling": {"from_model": true, "temperature": 1, "top_k": 20, "top_p": 0.95, "repetition_penalty": 1,
             "no_thinking": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1}}
```

`no_thinking` son los de los turnos sin razonamiento (`max_thinking_tokens` 0 y sin
`thinking_open`); los demás van con los otros. Lo que el HNF no trae es del motor:
temperatura 0,7, `top_k` 50 y `top_p` 0,9 (64 y 0,95 en Gemma 4), sin penalización; con
`from_model` a `false`, todo. `--temp`, `HELIOS_TOPK`, `HELIOS_TOPP` y `HELIOS_REP` mandan
sobre el HNF. Un runtime anterior al 2026-12-23 no anuncia `sampling` ni lee el del HNF.

`loras` son las LoRA de la cabeza que están puestas (2026-12-29), o `[]`:

```json
"loras": [{"name": "Multilingual Fix", "from_model": true, "rank": 37}, {"name": "mi-lora", "from_model": false, "rank": 8}]
```

La que viaja en el HNF (`from_model`) se carga sola. Las demás son las de `--lora <carpeta>`, una carpeta de
adaptador PEFT, que se puede repetir: se suman a la del HNF y valen para todo el proceso. Si una no es de este modelo, toca
algo más que la cabeza o usa algo que el motor no aplica, sale `load_failed` con el motivo antes de cargar
los pesos. Gemma 4 e Inkling 2 no admiten ninguna: con `--lora` no cargan, y la que traiga su HNF no se aplica.
Los modos imagen y vídeo rechazan `--lora` (en vídeo van en cada petición) y no anuncian `loras`.

`generation.greedy_after_tokens` es una lista de tokens: en cuanto la generación emite
uno, el resto del turno se muestrea a temperatura 0. Sirve para conversar con temperatura
y que una llamada a herramienta salga exacta. Un token que el modelo no tiene es un error
`invalid_greedy_token`.

Con `generation.preformatted=true` se exige un único mensaje cuyo contenido ya
es el prompt formateado. El cliente puede reenviar su prompt completo con
`reuse_prefix=true`; se reutiliza solo la parte válida que coincide con el KV.
Si por eso relee 64 tokens o más de los que tenía, el registro (stderr) lleva una línea
`[prompt]` con el puesto donde cambia y unos tokens de antes y de ahora. Es texto de la
conversación: `HELIOS_REGISTRO_PROMPT=0` la quita.
`close_turn=false` evita añadir automáticamente el cierre. `stop_tokens` es una
lista de tokens especiales existentes; un token desconocido se rechaza.
Estas opciones permiten que Hexos aplique la plantilla oficial y su catálogo.

Con capas de atención lineal (familia Qwen3.5) el estado recurrente no se puede
recortar a cualquier puesto: el runtime vuelve a la copia más cercana por debajo
de donde el prompt deja de coincidir y procesa de nuevo desde ahí, así que
`prefill_reused` puede quedar por debajo de lo que coincide. Hay copia al
principio de cada turno, al final de su prompt, antes de cada uno de los tres
últimos comienzos de turno del prompt (`<|im_start|>`), justo antes de la marca de
pensamiento con la que acaba el prompt (`<think>\n`, o `<think>\n\n</think>\n\n`
sin pensar) y, en una respuesta cortada por `max_tokens`, antes de su último
token. La plantilla del Qwen 3.5 y 3.6 quita el razonamiento de los turnos ya
contestados, así que el turno siguiente se aparta justo en esa marca. Medido el
2026-12-05 con el Qwen 3.6 35B y su plantilla: el turno siguiente reaprovecha
hasta la marca del anterior (antes, nada) y seguir una respuesta cortada procesa
un token (antes, todo el tramo). Las copias en los comienzos de turno sirven a
quien manda las mismas instrucciones con otro mensaje cada vez, como el
extractor de memoria de Hex en su sesión de fondo: medido el 2026-12-07 con el
Qwen 3.5 9B y el 3.6 35B, el segundo extracto reaprovecha las instrucciones
(323 tokens) y procesa unos 30 (antes, 0 y unos 360; en el 35B, de 16,8 s a 6,6 s).
Si la conversación empieza con turnos `system`, hay además copia al final de
ellos, y esa no se desaloja aunque detrás pasen muchos turnos (2026-12-21): un
cliente que, con el contexto lleno, suelta los turnos más antiguos y reenvía las
instrucciones con los últimos reaprovecha las instrucciones (antes, nada).

## Eventos y campos

Cuando se solicita `prefill_progress`, se emite `turn_started` después de activar
el ID y `prefill_progress` entre tandas, con `processed_tokens`, `total_tokens`
y `ms`. El total excluye prefijo reutilizado. `prefill` final precede al texto
cuando hubo procesamiento; una cancelación previa no inventa ese evento.

Mientras el modelo piensa fuera del texto visible llega, cada 16 tokens,
`{"type":"thinking","request_id":…,"tokens":N}` con los que lleva. Con
`generation.thinking_open` el cliente avisa de que su prompt preformateado deja abierto el
pensamiento: ese razonamiento sale por `text_delta`, pero cuenta contra `max_thinking_tokens`.

En Gemma 4 el modelo abre el razonamiento él mismo (`<|channel>thought` … `<channel|>`) y esas marcas
van en el texto, por `text_delta`: el cliente lo separa con `ready.thinking`. Con `max_thinking_tokens`
mayor que 0 ese razonamiento también cuenta (`usage.thinking_tokens`) y se corta al agotarlo, lo abra el
modelo o venga abierto en el prompt con `thinking_open`. Al cortar, el motor escribe una frase de cierre
y la marca que cierra, las dos en el texto.

Muse Glimmer contesta con varios mensajes, cada uno con su destinatario (`self`, `commentary`, `user` o una
herramienta). El motor no pasa sus cabeceras al texto y separa con una línea en blanco los mensajes que
entrega. El razonamiento (`self`) va en el texto entre las marcas de `ready.thinking` si el prompt viene
preformateado, y oculto si lo escribe el motor. Al agotar `max_thinking_tokens` se cierra ese mensaje y el
modelo elige a quién escribe el siguiente. El formato del motor es el de su plantilla sin fecha ni
herramientas; `ready.chat` no recoge todo lo que escribe: para lo demás, la plantilla del HNF.

`text_delta.text` contiene fragmentos, no necesariamente un token cada uno.
**En modo preformateado puede contener marcadores y contenido de canales del
modelo.** El adaptador nativo de Hexos filtra pensamiento y sintaxis de herramientas
antes de publicar la vista provisional. No prometer que todo `text_delta` es
texto listo para mostrar por el mero nombre del evento.

`completed` incluye:

- `visible_text`: concatenación de los fragmentos emitidos por el runtime.
- `finish_reason`: `eos`, `max_tokens`, `stop`, `cancelled` o `context_full`.
- `usage`: `prefill_tokens`, `prefill_reused`, `generated_tokens`, `thinking_tokens`.
- `timings`: `prefill_ms`, `queue_ms`, `first_token_ms`, `decode_ms`, `tokens_per_second`.
  `first_token_ms=-1` si no hubo fragmento; incluye espera desde la llamada.
- `draft`: solo si el modelo genera con borrador (Muse Glimmer): `steps`, los pasos en que se comprobaron varios
  tokens a la vez, y `ahead`, los tokens que salieron de ellos sin calcular nada más. El texto es el del
  modelo; el borrador solo cambia la velocidad.
- `model_state`: `cache_position_before`, `cache_position`, `max_seq_len`.
- `vram`: la tarjeta al acabar el turno, en MiB, para saber si otro programa le ha quitado
  sitio al modelo después de cargarlo. `free_mib`, lo que no usa nadie; `others_mib`, lo que
  ocupan otros procesos (0 en Linux o si no se sabe); `spilled_mib`, lo que la memoria
  compartida de este proceso ha crecido desde `ready`. En Windows un `spilled_mib` de cientos
  de MiB quiere decir que WDDM ha pasado parte del modelo a la RAM y que va mucho más lento
  de lo normal sin dar error: se arregla cerrando el otro programa o recargando el modelo,
  que se planifica otra vez con la VRAM que quede. En Linux es siempre 0: allí la VRAM que
  falta da un error. Un runtime anterior al 2026-12-12 no lo manda.

Un error posterior a texto incluye también el parcial y métricas. Errores de
lector, como `not_active`, pueden usar estado cero porque no inspeccionan el KV.
Los clientes no deben inferir el contexto a partir del número de caracteres.

Códigos de `error`:

| Código | Cuándo |
|---|---|
| `malformed_json` | la línea no es JSON; llega con `request_id` vacío |
| `unknown_request` | `type` que el runtime no conoce |
| `shutting_down` | la petición estaba en la cola cuando llegó un `shutdown` con `immediate` |
| `unknown_session` | consulta, vaciado o cierre de una sesión que no existe |
| `session_unavailable` | no se pudo abrir la sesión (normalmente, falta VRAM para su KV) |
| `session_exists` | `session_open` con otra capacidad sobre una sesión abierta |
| `session_undeletable` | `session_close` de la sesión `"0"` |
| `invalid_context` | `max_seq_len` fuera de rango en `session_open` |
| `invalid_attachment`, `unknown_attachment`, `unsupported_attachment`, `mixed_attachments` | el adjunto no cuadra, no existe, el modelo no lo admite, o el turno mezcla imagen y audio |
| `image_marker_mismatch` | marcadores del prompt y adjuntos del turno no coinciden |
| `attachment_prefill_failed` | el adaptador no pudo procesar el adjunto; el KV de la sesión se vacía |
| `context_full` | el turno no cabe en lo que queda de contexto; con adjuntos se mide otra vez tras cada uno |
| `empty_turn`, `unsupported_role_sequence`, `invalid_preformatted`, `invalid_stop_token`, `invalid_greedy_token` | la petición de turno está mal formada |
| `not_active` | `cancel` de un turno que no es el activo |
| `no_chat_template` | el HNF no trae plantilla |
| `engine_failure` | fallo del motor durante el turno; el mensaje dice cuál |

## Cancelación y KV

`cancel` apunta al turno activo, no a cualquier petición en cola. Si llega antes
se rechaza; un cliente puede volver a enviarlo al recibir `turn_started`.
La confirmación indica si se aplicó, y el turno termina por separado.

Se comprueba cancelación antes de tokenizar, al esperar el modelo, entre tandas
de prefill y antes/durante decode. No se interrumpe un kernel ya lanzado ni el
interior del adaptador visual. Durante prefill se retrocede al inicio efectivo;
si el anillo perdió esa ventana, se vacía el KV. Durante decode se conserva lo
generado. La reutilización de un prefijo también puede reducir posición.
Por eso es incorrecto exigir que el KV solo disminuya por `reset` o por un evento
`context_compacted`: **este runtime no emite `context_compacted`**.

## Adjuntos

RGB8 requiere dimensiones positivas, `stride >= width*3`, `bytes == stride*height`
y tamaño máximo de 300 MiB en esta frontera. RGBA8 (desde el 2026-12-06), lo mismo con
`stride >= width*4`. Un modelo de texto recibe un RGBA8 compuesto sobre blanco, como el
`convert_to_rgb` de transformers; en modo imagen, hex-image usa el alfa (abajo). Los límites HTTP/Python pueden ser
menores. Un adjunto que pasa del tope se rechaza con `invalid_attachment` y sus bytes se
descartan, así que hay que mandarlos igual; si la entrada se corta antes de completar
`bytes`, también se rechaza (las dos cosas desde el 2026-12-14). El audio (`pcm_f32`) es
mono en float32, `bytes` múltiplo de 4, y el adaptador comprueba que `sample_rate` sea
la del modelo. El ID del adjunto es el `request_id` de su subida. Tras uso correcto se
consume; una cancelación sin generación permite reintentar. `attachment_drop`
permite descartarlo explícitamente. La capacidad visual depende del HNF y su
adaptador, no del nombre de archivo.

### Adjuntos y prefijo reaprovechado

Un adjunto procesado se queda en el KV y cuenta para `reuse_prefix`: el prompt
reenviado trae un marcador por imagen (el que ponga la plantilla del modelo) y el
runtime lo empareja con la imagen que ya tiene en ese sitio, sin volver a pedirla.
`attachment_ids` lleva **solo** los adjuntos de los marcadores que quedan fuera del
prefijo reaprovechado, en orden. Así un cliente que formatea puede reenviar la
conversación entera en cada turno también cuando hay imágenes: el primer turno con
la imagen la adjunta; los siguientes, no.

Si el prompt trae marcadores que no están en el KV y no vienen como adjuntos
(sesión nueva, `reset`, un prefijo que ya no coincide), el turno se rechaza con
`image_marker_mismatch` en vez de procesar el marcador como un token cualquiera.
También se rechaza así cuando el número de adjuntos no coincide con el de esos
marcadores. `prefill_reused` cuenta puestos del KV, así que incluye los que ocupa
una imagen reaprovechada.

Un turno puede traer varios adjuntos, en el mismo mensaje o repartidos por la
conversación: el runtime recorre el prompt de marcador en marcador y procesa cada
adjunto en su sitio. Para recuperar las imágenes que el KV ya no tiene basta con
reenviar la conversación entera con todas adjuntas, en un solo turno. Cuando
formatea el runtime (sin `preformatted`), todos los adjuntos van con el mensaje
nuevo, un marcador por cada uno delante del texto.

Antes de este cambio (2026-12-04) un turno con adjunto dejaba el KV sin seguimiento:
el turno preformateado siguiente no reaprovechaba nada y se apilaba entero detrás
de lo que hubiera.

## Modelos de imagen (2026-12-06)

Si el HNF declara `image_family` (`flux2`: FLUX.2 [klein]; `qimage21`: hex-image), el mismo
`helios_runtime --model <hnf>` arranca en modo imagen. `ready` sale enseguida (los pesos se
cargan con la primera imagen) y trae `model.kind: "image"`; el de un modelo de texto,
`kind: "text"` (los runtimes anteriores a este cambio no traen `kind`: es texto). Un cliente
viejo que no lo mire verá `max_seq_len: 0`.

```json
{"type":"ready","protocol":2,"model":{"kind":"image","architecture":"qimage21","max_seq_len":0, …,
 "image":{"default_width":1024,"default_height":1024,"size_multiple":32,"max_pixels":4194304,
          "default_steps":8,"steps_fixed":true,"references":true,"alpha":true}}}
```

| Petición | Campos | Terminal |
|---|---|---|
| `image` | `prompt`, `width`, `height`, `steps`, `seed`, `attachment_ids`, `alpha` (todos opcionales salvo `prompt`) | `image_result` o `error` |
| `attachment`, `attachment_drop`, `cancel`, `status`, `shutdown` | como en texto | como en texto |
| `turn` | — | `error: not_text_model` |

- `width`/`height`: múltiplos de `size_multiple`, de 256 en adelante y hasta `max_pixels` en
  total; 0 o ausentes, el tamaño por defecto (con referencias, el de la última foto). Si no:
  `error: invalid_size`.
- `steps`: 0 o ausente, `default_steps`. Con `steps_fixed` (hex-image Turbo) se ignora.
- `seed`: ausente, el runtime elige una y la devuelve en `image_result.seed` para poder repetir
  la imagen. La misma semilla con el mismo prompt y tamaño da la misma imagen, byte a byte.
- `attachment_ids`: fotos de referencia para editar («hazlo de noche» sobre la imagen anterior:
  se sube la imagen como `attachment` y se pide con su id). Se consumen si la imagen sale; si
  falla o se cancela se pueden reutilizar.
- `alpha: true`: la imagen vuelve en RGBA8 (`kind: "rgba8"`, `stride = width*4`); sin él, RGB8 como
  siempre. `ready.image.alpha` dice si el modelo sabe hacer transparencia: hex-image sí (se pide en
  el prompt, «on a transparent background»); FLUX.2 no, y con `alpha` devuelve el alfa a 255.
  `image_result.transparent` va siempre y dice si el alfa trae algo (más de un píxel de cada mil
  por debajo de 250). El VAE de hex-image no llega a los extremos: el runtime redondea a 255 lo
  que pasa de 251 y a 0 lo que no pasa de 3, así que un fondo transparente es alfa 0 exacto y una
  foto opaca, 255. Un cliente puede pedir siempre el alfa y guardar RGB cuando `transparent` es
  false.
- Referencias con transparencia: se suben como `rgba8`. hex-image hace lo que diffusers: la torre
  de visión las ve sobre blanco y su VAE lee el alfa, así que editar una imagen transparente («hazlo
  azul, sin fondo») la deja transparente si el prompt lo pide. FLUX.2 se queda con los tres
  canales (el `convert("RGB")` de diffusers).
- Progreso: `{"type":"progress","request_id":"i1","phase":"encode|denoise|decode","step":2,"steps":8}`
  al empezar cada fase y tras cada paso del DiT.
- `cancel` con `target` igual al id de la imagen: se para en la siguiente fase o paso; la
  confirmación (`result`) llega antes que el `error: cancelled` de la imagen.
- Resultado, el espejo de `attachment`: una línea y, pegados detrás, `bytes` bytes RGB8 (o RGBA8)
  fila a fila y un salto de línea.

```json
{"type":"image_result","request_id":"i1","width":1024,"height":1024,"kind":"rgb8","stride":3072,
 "transparent":false,"bytes":3145728,"seed":7,"steps":8,"references":0,
 "timings":{"encode_ms":5050,"reference_ms":0,"denoise_ms":13934,"decode_ms":1253,"total_ms":21181},
 "loads":3,"spilled_mib":0}
```

- Errores: `insufficient_vram` (no cabe ni repartiendo las piezas; el mensaje dice cuánto pide y
  cuánto hay libre), `image_failed`, `unknown_attachment`, `invalid_size`, `cancelled`.
  `spilled_mib > 0` en un resultado dice que Windows tuvo que poner memoria de la tarjeta en la
  RAM y la imagen fue mucho más lenta: hay otro programa ocupando la VRAM.
- El modelo de texto y el de imagen son procesos distintos. En una tarjeta de 8 GB no caben los
  dos: el cliente cierra (`shutdown`) el de texto antes de generar y lo vuelve a abrir después.

Medido en una RTX 5070 Laptop de 8 GB, 1024²: hex-image 21 s la primera imagen (con la carga) y
11 s las siguientes; FLUX.2 [klein] 13 s y 5,7 s; edición con una referencia, 17 s y 9 s.

## Modelos de vídeo (2026-12-25)

Si el HNF declara `video_family` (`wan22`: Wan 2.2 A14B en 4 pasos, el T2V, solo desde texto, o el I2V, desde una foto y texto), `helios_runtime --model <hnf>`
arranca en modo vídeo, que funciona como el de imagen: `ready` sale enseguida, con `model.kind: "video"`, y
los pesos se leen con el primer vídeo. Un runtime anterior a este cambio no sabe abrir estos HNF.

```json
{"type":"ready","protocol":2,"model":{"kind":"video","architecture":"wan22","max_seq_len":0, …,
 "video":{"default_width":832,"default_height":480,"default_frames":81,"fps":16,"size_multiple":16,
          "min_size":192,"max_pixels":921600,"frames_multiple":4,"max_frames":81,"default_steps":4,
          "steps_fixed":true,"references":false,"photo_required":false,"loras":true,"max_loras":8}}}
```

| Petición | Campos | Terminal |
|---|---|---|
| `video` | `prompt`, `attachment_ids`, `width`, `height`, `frames`, `seed`, `quality`, `loras` (todos opcionales salvo `prompt` y, si `photo_required`, `attachment_ids`) | `video_result` o `error` |
| `attachment`, `attachment_drop`, `cancel`, `status`, `shutdown` | como en texto | como en texto |
| `turn` | — | `error: not_text_model` |

- `attachment_ids`: con `photo_required` (el I2V), el id de una sola foto (`rgb8` o `rgba8`; lo transparente se ve sobre blanco), que
  será el primer cuadro; el `prompt` dice lo que pasa después: qué hace quien sale y qué hace la cámara. La foto se consume cuando
  el vídeo sale; si se cancela o falla, sigue ahí para reintentar. En el T2V `references` y `photo_required` son `false` y no se admite.
  Con foto, si faltan `width` y `height` el vídeo toma su proporción (entre 1:3 y 3:1) con el área del tamaño por defecto, y si
  falta uno, sale del otro; si se dan los dos, la foto se recorta al centro.
- `width`/`height`: múltiplos de `size_multiple`, de `min_size` en adelante y hasta `max_pixels` en total
  (1280×720 o 720×1280). `frames`: un múltiplo de `frames_multiple` más uno, hasta `max_frames`; la duración es
  `frames / fps`. Lo que falte o sea 0, por defecto. Lo que no cuadre no se redondea: `error: invalid_size`.
- `seed`: entero de 0 a 2^53 − 1; ausente, el runtime elige una y la devuelve. La misma petición con la misma
  semilla da el mismo fichero, byte a byte, en la misma tarjeta.
- `quality`: el del H.264, de 0 a 51; menos es mejor y ocupa más. Por defecto, 19.
- `loras`: LoRA de estilo, movimiento o personaje para este vídeo; el HNF no cambia y cada petición lleva las
  suyas. Se suman en el orden de la lista, cada una con su `strength` (1 si falta, de −10 a 10):

  ```json
  "loras":[{"high":"/ruta/estilo_high.safetensors","low":"/ruta/estilo_low.safetensors","strength":0.8}]
  ```

  Wan 2.2 son dos modelos y sus LoRA van por parejas: `high` es la del mucho ruido y `low` la del poco. Un
  fichero que trae las dos va solo, en `high`. `"-"` en una de las dos deja ese modelo sin LoRA. Las rutas son de
  la máquina donde corre el runtime. Si el fichero no existe, es de otro modelo o trae algo que no se sabe
  aplicar, `error: invalid_lora` con el motivo, casi siempre antes de empezar (se leen las cabeceras; un
  peso no válido sale al cargarla). Las LoRA de velocidad (4 pasos) ya van en el HNF: no se piden.
  Se quedan en la RAM mientras se pidan las mismas; cambiar la fuerza no las relee.
- Progreso: `{"type":"progress","request_id":"v1","phase":"photo|encode|load|denoise|decode","step":1,"steps":4,"fraction":0.41}`.
  `fraction` es lo hecho de la fase, de 0 a 1. En `denoise`, `step` son los pasos acabados, pero hay un aviso por
  bloque (40 por paso, uno cada medio segundo a 480p); en `decode`, uno por cuadro. `photo` solo sale en el I2V, la primera, con un aviso por cuadro latente. `load` solo sale si hay que leer un modelo del disco, y puede
  salir entre dos avisos de `denoise` (si en la RAM no caben los dos, en cada vídeo).
- `cancel`: como en imagen, pero en `denoise` para al acabar el bloque en curso, sin esperar al paso. El
  codificador (unos segundos) y la carga de un modelo no se cortan a medias.
- Resultado: una línea y, pegados detrás, `bytes` bytes de un MP4 (H.264, sin sonido) y un salto de línea.

```json
{"type":"video_result","request_id":"v1","kind":"mp4","width":832,"height":480,"frames":81,"fps":16,
 "bytes":2411724,"seed":7,"steps":4,"loras":1,
 "timings":{"photo_ms":0,"encode_ms":6700,"load_ms":28000,"denoise_ms":72000,"decode_ms":16000,"total_ms":123000},
 "spilled_mib":0}
```

- Errores: `insufficient_vram` e `insufficient_ram` (el mensaje dice cuánto pide y cuánto hay), `invalid_size`,
  `invalid_lora`, `invalid_request` (falta `prompt`, o `seed` o `quality` no valen), `references_unsupported`
  (llegaron `attachment_ids` y el modelo es el T2V), `photo_required` (el I2V sin foto, o con más de una), `unknown_attachment`, `cancelled` y `video_failed`, que es también lo
  que sale en una tarjeta sin NVENC.
- Es otro proceso, como el de imagen: el cliente cierra el modelo de texto antes. Los modelos de vídeo se quedan
  en la RAM (unos 20 GB) hasta el `shutdown`.

## Evidencia

[Test de protocolo real](../tests/test_runtime_cancellation.py),
[test de sesiones](../tests/test_inference_session_gemma4.cpp) y, para el modo imagen,
[RuntimeImageTest](../tests/test_runtime_image.py) (hex-image: alfa, adjuntos RGBA8); para el de vídeo,
[RuntimeVideoTest](../tests/test_runtime_video.py).
Las fixtures iniciales de `hexos-core/tools/protocolo_test.py` describen un
esquema anterior; no certifican por sí solas estas extensiones.
