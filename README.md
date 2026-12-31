# Héctor engine

Motor de inferencia local en C++ y CUDA para modelos en formato HNF. Carga el
modelo en una GPU NVIDIA y lo sirve de dos formas: un servidor HTTP con página de
chat y API compatible con OpenAI (`helios_server`) y un servicio por
entrada/salida estándar en NDJSON (`helios_runtime`).

Héctor solo genera: no lleva agente, memoria ni herramientas propias. Esa capa
es del cliente: [Hex-core](https://github.com/andres-agv/Hex-core), la aplicación
de escritorio, o el agente Python de `hexos-core`, que es anterior.

**Estado a 2026-12-10.** Probado en Windows y Linux con tarjetas RTX de las
series 2000, 3000, 4000 y 5000, en configuraciones de 8, 11, 12 y 16 GB de
VRAM. En Windows 11 con una RTX 5070 de 8 GB, la suite pasa entera y se han
ejecutado a mano Gemma 4 E4B y 26B MoE, ambos con texto e imagen. También se ha
probado en Windows con una RTX 3060 Ti de 8 GB y una RTX 5070 Ti de 16 GB. En
Linux (Ubuntu 26.04, CUDA 13.1), la suite pasa entera en una RTX 4070 Ti de
12 GB; también se ha probado una RTX 2080 Ti de 11 GB. El Qwen 3.6 35B y el 26B
cargan en una sola tarjeta o repartidos entre dos GPU; el reparto se ha probado
en configuraciones concretas y no implica aceleración por paralelismo tensorial.

## Empezar

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target helios_server
build/helios_server --model /ruta/modelo.hnf
```

Y abrir `http://localhost:8080`. Hace falta un `.hnf`: Héctor no lee GGUF ni
safetensors; los convierte [Hector-convert-v10](https://github.com/andres-agv/Hector-convert-v10), que es otro proyecto.

## Qué funciona

- **Modelos.** Gemma 4 E2B/E4B, 12B unified y 26B MoE; Qwen3 y la familia
  Qwen3.5. Cada arquitectura tiene su ruta: no se admite un transformer
  cualquiera por reconocer los nombres de sus tensores.
- **Inkling 2 Mini, en curso** (`thinkingmachines/Inkling-2-Mini`, Apache 2.0). Sin RoPE: la atención
  suma un sesgo por distancia y un sumidero por token, q/k/v pasan por convoluciones cortas con estado,
  el residuo es una atención sobre estados de bloque y las capas 6-17 se recorren tres veces con
  mensajes entre pasadas. Va por su propia clase (`src/inkling2/inkling2_model.*`, `kernels/models/inkling2.cu`), no
  por el GraphBuilder. Los expertos van tal como los publica su autor, en NVFP4 y MXFP8, sin recuantizar
  (`kernels/moe/moe_fp4.cu`): se descomprimen con aritmética normal, así que valen en todas las series RTX.
  Con la torre de visión (`src/inkling2/inkling2_vision.hpp`), el HNF son 17,2 GB (16,6 de texto) y, con el texto
  forzado, elige el mismo token siguiente que el original en el 97,4 % de los puestos. En una 4070
  Ti, con 80 de sus 128 expertos por capa en VRAM, el decode va a unos 44 tok/s (`inkling2_dump`). Va
  por las sesiones y `helios_runtime`, con texto e imagen: cada imagen en su propio mensaje
  (`<|message_user|><|content_image|>` y un marcador que se expande a un token por cada 40×40 píxeles),
  como en su plantilla. En el prefill, los expertos con pocos tokens se multiplican directamente sobre
  NVFP4/MXFP8 (sin descomprimirlos a FP16) y los trozos son de 1024 tokens: con 63 huecos en la 4070 Ti,
  28 tokens en 0,7 s y 1046 en 3,2 s. Las capas locales (las que miran 1024 tokens atrás) guardan su
  K/V en un anillo de ventana + tanda, y solo las globales guardan todo el contexto: con 30k, 1,3 GB en
  vez de 5,6, que vuelven a los huecos de expertos. Las anclas a las que vuelve el turno siguiente
  guardan en RAM la ventana local que el anillo pisará (160 MiB cada una, las cuatro últimas).
  `Inkling2RingTest` compara los logits con y sin anillo; `HELIOS_INKLING_ANILLO=no` lo quita, para
  comparar con el modelo real.
- **Muse Glimmer 1.5 30B, en curso** (de Meta, el checkpoint INT4 oficial; texto e imágenes). Denso, de 52
  capas: de cada cuatro, tres miran una ventana de 2.048 tokens con RoPE y una mira todo el contexto sin posiciones. Los
  pesos van con los 4 bits publicados, sin recuantizar (`fq4_g256`, `kernels/matmul/matmul_fq4.cu`), y la entrada de
  cada matriz se pasa a INT8 por token, como en su entrenamiento. Desde 160 filas se descomprimen a FP16 y va cuBLAS.
  Tiene su propia clase (`src/glimmer/glimmer_model.*`). La K/V de las capas de ventana va en FP16 con un
  anillo, y la de las que lo miran todo, en 8 bits: 0,7 GB con 65.536 tokens (1,1 con `HELIOS_KV=fp16`, sin diferencia medible en calidad ni velocidad). Pesa 13 GB, así que en 12 GB necesita dos tarjetas: en una 4070 Ti con una 2080 Ti, 32 tok/s,
  29,7 con 15.000 tokens delante, y ese prompt se lee en 11,3 s. Con 2.600 tokens de texto forzado elige el mismo token
  que transformers en FP32 en el 93 % de los puestos (KL 0,024); la propia referencia con las matrices redondeadas a FP16
  se aparta de sí misma lo mismo (94 %, KL 0,024, en 300 tokens). Sus respuestas son mensajes con destinatario
  (`src/inference/message_channels.hpp`) y llama a herramientas con `atem_xml` (`tools/RUNTIME_PROTOCOL.md`). Falta la
  K/V de 4 bits.
  Genera con el borrador que publica Meta (`src/glimmer/glimmer_draft.*`): propone 15 tokens de golpe, el modelo los comprueba
  en un solo paso y se aprovechan los que habría elegido él. En esas dos tarjetas, el código pasa de 32 a unos 100 tok/s, una
  explicación de 32 a 48 y un cuento de 32 a 42, con la misma fidelidad (KL frente a FP32 en código: 0,052 con él y 0,054 sin él). A
  temperatura 0 el texto puede no ser el mismo, porque calcular 16 puestos a la vez redondea distinto. Ocupa 1,8 GB en la
  tarjeta principal; si no cabe se queda fuera, y `HELIOS_BORRADOR=no` lo apaga.
  Con unos 21.000 tokens de conversación, un cuento va a 38 tok/s y el código a 119: la atención de esos pasos reparte las claves por
  toda la tarjeta (`kernels/models/glimmer_attention.cu`), y si el borrador acierta poco se comprueban 8 tokens en vez de 16.
  Ve imágenes (`src/glimmer/glimmer_vision.*`): 50 capas de atención por ventanas y global, hasta 4.096 tokens por imagen, uno
  por cada 28×28 píxeles. Los pesos se leen del fichero capa a capa y ocupa como mucho unos 650 MB, solo mientras mira. En la 4070 Ti,
  0,5 s una foto de 640×420 y 1,3 s una captura de 1900×1000; con el prompt leído, 1,4 y 3,6 s. Los vectores se apartan un
  1,2-1,5 % de los de transformers en FP32 y, en el texto que sigue a la foto, elige el mismo token en el 97 % de los puestos (KL 0,022).
- **MiniCPM5 MoE, en curso** (`openbmb/MiniCPM5-15B-A2.5B`, Apache 2.0, solo texto). 15B con 2,5B
  activos: 28 capas de atención con puerta (la de Qwen3.5, sin normas de q y k), la primera con una MLP
  densa y las demás con 160 expertos, 16 por token más uno compartido. Va por el GraphBuilder; el
  enrutador (sigmoide con sesgo y escala) es el de Inkling 2 (`kernels/moe/moe_route.cu`). Comprobado contra
  transformers capa a capa (`tools/minicpm5/`). Con la atención y la cabeza en HQ52 y el resto en HQ44, con
  importancia (9,05 GB), elige el mismo token que el original en el 89-91 % de los puestos con el texto
  forzado (KL 0,058-0,071). Decode: 208 tok/s en una 4070 Ti y 192 en una 2080 Ti con todo en VRAM; con 8
  GB simulados (122 de 160 expertos por capa en VRAM), 133-146; con 6 GB (79), 70-73 (medidos antes de
  afinar el decode). Prefill de 682 tokens en 0,17 s en la 4070 Ti. Llama a herramientas con su propia
  sintaxis (`ready.tools.syntax = minicpm_xml`). Los expertos admiten también `hq31_g16` (3,75 bits,
  `launch_gemv_hq31_g16_indexed`, en `HQ31G16Test`): con ellos el modelo ocupa 7,35 GB y cabe entero en
  una tarjeta de 8 GB, a 187-190 tok/s en la 2080 Ti (con 8 GB simulados; la ventana automática queda en
  5k). Con el texto forzado pierde unos 6 puntos (85,2/83,1 % el mismo token, KL 0,119/0,149), pero en
  HumanEval da lo mismo (93,9 % sin razonar y 95,7 % razonando; la de HQ44, 92,7 y 96,3 %) y en el banco de herramientas también.
- **Qwen4 MoE, en curso.** Están las hyper-connections, la PLE de n-gramas y la
  puerta sigmoide de la DeltaNet (`src/graph/graph_qwen4.cpp`, `kernels/models/hyper_conn.cu`),
  comprobadas capa a capa contra transformers en un modelo sintético pequeño y en
  el 35B-A3B (`tools/qwen4/`). El 35B carga en dos GPUs de 11 y 12 GB y conversa;
  su tabla de n-gramas (160 millones de filas) se lee del HNF mapeado, en IQ4_NL o
  Q8_0 por bloques de 32. La CPU pide al sistema las filas de cada token de golpe y las copia a un
  búfer pequeño, en vez de anclar los 11 GB de la tabla. En Linux la GPU podría leer el mapeo
  ella misma (`HELIOS_PLE_TABLA=gpu`), pero con texto nuevo cada fila que falta es un fallo de
  página que trae mucho más del disco: con el 35B hq3 en dos GPUs, 41-54 tok/s frente a 87-96. La atención
  dispersa (QSA) también está: en cada capa de atención un indexador puntúa los grupos de 4 tokens y
  cada consulta mira los 2.048 tokens de los 512 grupos mejores más los de su grupo sin completar
  (`kernels/attention/qsa.cu`, `src/inference/qsa_state.hpp`); el prefill por GEMM lee esa selección como máscara y el
  flash decode como lista, así que en cada token solo lee las claves elegidas y no todo el contexto.
  Hasta 2.051 tokens es la atención completa. Con el 35B y 4.096 tokens de texto forzado contra
  transformers en FP32 (que sin QSA cambia su token más probable en el 5 % de los puestos), el motor
  baja la KL de 0,0429 a 0,0402 con el QSA. Con el 35B hq3 en dos GPUs, el decode se mantiene en
  83-88 tok/s de 12k a 91k tokens de contexto (cuando el decode leía todo el KV y tapaba lo no elegido,
  bajaba de 71 a 43). `HELIOS_QSA=no` lo apaga.
  Los mezcladores (pesos FP16) van en decode por un GEMV propio (`kernels/matmul/gemv_fp16.cu`) en vez de
  cuBLAS: en la 2080 Ti, de 6,5 a 4 ms por token en ellos y de 32,5 a 35,5 tok/s el decode, con la
  misma fidelidad. `HELIOS_GEMV_FP16_CUBLAS=1` vuelve a cuBLAS.
  Un HNF puede llevar dentro una LoRA de la cabeza (`hnf10 add-lora` del conversor), que el motor suma a los logits
  (`src/inference/head_lora.hpp`, `kernels/matmul/head_lora.cu`). Sirve para que el Qwen4 no meta palabras en chino en otros idiomas: con
  `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (18 MB), 0 de 48 respuestas en español con otro alfabeto frente a 4 de
  48 sin ella, a la misma velocidad. `HELIOS_LORA=no` la apaga. Otra sin guardar en el HNF, en una carpeta de adaptador PEFT, se
  suma con `--lora <carpeta>` (`src/inference/peft_lora.cpp`; se puede repetir). Solo va en el camino general, no en Gemma ni Inkling 2, y
  solo se admiten LoRA que toquen la cabeza y nada más.
- **Generación de imagen.** FLUX.2 [klein] 4B (Apache 2.0) genera ya en el motor,
  de principio a fin, texto a imagen y edición a partir de fotos:
  `flux2_generate <hnf> "<prompt>" salida.png [--size N] [--ref foto.png|jpg]...`. El
  conversor escribe su HNF (codificador Qwen3, transformer de difusión y VAE,
  componentes de tipo 5 y 6); `tools/flux2/flux2_ref.py` es la referencia con
  diffusers y `flux2_dump` compara el motor con ella pieza a pieza:
  - codificador (`src/diffusion/flux2/flux2_text_encoder.*`): 0,1-0,2 % en los tokens reales; el
    relleno solo ve el prompt real (límite de claves en la atención de prefill);
  - DiT (`src/diffusion/flux2/flux2_dit.*`, `kernels/models/flux2.cu`): residuo en FP32, RoPE de 4 ejes,
    atención flash sin máscara (también en Turing) y Euler de flujo; ~0,5 % en los
    latentes finales. Las fotos de referencia entran detrás de la imagen, como en
    diffusers;
  - VAE (`src/diffusion/flux2/flux2_vae.*`, `kernels/models/flux2_vae.cu`): decodificador y codificador, con
    las activaciones en FP32 en un solo arena y el GroupNorm dentro del im2col; 88 dB
    de PSNR con la referencia;
  - todo junto (`src/diffusion/flux2/flux2_pipeline.*`): con HQ8 (7,6 GB), sin recargar nada a partir
    de la segunda imagen, 1024² en 2,6 s en una 4070 Ti y en 3,9 s en una 2080 Ti;
    editar una foto de 1376×592, 3,9 s en la 4070 Ti. Para 8 GB, la variante HQ44
    (4,4 GB): 1024² en 2,1-3,4 s con 7,3 GB libres. Los dos HNF están en
    [hex-community/flux2-klein-4b](https://huggingface.co/hex-community/flux2-klein-4b).
- **Generación de imagen de más calidad: Qwen-Image-2.1-Turbo («hex-image»).** Licencia Qwen
  Research (uso no comercial). Texto a imagen y edición a partir de fotos en 8 pasos; escribe
  texto legible en la imagen.
  `qimage21_generate <hnf> "<prompt>" salida.png [--size N] [--ref foto.png|jpg]...`. Piezas, con `qimage21_dump`
  frente a `tools/qimage/qimage21_ref.py` (diffusers, pesos bf16 y cálculo FP32 capa a capa):
  - codificador (`src/diffusion/qimage/qimage21_text_encoder.*`): el texto del Qwen3-VL 8B, salida de la última
    capa sin la norma final; los ids coinciden con los de diffusers;
  - DiT (`src/diffusion/qimage/qimage21_dit.*`): 32 bloques de una corriente con atención causal por bloques; el
    prefijo (el prompt, modulado con t = 0) se calcula una vez y deja su K/V en caché, y cada paso
    solo corre la imagen;
  - VAE (`src/diffusion/qimage/qimage21_vae.*`): decodificador y codificador tipo Wan en 2D, con la norma RMS por
    píxel dentro del im2col; 75 dB y 0,05 % con la referencia;
  - edición: cada foto pasa por la torre de visión de Qwen3.5 (`kernels/models/qwen35_vision.cu`, ahora
    con deepstack) dentro del prompt, con RoPE 3D, y por el codificador del VAE dentro del prefijo
    del DiT, como un bloque bidireccional.

  En la 4070 Ti a 1024²: HQ44 (10,6 GB), unos 7 s por imagen; HQ8 (17,5 GB), unos 18 s, porque
  el codificador y el DiT no caben juntos y se turnan. Editar una foto (salida de 1568×672) con
  HQ44, unos 10 s.

  **Transparencia.** El VAE saca RGBA: pidiendo en el prompt un fondo transparente («isolated on a
  transparent background») el modelo hace recortes limpios, y `qimage21_generate` guarda entonces
  el PNG en RGBA, con el fondo a alfa 0 exacto (el VAE da 1: se redondea, como el 252-254 de lo
  opaco a 255); una foto normal se guarda en RGB. Las
  referencias pueden traer alfa: como en diffusers, la torre de visión las ve sobre blanco y el VAE
  lee los cuatro canales, así que editar una imagen transparente la deja transparente.

  **Velocidad.** Perfil a 1024² en la 4070 Ti, HQ44: cada paso del DiT (0,68 s) es en un 62 % GEMM
  de cuBLAS a unos 135 TFLOPS, el 85 % del máximo en FP16 de la tarjeta; un 21 % la atención flash
  (unos 62 TFLOPS, el 77 % del máximo con acumulación en FP32); un 6 % descuantizar los pesos HQ44,
  que va al límite del ancho de banda; y un 11 % las operaciones elemento a elemento. Ganar de
  verdad pediría GEMM en FP8 (Ada y Blackwell); fusionar lo demás daría en torno a un 5-10 %.
- **Qwen-Image-2512 con Lightning (Apache 2.0).** El DiT de 20B en 8 pasos:
  `qimage2512_generate <hnf> "<prompt>" salida.png [--size N] [--seed N]`. El HNF lo escribe el
  conversor con la LoRA Lightning fusionada y la modulación de cada bloque ya calculada para los 8
  pasos (tablas `dit.blockN.{img,txt}.mod`), así que un tercio del DiT no va en el fichero; los
  bloques, en `hq31_g16` (3,75 bits): 10,7 GB en total. Piezas:
  - codificador: el texto del Qwen2.5-VL 7B por el camino de hex-image, con la norma final;
  - DiT (`src/diffusion/qimage/qimage2512_dit.*`): 60 bloques de dos corrientes (texto e imagen) con atención conjunta.
    El residuo llega a 1e9 y lo que sale de las proyecciones pasa del rango de FP16: q, k, v, o,
    `mlp_up` y `mlp_down` salen de la GEMM en FP32 (`kernels/models/dit_f32.cu`), y lo que vuelve a FP16 (v
    para la atención, la capa oculta de la MLP para `mlp_down`) se baja con una potencia de 2 que se
    deshace al sumar al residuo. Sin eso, algunas indicaciones salían en negro;
  - VAE: el de Wan 2.1 por el modo 2D de `src/diffusion/qimage/qimage21_vae.*`.

  `tools/qimage/qimage2512_ref.py` es la referencia (diffusers en CPU, cada bloque leído del fichero
  al usarlo). Con un DiT en HQ8 la velocidad del motor se aparta un 0,45 % de la referencia en el
  primer paso; en `hq31_g16`, un 9-22 %, que es la cuantización: a ojo, las imágenes salen bien
  (texto y composición incluidos). A 1024² en la 4070 Ti: 9,1 s el DiT, 0,35 s el codificador y
  0,28 s el VAE.
- **Generación de imagen por `helios_runtime`.** Con un HNF de imagen arranca en modo imagen:
  petición `image`, fotos de referencia como adjuntos (también RGBA8) y la imagen de vuelta en RGB8,
  o en RGBA8 con `alpha: true` ([contrato](tools/RUNTIME_PROTOCOL.md)).
- **Generación de vídeo: Wan 2.2 A14B (Apache 2.0), en 4 pasos.** Desde texto (T2V) o desde una foto y texto (I2V), a MP4:
  `wan22_generate <hnf> "<prompt>" salida.mp4 [--foto foto.png] [--width W --height H] [--frames N] [--seed N] [--quality N]
  [--lora high.safetensors,low.safetensors[,fuerza]]`. Por defecto 832×480 y 81 cuadros a 16 por segundo (5 s). El HNF lo escribe el conversor con las dos
  LoRA de 4 pasos fusionadas y la modulación en tablas. Piezas:
  - codificador UMT5-XXL (`src/diffusion/wan22/wan22_text_encoder.*`), con el residuo en FP32 (llega a 4e5); su
    tokenizer Unigram, en `src/tokenizer/htf_tokenizer_unigram.cpp`;
  - los dos DiT de 14B (`src/diffusion/wan22/wan22_dit.*`): uno hace los dos pasos de mucho ruido y el otro los dos de
    poco, sin CFG. Los bloques están siempre en RAM anclada y suben de uno en uno mientras la tarjeta
    calcula el anterior, así que en la VRAM solo hay dos. Si en la RAM caben los dos modelos se quedan
    para el siguiente vídeo; si no, se leen del disco cuando les toca;
  - LoRA de estilo, movimiento o personaje al generar (`src/diffusion/wan22/wan22_lora.*`, `src/io/safetensors.*`), sin tocar el
    HNF: `--lora` con la pareja de ficheros (o uno, si trae los dos modelos; `-` deja un modelo sin ella), y
    se puede repetir. Sus dos factores viajan sin cuantizar con cada bloque y se suman a la salida de cada
    matriz. Lee los nombres originales, los de diffusers y los de kohya; si la LoRA no es de este modelo o
    trae algo que no se sabe aplicar, lo dice y no genera. Las de velocidad (4 pasos) no valen aquí: ya van
    fusionadas. Una de rango 32 ocupa 0,3 GB de RAM por modelo y añade unos 3 s;
  - VAE temporal de Wan 2.1 (`src/diffusion/wan22/wan22_vae.*`), cuadro a cuadro: cada convolución causal guarda sus dos
    cuadros anteriores, así que la memoria no depende de la duración;
  - en el I2V, la foto (`src/diffusion/wan22/wan22_photo.*`) es el primer cuadro: se encaja en el tamaño del vídeo, que por defecto sale de su
    proporción, y pasa por el codificador del VAE (`src/diffusion/wan22/wan22_vae_encode.cpp`); los DiT reciben sus latentes en cada paso, junto al
    ruido. El texto dice qué pasa después: con uno de acción («levanta la espada y ataca») se mueve bastante más que
    con uno que describe la foto. Es otro HNF: cada modelo hace solo lo suyo;
  - H.264 por el codificador de la tarjeta (`src/diffusion/video_h264.*`, NVENC del driver) y un MP4 propio, sin
    ffmpeg. Hace falta una tarjeta con NVENC; si no lo hay, lo dice antes de empezar.

  Con el HNF recomendado (DiT en HQ8, HQ52 y HQ44 según lo delicada que es cada matriz, codificador en HQ8;
  27,2 GB), en Linux con 30 GB de RAM:

  | | 4070 Ti, 832×480×81 | 4070 Ti, 1280×720×81 | 2080 Ti, 832×480×81 |
  |---|---|---|---|
  | Los 4 pasos | 69 s | 273 s (con LoRA) | 158 s (con LoRA) |
  | VAE y H.264 | 16 s | 36 s | 20 s |

  El I2V tarda lo mismo (69 s los pasos a 480×832×81 en la 4070 Ti) más 8,5 s de pasar la foto por el VAE
  (a 1280×720×81, 265 s y 20 s, con un pico de 7,2 GB en la tarjeta).
  A eso se suman 5-7 s del codificador y, en el primer vídeo, unos 28 s de leer los DiT. En la RAM ocupan 20 GB los
  dos, o 10 si van de uno en uno. A 720p el pico de
  VRAM es de 7,4 GB; a 480p funciona con 4,1 GB libres. Si no cabe, se niega antes de empezar.

  `helios_runtime --model <hnf>` arranca con él en modo vídeo: petición `video`, LoRA por petición, progreso y
  cancelación por bloque del modelo y el MP4 de vuelta ([contrato](tools/RUNTIME_PROTOCOL.md)). El HNF del I2V está en
  `hex-community/wan2.2-i2v-a14b`.

  `tools/wan22/wan22_ref.py` es la referencia (diffusers). El DiT en FP16 se aparta de ella un 0,06-0,11 %
  por bloque y el VAE da 66-68 dB. Con el HNF recomendado, en tres textos cada paso se aparta
  un 6-22 % (9-33 % con todo en HQ44) y el vídeo no es el mismo píxel a píxel: a ojo, la misma escena o muy
  parecida, con la misma calidad. Con una LoRA de estilo se aparta de diffusers lo mismo que sin ella (3-7 % por paso;
  sin aplicarla, 33-54 %). Probado también en Windows con una RTX 5070 Laptop de 8 GB: 832×480 en 3 minutos y
  1280×720 en 10. Sin probar en dos GPUs.

  El I2V con diffusers y la misma foto: el codificador del VAE se aparta un 0,03-0,05 %; el DiT en FP16, un 0,07-0,08 % por
  bloque (los dos primeros de cada uno), y con el HNF completo (la misma receta, calibrada con cuatro fotos; 27,3 GB) cada
  paso se aparta un 1,5-6,6 %. En Windows con una RTX 5070 Laptop de 8 GB: 480×832 en 4 minutos y 1280×720 en 10.
- **Visión.** Gemma 4 con torre (E2B/E4B y 26B). Por `helios_runtime` un turno
  admite varias imágenes y las ya procesadas se reaprovechan del KV (comprobado
  con el E4B); `helios_server` admite una por turno. La torre
  se queda en RAM y solo sube a VRAM la fase que se está calculando. La visión
  sin codificador del 12B unified no está integrada.
- **Modelos que no caben en VRAM.** El 26B MoE funciona en 8 GB y el Qwen 3.6
  35B en 12 GB con una caché de expertos: los más usados en VRAM y el resto
  leídos de RAM, sin pasarse de la RAM del equipo (ver «Memoria»). Gemma 4 también se
  reparte entre dos GPUs por capas enteras (`src/gemma4/gemma4_split.*`); la segunda da
  memoria, no velocidad.
- **Contexto.** Automático según la VRAM libre al cargar, o fijo. KV por sesión,
  reutilización del prefijo entre turnos y decode con CUDA Graphs. En la familia
  Qwen3.5 el estado de las capas lineales no se recorta: se vuelve a copias
  guardadas en los puntos donde un cliente que usa la plantilla del modelo se
  aparta del KV (ver `tools/RUNTIME_PROTOCOL.md`).
- **Muestreo.** Temperatura, top-k (hasta 64), top-p y penalización de repetición, por turno; lo que no se
  pide es lo que recomienda el fabricante, si el HNF lo trae.
  Las marcas que solo escribe el prompt (las que rodean una imagen o un audio y su relleno) no se
  generan nunca: el muestreo las veta. Salen del HNF, sin listas por modelo
  (`src/tokenizer/prompt_only_tokens.hpp`), y el registro de carga las nombra.
- **Servidor.** API de OpenAI con y sin streaming, carga y cambio de modelo en
  caliente, recorte de la conversación cuando no cabe.
- **Runtime NDJSON.** Texto por fragmentos, progreso de prefill, cancelación
  dirigida, métricas y varias sesiones sobre los mismos pesos.

## Compilar

Hace falta CMake 3.18 o posterior, un compilador de C++17 y el CUDA Toolkit que
corresponda a la GPU.

### Linux

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6
```

El código de CPU se compila para `x86-64-v2`, que vale en cualquier procesador desde
2009. Con `-DHELIOS_CPU_ARCH=native` usa todo lo que tenga el de la máquina, pero ese
binario ya no sirve en otra más antigua.

### Windows

Visual Studio 2022 con el componente de C++ (`nvcc` solo admite `cl.exe`), CUDA
Toolkit y Ninja. Desde «x64 Native Tools Command Prompt for VS 2022»:

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Los ejecutables necesitan en el `PATH` la carpeta `bin\x64` del CUDA Toolkit, por
cuBLAS. La configuración descarga xxHash 0.8.3 (fijado por commit) y usa un
CRC-32 propio en lugar de zlib; con `-DHELIOS_SYSTEM_DEPS=ON` busca las de vcpkg.
Lo que depende del sistema está en `src/core/platform.*`.

Con Visual Studio en un idioma que no sea inglés, Ninja puede no enterarse de
los cambios en las cabeceras y dejar binarios viejos al recompilar. La primera
compilación no se ve afectada. CMake lo avisa al configurar y dice cómo
comprobarlo; se evita del todo con el paquete de idioma inglés de Visual Studio
y `VSLANG=1033`.

### Un binario para varias series de RTX

Por defecto se compila solo para la gráfica de la máquina
(`HELIOS_CUDA_ARCHITECTURES=native`). Para que sirva en varias generaciones se
pasa la lista: 75 es RTX 2000, 86 RTX 3000, 89 RTX 4000 y 120 RTX 5000. CUDA 13
no admite nada anterior a 75.

```bat
cmake -S . -B build-portable -G Ninja -DCMAKE_BUILD_TYPE=Release "-DHELIOS_CUDA_ARCHITECTURES=75;86;89;120"
cmake --build build-portable --target helios_server helios_runtime
```

Para repartirlo en Windows van junto al ejecutable `cublas64_13.dll` y
`cublasLt64_13.dll` (de `bin\x64` del CUDA Toolkit) y el runtime de Visual C++
(`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`). El equipo de destino
solo necesita un driver de NVIDIA que admita CUDA 13. Compilado y probado así en
una RTX 5070. El mismo binario portátil, descargado por Hex desde la release,
funciona también en una RTX 3060 Ti de 8 GB y una RTX 5070 Ti de 16 GB, en
otros equipos.

`tools/package_engine_windows.py` reúne esos ficheros y escribe el manifiesto que
Hex usa para descargar el motor. Hex solo ve las releases de GitHub, no los
commits: los pasos para publicar una versión están en `CLAUDE.md`.

## Pruebas

```bash
ctest --test-dir build --output-on-failure -j 1
```

Siempre con `-j 1`: comparten la GPU. La mayoría no necesita nada externo. Las
que usan pesos reales reciben el modelo como opción de CMake y, si el fichero no
está, CTest las lista como no ejecutadas en vez de darlas por buenas:

| Opción de CMake | Modelo | Pruebas |
|---|---|---|
| `HELIOS_TEST_GEMMA4_HNF` | Gemma 4 E2B o E4B | `ServerEndToEndTest`, `InferenceSessionGemma4Test`, `InferenceCancellationTest`, `AttentionPrefillModelTest`, `SessionIsolationTest`, `HostRamModelTest` |
| `HELIOS_TEST_GEMMA4_16H_HNF` | Gemma 4 con 16 cabezas de consulta | `AttentionSplitModelTest` |
| `HELIOS_TEST_QWEN35_HNF` | Familia Qwen3.5 | `Qwen35SessionTest` |
| `HELIOS_TEST_FLUX2_HNF` | FLUX.2 [klein] (HQ8 o HQ44) | `Flux2PipelineTest` |
| `HELIOS_TEST_QIMAGE21_HNF` | Qwen-Image-2.1 en HQ44 (en HQ8, la edición a 1024² no cabe en 12 GB) | `QImage21PipelineTest`, `RuntimeImageTest` (este con Python 3) |
| `HELIOS_TEST_QIMAGE2512_HNF` | Qwen-Image-2512 con Lightning (`hq31_g16`) | `QImage2512PipelineTest` |
| `HELIOS_TEST_WAN22_I2V_HNF` | Wan 2.2 I2V-A14B con las LoRA de 4 pasos | `Wan22PhotoPipelineTest`, `RuntimePhotoVideoTest` (este con Python 3) |
| `HELIOS_TEST_WAN22_HNF` | Wan 2.2 T2V-A14B con las LoRA de 4 pasos | `Wan22PipelineTest`, `Wan22TokenizerTest`, `RuntimeVideoTest` (este con Python 3) |
| `HELIOS_TEST_INKLING2_HNF` | Inkling 2 (vale el sintético de `tools/inkling2/`) | `Inkling2CacheTest`, `Inkling2RingTest`, `RuntimeInkling2Test` |
| `HELIOS_TEST_QWEN4_QSA_HNF` | Qwen4 sintético con presupuesto QSA de 64 (`tools/qwen4/qwen4_sintetico.py --presupuesto 64`) | `Qwen4QsaTest`, `RuntimeLoraTest` (este con Python 3) |
| `HELIOS_TEST_GLIMMER_HNF` | Muse Glimmer sintético (`tools/glimmer/glimmer_sintetico.py`) | `GlimmerRingTest`, `GlimmerAheadTest`, `RuntimeGlimmerTest` (este con Python 3) |
| `HELIOS_TEST_MINICPM5_HNF` | MiniCPM5 MoE (vale el sintético de `tools/minicpm5/`) | `RuntimeMiniCPM5Test`, `MiniCPM5TokenizerTest` |
| `HELIOS_26B_VISION_HNF`, `HELIOS_26B_VISION_ORACLE` | 26B con visión y su oráculo FP32 | `Gemma4VisionRunner26BTest` |

```bash
cmake -S . -B build -DHELIOS_TEST_GEMMA4_HNF=/ruta/gemma4-e4b.hnf
```

Estas pruebas cargan el modelo en la GPU: no conviven con un `helios_server` que
ya tenga uno cargado. `ServerEndToEndTest` arranca el servidor de verdad, sin
modelo, y repasa por HTTP la carga, el contexto, los turnos, el streaming y el
recorte.

Hay más programas `test_*` en `tests/` que se compilan pero no entran en CTest
porque son demostraciones o necesitan datos de referencia que no viven aquí.

## Ejecutables

| Ejecutable | Para qué |
|---|---|
| `helios_server` | Servidor HTTP local con página de chat y API de OpenAI. |
| `helios_runtime` | Servicio de inferencia por stdin/stdout en NDJSON. Es el que usan Hex-core y Hexos. |
| `helios_model_probe` | Capacidades de un HNF sin cargar pesos ni crear contexto CUDA. |
| `inspect_hnf`, `hnf_config_dump` | Inspección del contenedor y su configuración. |

```bash
build/helios_model_probe --json /ruta/modelo.hnf
build/helios_runtime --model /ruta/modelo.hnf --ctx 16384|auto [--ctx-max N] --temp 0 [--lora carpeta]
build/helios_server [--model /ruta/modelo.hnf] [--models-dir carpeta] [--ctx auto|N] [--ctx-max 32768] --port 8080 [--lora carpeta]
```

El resto de `tools/` es instrumental de inspección, volcado, calibración y
medición, agrupado por subcarpetas (ver la estructura más abajo).

### `helios_server`

Sirve una página de chat con texto e imagen y `POST /v1/chat/completions`
compatible con OpenAI, con o sin `stream`. No tiene dependencias externas ni
autenticación: escucha en `127.0.0.1` y rechaza peticiones con `Host` u `Origin`
que no sean locales.

**Conversación.** Guarda una sola en el KV. Si la petición trae como prefijo lo
que el KV ya contiene, solo procesa los mensajes nuevos; si no, lo vacía.

**Imágenes.** Llegan en una URL `data:`: PNG o JPEG en base64, como los envían
los clientes de OpenAI (se decodifican con `third_party/stb_image.h`), o píxeles
RGB8 (`data:image/x-rgb8;width=W;height=H;base64,...`), que es lo que envía la
página. No descarga imágenes de URLs http. Una imagen por turno.

**Modelos.** `--model` es opcional. Sin él el servidor arranca vacío, la página
abre Ajustes y el modelo se elige allí. La carpeta de modelos es, por orden, la
de `--models-dir`, la del modelo de arranque o `models` junto al ejecutable (se
crea si falta). Cargar otro modelo (`POST /models/load`) suelta el actual y
vacía la conversación. Todavía no descarga modelos.

**Contexto.** Automático por defecto (`--ctx auto`): al cargar, el motor mide la
VRAM libre con los pesos ya dentro y elige el mayor que cabe, hasta `--ctx-max`
(32768 en el servidor) y el máximo del modelo. Un modelo que no cabe entero
(repartido o con caché de expertos, como el 26B en 8 GB) busca 40960: ahí el KV
quita sitio a los expertos, así que baja hasta 32768 si por ella se queda sin más
de un cuarto de los que tendría en VRAM con 8192 (y de ahí solo si pierde más de
la mitad), y sube hasta 65536 si no falta
ninguno (`src/inference/auto_window.hpp`). En Windows la VRAM
libre descuenta también la que usan los demás programas según WDDM, que CUDA no
siempre ve: si no, la tarjeta se llena y Windows pasa a la RAM lo que no cabe, sin
error y mucho más lento. `--ctx N` lo fija.
Se cambia también en Ajustes o con `POST /models/load {"ctx": "auto" | N}`; como
el KV se reserva al cargar, cambiarlo recarga el modelo y vacía la conversación.

**Cuando el contexto se llena.** El servidor descarta los mensajes más antiguos
(nunca el de sistema) hasta dejar la conversación en media ventana, reprocesa el
resto y sigue; lo anuncia en `trimmed_messages`. Si aun así una respuesta se
corta por falta de sitio, `context_full` va a `true`. La página avisa de las dos
cosas y pinta el contador en naranja a partir del 85 %.

**Herramientas.** El servidor no declara ni ejecuta herramientas: ni propias ni
el campo `tools` de OpenAI. Esa capa es del cliente, que puede formatear el
prompt con la plantilla del modelo y enviarlo por `helios_runtime`.

**La página.** El botón «Ajustes» abre un panel con los `.hnf` de la carpeta y
el contexto, la temperatura y el máximo de tokens, el monitoreo (VRAM, RAM del
proceso, KV y cifras de la última respuesta; `GET /monitor`) y el idioma,
español o inglés. Es una herramienta para cargar, medir y probar modelos.

**Doble clic en Windows.** Sin ningún argumento abre además la página en una
ventana propia: Edge o Chrome en modo aplicación, con un perfil aparte en
`%LOCALAPPDATA%\Helios\ventana` y sin extensiones. Cerrar esa ventana apaga el
servidor. Si no hay ninguno de los dos se abre el navegador por defecto, y si
algo falla al arrancar la consola se queda abierta para leer el mensaje. Con
argumentos no abre nada: sigue siendo un servidor.

### `helios_runtime`

El [contrato NDJSON](tools/RUNTIME_PROTOCOL.md) describe peticiones, eventos, KV
y cancelación. Hex-core lo lanza como proceso hijo y formatea el prompt con la
plantilla que el runtime le entrega del HNF. Hexos lo usa a través de su agente
Python; su lanzador está en `hexos-core/runtime/run-helios-native`.

## Memoria

- Las tablas de embeddings que solo se consultan por filas van a RAM anclada
  (`HELIOS_EMBED_IN_RAM=0` las deja en VRAM). `HELIOS_EMBED_MMAP` depende del
  acceso de CUDA a memoria paginable, que solo ofrece el driver de Linux: en
  Windows recae en esa misma RAM anclada.
- La torre de visión se queda en RAM (`HELIOS_VISION_MMAP=0` la sube entera a
  VRAM). En Windows es un mapeo corriente del que se copia cada fase.
- El plan de colocación de Gemma 4 guarda una reserva de VRAM para el escritorio
  y el trabajo (`HELIOS_VRAM_RESERVA_MB`, 1400 por defecto).
- Antes de cargar, el motor compara lo que va a dejar en RAM anclada con la RAM
  disponible, dejando libre un margen para el sistema (`HELIOS_RAM_RESERVA_MB`,
  2048 por defecto). La RAM anclada no se puede paginar: pedir más de la que hay
  no da un error, deja el equipo sin memoria. Si no cabe, la carga falla con
  «no hay RAM suficiente» y dice cuánta hace falta.
- En Windows, además, la RAM anclada cuenta como memoria compartida de la GPU,
  que el sistema limita a la mitad de la RAM. El motor lee ese límite antes de
  cargar y no elige un modo que no entre; si ninguno entra, lo dice («el sistema
  no deja anclar tanto»). `HELIOS_ANCLABLE_MB` lo sustituye para las pruebas.
- **Un MoE que no cabe en VRAM** (caché de expertos) deja en RAM los expertos que
  no están en la tarjeta, y el motor elige dónde según la RAM que hay:

  | Modo | Qué ancla | Velocidad |
  |---|---|---|
  | Copia completa | Todos los expertos | La más rápida: una copia por PCIe en cada fallo de caché |
  | Reserva | Solo los que no están en VRAM, leídos directamente del fichero | Un 20-25 % más lenta: cada fallo sube un experto y baja otro |
  | Disco | La RAM que haya: es una caché común a las capas, y el experto que no está en ella se lee del fichero en el sitio del que lleva más tiempo sin usarse | Depende de cuántos quepan: el Qwen4 35B con 60 de 256 huecos en VRAM (RTX 4070 Ti, NVMe) va a unos 45 tok/s con 9 GiB de RAM y a unos 35 con 6 |
  | Fichero (solo Linux) | Nada: la tarjeta lee el fichero mapeado | La más lenta; depende del disco |
  | Mapeo | Un anillo del tamaño de una capa; los expertos se quedan en el fichero mapeado y la CPU copia al anillo los que faltan en cada capa | Como la reserva o algo más rápida si el fichero cabe en la caché de disco; si no, depende del disco |

  La copia completa solo se elige si después queda libre el margen más una quinta
  parte de la RAM del equipo (al menos 4 GiB), sin pasar esa holgura de la mitad de
  lo que ancla la copia. Si no, la reserva; si tampoco cabe,
  el modo disco (en Windows, solo cuando falta menos de una décima parte de la reserva o la RAM libre no da para tener el fichero en la caché del sistema: si no, el mapeo), luego el
  fichero (Linux) y el mapeo; si nada cabe, no se carga.
  En modo disco la RAM se llena en segundo plano nada más cargar (con
  `HELIOS_PERFIL_EXPERTOS`, empezando por los expertos más usados;
  `HELIOS_EXPERTOS_PRECARGA=0` lo apaga).
  `HELIOS_EXPERTOS_RAM=completa|reserva|disco|fichero|mapeo`
  fuerza un modo (y sigue negándose si no cabe). La copia completa nunca llega a
  existir en modo reserva, así que no hay un momento en que se junten las dos.

  El KV se guarda en 8 bits (53 % de lo que ocupa en FP16): cabe casi el doble de contexto o más
  expertos. `HELIOS_KV=fp16` lo deja como antes. Vale para Qwen, MiniCPM5 y las capas
  globales de Gemma 4 (las de ventana no crecen con el contexto); Inkling 2 sigue en FP16.

  La caché se describe capa a capa (`KvLayer`, `src/inference/kv_cache.hpp`): cabezas, puestos (un
  anillo si mira por una ventana), formato y, si no es suya, de qué capa la lee. El formato va en el
  tipo de los tensores `.k` y `.v` y cada operación elige su kernel por él: uno nuevo se añade en
  `src/core/kv_format.hpp`, `KVCache::register_tensors`, `kernels/attention/` y
  `register_attention_kernels.cpp`, sin tocar el grafo.

  Con la copia completa, un modelo que no va en CUDA Graph puede pedir que los
  expertos que faltaron suban en segundo plano mientras se calcula el token
  siguiente (`ExpertCache::set_async_uploads`): el mapa de cada capa se pone al
  día justo antes de que esa capa calcule. O que suban antes de calcular cada capa
  (`ExpertCache::set_upload_before`): la CPU espera al enrutador, pero cada fallo
  cruza el PCIe una vez en vez de dos (leído por el kernel y subido después), y en
  las pasadas siguientes del bucle ya está en VRAM. Inkling 2 usa esto último:
  con 63 de 128 expertos en VRAM, 38,6 tok/s frente a 34,9 en segundo plano; con
  32, 22,6 frente a 15,4 (4070 Ti en PCIe x8, mismo texto).
  `HELIOS_INKLING_SUBIDAS=fondo` vuelve a las subidas en segundo plano.

  Medido el 2026-12-04 en Linux con una RTX 4070 Ti de 12 GB y 30 GB de RAM (dos
  turnos de 256 tokens, el texto generado es idéntico en los tres modos):

  | Modelo y huecos | Modo | tok/s | RAM usada en el sistema |
  |---|---|---|---|
  | Qwen 3.6 35B, 109 de 256 | Reserva (automático) | 46-58 | 15,9 GB |
  | Qwen 3.6 35B, 109 de 256 | Copia completa (forzada) | 58-69 | 23,4 GB |
  | Qwen 3.6 35B, 109 de 256 | Fichero (forzado; disco SATA) | 16-21 | 5,5 GB |
  | Gemma 4 26B, 61 de 128 | Copia completa (automático) | 55-69 | 17,8 GB |
  | Gemma 4 26B, 61 de 128 | Reserva (forzada) | 44-59 | 11,6 GB |

  Con una 2080 Ti más la 4070 Ti el Qwen se reparte con 237 de 256 huecos y va a
  89 tok/s, y el 26B cabe entero y va a 97.

  En Windows, el mismo día, con una RTX 5070 Laptop de 8 GB y 31,6 GB de RAM (unos
  17 disponibles), contexto de 4096 y el texto también idéntico entre modos:

  | Modelo y huecos | Modo | tok/s | RAM anclada |
  |---|---|---|---|
  | Gemma 4 26B, 22 de 128 | Reserva (automático) | 13-15 | 11,2 GiB |
  | Gemma 4 26B, 22 de 128 | Copia completa (forzada) | 17-18 | 13,6 GiB |

  Con tan pocos huecos casi todos los expertos van a RAM de todos modos y la
  reserva ahorra poco. Allí no hay modo fichero: con 8 GiB simulados la carga
  se niega. La RAM se mide una vez, al empezar a cargar: si otro
  proceso ocupa mucha mientras tanto (otro modelo cargándose a la vez, por
  ejemplo), anclar la reserva puede fallar aunque al principio cupiera. Pasó una
  vez en estas pruebas, muy probablemente por eso. Cada parte de la reserva se
  reintenta antes de dar el error, y basta con volver a cargar.

  El Qwen 3.6 35B no cabía en ese portátil en ningún modo: la reserva pedía unos
  15,7 GB anclados y Windows deja anclar 15,1. Con el modo mapeo (contexto de 4096,
  52 de 256 huecos, unos 21 GB de RAM disponible) carga sola anclando 1,4 GiB y va a
  13-18 tok/s la primera vez y 18-23 la segunda (más fichero en la caché de disco). Con el mismo número de huecos que la reserva (62, contexto de 2048 y
  `HELIOS_VRAM_RESERVA_MB=700`), el texto es idéntico y va a 21-24 tok/s contra
  16-23. Con poca RAM libre el fichero (21 GB) no cabe en la caché de disco, se lee
  del disco y baja (12-14 tok/s con 14 GB libres).
- `HELIOS_RAM_DISPONIBLE_MB` y `HELIOS_RAM_TOTAL_MB` sustituyen la RAM medida y
  solo sirven para las pruebas.
- El KV y el espacio de trabajo se reservan al cargar según la arquitectura y el
  contexto. Varias sesiones comparten pesos, pero generan en serie.

## Cuantización

Los tipos compactos registrados incluyen HQ31, HQ41, HQ51, HQ42, HQ52 y
HQ62. Las formas y bytes reales están en [dtype.cpp](src/core/dtype.cpp); el nombre
no indica el tamaño completo del HNF ni todos sus metadatos. HQ62 está
descartado desde el 2026-11-02 y solo se lee en HNF antiguos, como tabla de
embeddings. Lo sustituye HQ8, que es la parte densa del 26B MoE. HQ42/HQ52 se
usan en el 12B probado. Qué formatos valen: `docs/HQS_FORMATOS.md` del conversor.
Hasta el 2026-12-06 los nombres llevaban una K (`hq52k`, `hq8k`, `hq44k_g16`); los HNF
de antes la traen escrita y el motor los lee como los de hoy.
El conversor produce los pesos; Héctor los consume.

El prefill cuantizado puede descuantizar a FP16 y usar cuBLAS; no todas las
rutas mantienen cada operación fusionada.

## Límites

- Sin paralelismo de tensores ni lotes continuos: el reparto entre dos GPUs es
  por capas enteras y no acelera un token. El E2B/E4B no reparte texto —sus
  últimas capas leen el KV de capas anteriores—, aunque su torre visual sí puede
  ir a la secundaria.
- Sin importación directa de GGUF ni safetensors: hace falta convertir a HNF.
- Audio y vídeo no tienen un adaptador de inferencia operativo.
- El servidor guarda una única conversación y no tiene autenticación: es para la
  máquina local.
- Cancelar no interrumpe un kernel CUDA a mitad de ejecución ni el interior del
  preprocesado o del codificador visual.
- Windows: `helios_runtime.exe` y sus DLL no están firmados. Microsoft Defender
  o SmartScreen pueden bloquearlo o ponerlo en cuarentena, también cuando Hex lo
  descarga e instala. Si pasa, permítelo en Seguridad de Windows › Protección
  contra virus y amenazas › Historial de protección, o añade la carpeta del motor
  a las exclusiones. Con el Control inteligente de aplicaciones activado, Windows
  no deja ejecutar nada sin firmar y hay que apagarlo; en algunas versiones de
  Windows no se puede volver a encender sin reinstalar.
- Las pruebas cubren tarjetas y capacidades concretas, no todos los modelos de
  GPU ni todas las combinaciones de sistema, controlador y CUDA. En portátiles la
  gráfica puede cambiar sola de estado de energía y dar velocidades muy distintas
  con el mismo modelo.

## Estructura del repositorio

- `src/`: el motor, en carpetas por función. Las cabeceras se incluyen por su nombre, sin carpeta.
  - `core/`: tensores, memoria, órdenes, el motor que las ejecuta y lo que depende del sistema (`platform.*`).
  - `io/`: lectura de ficheros: directa, por filas, `.safetensors` y JSON.
  - `hnf/`: el fichero del modelo: contenedor (`hnf10.*`), carga y colocación de pesos (`hnf_loader*.cpp`) y sus
    formatos (`hnf_format.hpp`, `hnf_gemma4_config.hpp`, `hnf_model_config.hpp`).
  - `tokenizer/`: `htf_tokenizer*.cpp`, `htf_pretokenizer.*` y las plantillas de chat y de herramientas.
  - `graph/`: los grafos de los modelos de texto (mapa en `graph_builder.hpp`; lo propio del Qwen4 en
    `graph_qwen4.cpp`).
  - `inference/`: `inference_session.*` es la ruta única de generación, repartida en `inference_*.cpp` por
    responsabilidad (el mapa está en `inference_session_internal.hpp`); lo que cambia de una familia de modelos a
    otra, en `model_family.hpp` al cargar y en `session_state.hpp` al generar. También el muestreo, la KV y las LoRA
    de la cabeza.
  - `experts/`: los expertos de un MoE que no caben en la VRAM: caché, disco y cálculo en la CPU.
  - `gemma4/`, `inkling2/`, `glimmer/` y `vision/`: lo propio de esas tres familias, y los adjuntos y la visión de Qwen.
  - `diffusion/`: imagen y vídeo, con `flux2/`, `qimage/` y `wan22/`, y la escritura de PNG y MP4.
  - `quant/`: GPTQ, que solo usan las herramientas de refinado.
- `kernels/`: las operaciones CUDA. En la raíz, lo que ve el motor (`kernels.hpp` y sus partes, `kernels_*.hpp`); debajo,
  `basic/`, `matmul/` (multiplicaciones cuantizadas), `attention/`, `moe/`, `models/` (lo propio de cada modelo) y
  `register/` (qué kernel ejecuta cada operación).
- `CMakeLists.txt` y `cmake/`: la compilación. En la raíz, el motor y sus fuentes; en `cmake/`, las opciones de cada
  compilador, las dependencias, los programas, las herramientas y las pruebas.
- `tools/`: en la raíz, lo que se usa para servir modelos: `helios_server.*`,
  `helios_runtime.cpp`, su contrato `RUNTIME_PROTOCOL.md` y el HTTP y JSON
  mínimos que comparten; las piezas de los dos, en `server/` y `runtime/`. El instrumental va en subcarpetas:
  - `tools/hnf/`: inspección del contenedor (`inspect_hnf`, `hnf_config_dump`,
    `helios_model_probe`) y refinado GPTQ (`hnf_refine`, con sus fases en `hnf/refine/`, y `qwen35_refine`,
    con las suyas en `hnf/qwen35_refine/`, que antes de empezar comprueba que la copia de `hnf10 begin-edit`
    declaró todo lo que va a refinar: `--touch .m`, o `--touch .m,.attn.,.lin.` con `--attn 1`).
  - `tools/gemma4/`: volcados, calibración y referencias en Python de Gemma 4 y
    de su variante MoE.
  - `tools/qwen35/`: volcados capa a capa de Qwen 3.5 y sus referencias en Python.
    `qwen35_dump` vale también para el Qwen4.
  - `tools/qwen4/`: el Qwen4 sintético (`--presupuesto 64` hace que el QSA elija desde los 68
    tokens) y sus referencias con transformers; `qwen4_ref_grande.py --solo-logits --logits-desde N`
    da los logits del 35B para secuencias largas.
  - `tools/inkling2/`: el Inkling 2 sintético (con los expertos en NVFP4/MXFP8 como el real), su
    referencia con transformers (`--piezas N` vuelca las piezas de una capa) e `inkling2_dump`, que
    compara el motor con ella capa a capa y en decode (`INK_HUECOS=N`, caché de expertos con N huecos;
    `INK_DECODE=N`, N tokens más para medir la velocidad; `INK_SUBIDAS=sync`, subidas síncronas;
    `INK_TODOS=1`, fidelidad con el texto forzado: KL, el más probable y los cinco primeros en cada puesto
    contra `logits_todos` de la referencia; `INK_GUARDAR=f.npy` guarda además los logits del motor para
    `tools/quant_bench/compare_forced.py`).
    `inkling2_vision_ref.py` es la referencia de la visión (la torre y el texto forzado con la imagen) para
    `INK_IMAGEN=foto` del dump. `inkling2_ref_grande.py` es la referencia del
    modelo real (lo denso en FP32 y cada experto leído del checkpoint al elegirlo; `--todos` vuelca los
    logits de cada puesto y `--expertos-hnf` toma los expertos de un HNF para medir su cuantización) e
    `inkling2_tokens.py` escribe casos para comparar el tokenizer.
  - `tools/glimmer/`: el Muse Glimmer sintético, su referencia con transformers capa a capa en la CPU (`--fp16` y `--kv4`
    miden lo que cambian el redondeo y la K/V de 4 bits) y `glimmer_dump`, que compara el motor con ella. Para el borrador,
    lo mismo con `glimmer_draft_ref.py`, que parte de esos volcados, y `glimmer_draft_dump`. Para la visión,
    `glimmer_vision_ref.py` y `glimmer_vision_dump`; `glimmer_ref.py --imagen` sigue con el texto y `glimmer_dump` lo compara.
  - `tools/tokenizer/`: `unicode_categories.py` genera las tablas Unicode del troceo de tipo o200k.
  - `tools/flux2/`: referencia de FLUX.2 [klein] con diffusers y sus volcados,
    `flux2_dump`, que compara el motor con ella, y `flux2_generate`, que genera.
  - `tools/qimage/`: lo mismo para Qwen-Image-2.1 (`qimage21_ref.py`, `qimage21_dump`,
    `qimage21_generate`) y para Qwen-Image-2512 (`qimage2512_ref.py`, `qimage2512_generate`).
    `tools/npy.hpp` lee y escribe los volcados.
  - `tools/wan22/`: referencia de Wan 2.2 con diffusers y sus volcados (`wan22_ref.py`), `wan22_dump`, que
    compara el motor con ella (`texto`, `dit`, `vae` o `foto`; las dos admiten una LoRA), `wan22_sensibilidad.py`, que mide qué matrices son las
    delicadas al cuantizar y escribe la importancia para el conversor, y `wan22_generate`, que genera.
  - `tools/bench/`: bancos de velocidad de los kernels GEMV.
  - `tools/quant_bench/`: banco de fidelidad de la cuantización, con su README.
  - `tools/ejecutor/`: banco de encadenar herramientas por `helios_runtime`
    (`banco_herramientas.py`, sintaxis `qwen_xml` y `minicpm_xml`) con un plugin MCP de monitor
    del sistema (`plugin_sistema.py`, psutil, Windows y Linux) y sus tareas
    (`tareas_sistema.json`). Imita a Hex-core: su mensaje de sistema y su barrera de
    confirmación (la persona acepta o rechaza). Con `--piensa N` razona y con `--devuelve` le
    pasa en cada ronda el razonamiento de las anteriores. Sirve para elegir y medir un modelo
    pequeño que ejecute las herramientas.
- `tests/`: todas las pruebas.
- `heredado/`: el asistente de terminal antiguo (`helios_chat`, su política CK,
  el puente de telemetría con Hexos y sus scripts de calibración) y
  `helios_formatted`. Se siguen compilando, pero llevan su propia ruta de
  generación y no reciben lo nuevo; no partir de ellos. Detalle en
  [heredado/README.md](heredado/README.md).
- `assets/`: el icono.

## Licencia

MIT. Ver [LICENSE](LICENSE). `third_party/` lleva sus propias licencias en cada fichero:
`stb_image.h` (MIT o dominio público) y `nvEncodeAPI.h` (NVIDIA, MIT).
