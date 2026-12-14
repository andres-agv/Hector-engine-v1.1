# Banco de pruebas de cuantización

Herramientas para medir cuánta fidelidad pierde un HNF cuantizado frente al
modelo original en fp32. No son pruebas de CTest: hacen falta un HNF real, el
modelo original de Hugging Face (safetensors) y, para los scripts, Python con
`numpy`.

## La métrica

**Porcentaje de posiciones en las que el modelo elige el mismo token que una
referencia fp32**, con *teacher forcing*: en cada posición se le da al modelo el
prefijo correcto del corpus y se compara su token más probable.

Es un filtro, no un veredicto. No ve la acumulación de error en generación
libre, los fallos raros (un carácter extraño cada muchos turnos) ni el
comportamiento a largo plazo (bucles, deriva de idioma). Sirve para descartar
variantes de formato de forma barata; un perfil se da por bueno solo después de
probarlo conversando de verdad.

## Reglas de uso

1. **Dos corpus como mínimo.** El resultado depende del texto tanto como del
   modelo. Hay dos incluidos, de registro distinto: `corpus_tecnico.txt` y
   `corpus_narrativa.txt`.
2. **McNemar sobre pares discordantes** (`mcnemar_argmax.py`), no comparar
   porcentajes: son medidas pareadas sobre las mismas posiciones.
3. **Exigir p < 0,01.** Entre 0,01 y 0,05 el resultado no es concluyente.
4. **Medir también el HNF en fp16.** Si el fp16 reproduce la referencia y el
   cuantizado no, el motor está limpio y la diferencia es del formato.
5. **Verificar la referencia antes de fiarse de ella.** Antes de usar otro motor
   como árbitro, comprobar su versión sin cuantizar contra la implementación
   oficial (`ref_transformers.py`). Si dos referencias no coinciden entre sí,
   una está mal: se trae una tercera.
6. **Gemma necesita `<bos>`.** Ollama lo antepone siempre; `BOS_EXTRA=1` en
   `ollama_next_token.py` alinea los dos lados.

## Piezas

Los programas en C++/CUDA se compilan con el resto del proyecto y quedan en
`build/` con el nombre del fichero.

| Fichero | Qué hace |
|---|---|
| `tok_codec.cpp` | Codifica y decodifica con el tokenizer del propio HNF. |
| `argmax_all_positions.cu` | Token más probable del motor en cada posición, por la ruta genérica del grafo (Qwen3, la familia Qwen3.5 con su estado lineal, Qwen4, MiniCPM5). Con un cuarto argumento guarda también los logits de cada posición (`.npy`) para `compare_forced.py`. Carga el modelo entero en una GPU. |
| `argmax_sesion.cpp` | Token más probable en cada posición por la sesión normal (colocación y caché de expertos de `helios_runtime`), así que vale para un MoE que no cabe en la gráfica. Con `ARGMAX_LOGITS=<salida.npy>` y `ARGMAX_DESDE=N`, los logits desde N para `compare_forced.py`; `ARGMAX_CTX` fija la ventana. Así se midió el QSA del Qwen4 35B. Con `ARGMAX_MTP=<salida.tsv>` y un Qwen4 con capa MTP, tras cada token la propuesta del MTP para el siguiente al siguiente junto al más probable del modelo. |
| `argmax_all_positions_gemma4.cu` | Lo mismo por la ruta de Gemma 4, generando de a un token. |
| `prefill_logits_gemma4.cu` | Prefill por lotes en una sola pasada y volcado de los logits de la última posición. Cubre el camino de prefill, que las dos anteriores no ejercen. |
| `dump_hidden_gemma4.cu` | Vuelca el estado oculto tras cada capa (`capaNN.bin`), para compararlo con los valores de `ref_gemma4.py`. |
| `logprob_secuencias.cu` | Verosimilitud de continuaciones leídas de la entrada estándar, para bancos de opción múltiple. |
| `audit_matmul_dtypes.cu` | Lista qué tipo de dato recibe cada MATMUL del grafo real: dice qué caminos del despachador están vivos. |
| `ref_qwen3.py` | Referencia fp32 de Qwen3 en numpy sobre el safetensors. No comparte código con el motor. |
| `ref_gemma4.py` | Lo mismo para Gemma 4. Con `REF_ALL_POSITIONS=1` vuelca el token más probable de cada posición; con `REF_DUMP_LAYERS=<dir>`, los valores intermedios por capa. |
| `ref_transformers.py` | Ejecuta la implementación oficial (`transformers`, fp32). Es el árbitro cuando dos referencias discrepan. Necesita `torch`. Con `REF_BF16_ALMACEN=1` guarda las capas en bf16 y calcula cada una en fp32: el Qwen3.5 9B cabe en unos 25 GB de RAM. |
| `hqs_sim.py` | Simulador de los formatos HQ4.1 y HQ5.1: permite probar variantes sobre los pesos reales sin tocar el conversor ni los kernels. |
| `mcnemar_argmax.py` | Compara dos candidatos contra una referencia común con McNemar exacto. Sin numpy. |
| `compare_logits.py` | Compara dos volcados de logits: error, correlación, KL y solapamiento top-k. |
| `compare_forced.py` | Fidelidad con el texto forzado: los logits de cada puesto (`.npy`) de uno o dos candidatos contra una referencia, con KL, el más probable, los cinco primeros y McNemar entre los dos. |
| `llama_logits.cpp` | Los logits de llama.cpp en cada puesto de unos ids, para medir un GGUF con `compare_forced.py`. No entra en el CMake: se compila contra una copia de llama.cpp (la orden va en el fichero). |
| `dist_compare.py` | Descompone el error de reconstrucción del formato en dos checkpoints, para ver si uno es más difícil de cuantizar que otro. |
| `ollama_next_token.py` | Pregunta a Ollama el siguiente token y descarta las posiciones donde la tokenización no coincide. |

## Cómo se corre

Desde la raíz del repositorio, con el proyecto compilado:

```bash
# 1. tokenizar el corpus con el tokenizer del modelo
build/tok_codec modelo.hnf enc < tools/quant_bench/corpus_narrativa.txt > toks.txt

# 2. referencia fp32
python3 tools/quant_bench/ref_qwen3.py <dir_modelo_hf> "$(cat toks.txt)" ref.bin

# 3. token más probable del motor en cada posición
build/argmax_all_positions modelo.hnf "$(cat toks.txt)" hector.bin

# 4. Ollama, si se quiere comparar (OLLAMA_MODEL elige el modelo,
#    TOK_BIN apunta a build/tok_codec)
python3 tools/quant_bench/ollama_next_token.py modelo.hnf toks.txt ollama.json 500

# 5. simular una variante del formato antes de implementarla
HQS_QMLP=7 HQS_QATT=15 HQS_EMB=15 \
  python3 tools/quant_bench/ref_qwen3.py <dir_modelo_hf> "$(cat toks.txt)" sim.bin
```

Para Gemma 4 se usan `ref_gemma4.py` (con `REF_ALL_POSITIONS=1`) y
`argmax_all_positions_gemma4`.

Variables del simulador: `HQS_QMAX` (7 = 3 bits, 15 = 4, 31 = 5) para todas las
capas, o `HQS_QMLP` y `HQS_QATT` por separado, más `HQS_EMB` para la tabla de
embeddings. `HQS_QGATE`, `HQS_QUP` y `HQS_QDOWN` sobrescriben una familia del
MLP; `HQS_LAYER_START` y `HQS_LAYER_END` limitan esos cambios a un rango de
capas. En `ref_gemma4.py`: `HQS_SIM=1`, y `HQS_GROUP` y `HQS_SCALE_BITS` para
variar la disposición.

## Bisecar una diferencia de implementación

Cuando el modelo **sin cuantizar** no coincide con la referencia, algo se
calcula distinto y hay que encontrar dónde:

```bash
# valores intermedios de la referencia; con 32 tokens basta
REF_DUMP_LAYERS=oro REF_ALL_POSITIONS=1 \
  python3 tools/quant_bench/ref_gemma4.py <dir_modelo_hf> "$(cat mini.txt)" salida.bin
# los mismos puntos en el motor
build/dump_hidden_gemma4 modelo.hnf "$(cat mini.txt)" motor
```

1. Empezar por la capa 0: un error de fórmula suele repetirse en todas las
   capas y ya se ve en la primera.
2. Comparar pieza a pieza (estado oculto, q, k, v, atención, MLP). La que se
   separe señala el kernel.
3. Si la capa 0 coincide, barrer todas: un escalón en una capa concreta es un
   error localizado; una pendiente suave es acumulación de ruido numérico.

Los volcados no se versionan: se regeneran con los comandos de arriba.
