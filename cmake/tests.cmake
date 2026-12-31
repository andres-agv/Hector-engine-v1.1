# cmake/tests.cmake
# Las pruebas que no necesitan ningún modelo. Casi todas usan la GPU. Las que llevan pesos reales
# están en tests_model.cmake; `helios_test`, `helios_program` y `helios_keep_asserts`, en helpers.cmake.

# ============================================================================
# Base: tensores, memoria, motor y ficheros
# ============================================================================

# Ningún fichero propio pasa de 700 líneas (ver cmake/check_file_sizes.cmake).
# Fuera quedan third_party/, heredado/ (código viejo de referencia) y las tablas
# Unicode, que se generan.
add_test(NAME FileSizeTest COMMAND ${CMAKE_COMMAND}
    -DROOT=${CMAKE_SOURCE_DIR} -DMAX_LINES=700 "-DDIRS=src;kernels;tools;tests;cmake"
    "-DEXCLUDE=unicode_(tables|categories)\\.hpp$"
    -P ${CMAKE_SOURCE_DIR}/cmake/check_file_sizes.cmake)

# TensorRegistry test
helios_test(TensorRegistryTest test_tensor tests/test_tensor.cpp)

# MemoryPool test
helios_test(MemoryPoolTest test_memory tests/test_memory.cpp)

# CommandBuffer test
helios_test(CommandBufferTest test_command tests/test_command.cpp)

# Engine test
helios_test(EngineTest test_engine tests/test_engine.cpp)
helios_test(EngineCaptureTest test_engine_capture tests/test_engine_capture.cpp)

# Kernel test (CUDA)
helios_test(KernelTest test_kernels tests/test_kernels.cu)

# HNF Loader test
helios_test(HnfLoaderTest test_hnf_loader tests/test_hnf_loader.cpp)

# Lector HNFv10 con ficheros del escritor de Rust (Hector-convert-v10, `hnf10 fixtures`).
helios_program(test_hnf10 tests/test_hnf10.cpp)
add_test(NAME Hnf10ReaderTest COMMAND test_hnf10 ${CMAKE_SOURCE_DIR}/tests/data/hnf10)

# La lectura directa de los pesos en Windows: los mismos bytes que con caché.
helios_test(BulkReaderTest test_bulk_reader tests/test_bulk_reader.cpp)
set_tests_properties(BulkReaderTest PROPERTIES SKIP_RETURN_CODE 77)

# RAM disponible antes de anclar: sin modelo comprueba la regla; con modelo, que
# la carga se niega con un mensaje claro si la RAM no da.
helios_test(HostRamTest test_host_ram tests/test_host_ram.cpp)

# Ventana automática de los modelos que no caben enteros en una tarjeta. Sin modelo ni GPU.
helios_standalone(test_auto_window tests/test_auto_window.cpp)
add_test(NAME AutoWindowTest COMMAND test_auto_window)

# El JSON mínimo que comparten helios_runtime y helios_server.
helios_standalone(test_mini_json tests/test_mini_json.cpp)
add_test(NAME mini_json COMMAND test_mini_json)

# ============================================================================
# Formatos cuantizados
# ============================================================================

# HQ3.1 additive dtype/layout and CUDA GEMV
helios_test(HQ31Test test_hq31 tests/test_hq31.cu)

# FQ4 (fq4_g256, Muse Glimmer): the INT8 rows and the product against a CPU version
helios_test(FQ4MatmulTest test_fq4 tests/test_fq4.cu)
# Muse Glimmer: el borrador (convolución, los mejores de cada fila y el recorrido) contra la CPU
helios_test(GlimmerDraftKernelsTest test_glimmer_draft tests/test_glimmer_draft.cu)
# La atención de unas pocas filas con las claves partidas: anillo, ventana y K/V en FP16 y en 8 bits, contra la CPU
helios_test(GlimmerAttentionTest test_glimmer_attention tests/test_glimmer_attention.cu)
# Y su visión: pesos, normas, cabezas con RoPE, orden de los parches y rejillas
helios_test(GlimmerVisionKernelsTest test_glimmer_vision tests/test_glimmer_vision.cu)

# HQ3.1 with groups of 16 (hq31_g16): dequantization, GEMV and cuBLAS against a CPU decoder
helios_test(HQ31G16Test test_hq31_g16 tests/test_hq31_g16.cu)
helios_test(HQ31OrdenTest test_hq31_orden tests/test_hq31_orden.cu)

# Experimental HQ6.2 input-embedding lookup (no general matmul contract)
helios_test(HQ62EmbeddingTest test_hq62_embedding tests/test_hq62_embedding.cu)

# Compact HQS matrices wider than one shared-memory window must keep using the
# native chunked GEMV (Qwen2.5-Coder down_proj: K=18944).
helios_test(HqsWideKTest test_hqs_wide tests/test_hqs_wide.cu)

# Symmetric HQ4.2/HQ5.2 CPU/CUDA parity for decode, prefill and embedding.
helios_test(HqsSymmetricTest test_hqs_symmetric tests/test_hqs_symmetric.cu)

# HQS x.3 integration check.
helios_test(HqsV3Integration test_hqs_v3 tests/test_hqs_v3.cu)

# HQS v4 kernel check on synthetic blocks.
helios_test(HqsV4Kernels test_hqs_v4 tests/test_hqs_v4.cu)
helios_test(Hq8Kernels test_hq8 tests/test_hq8.cu)
helios_test(GemvVariantsTest test_gemv_variants tests/test_gemv_variants.cu)
add_executable(test_gptq tests/test_gptq.cu)
target_link_libraries(test_gptq PRIVATE helios-gptq)
add_test(NAME GptqTest COMMAND test_gptq)
add_executable(test_qwen35_refine_plan tests/test_qwen35_refine_plan.cpp tools/hnf/qwen35_refine/pesos.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/json.cpp)
target_include_directories(test_qwen35_refine_plan PRIVATE tools/hnf)
target_link_libraries(test_qwen35_refine_plan PRIVATE helios-gptq)
add_test(NAME Qwen35RefinePlanTest COMMAND test_qwen35_refine_plan)

# ============================================================================
# Atención
# ============================================================================

helios_test(FlashDecodeDefaultTest test_flash_decode_default tests/test_flash_decode_default.cpp)
helios_test(AttentionSplitTest test_attention_split tests/test_attention_split.cu)
helios_test(AttentionFlashDecodeTest test_attention_flash_decode tests/test_attention_flash_decode.cu)
helios_test(AttentionPrefillTest test_attention_prefill tests/test_attention_prefill.cu)
helios_test(AttentionPrefillGemmTest test_attention_prefill_gemm tests/test_attention_prefill_gemm.cu)
helios_test(AttentionPrefillFlashTest test_attention_prefill_flash tests/test_attention_prefill_flash.cu)
helios_test(AttentionGlobalGroupedTest test_global_grouped tests/test_global_grouped.cu)
helios_test(QsaKernelTest test_qsa_kernels tests/test_qsa_kernels.cu)

# ============================================================================
# Expertos, capas propias de Qwen y LoRA
# ============================================================================

helios_test(MoeFp4Test test_moe_fp4 tests/test_moe_fp4.cu)
helios_test(MoeCpuTest test_moe_cpu tests/test_moe_cpu.cu)

# Gated DeltaNet (Qwen3.5) contra un cálculo en CPU, de golpe y por partes
helios_test(DeltaNetTest test_delta_net tests/test_delta_net.cu)
helios_test(HyperConnTest test_hyper_conn tests/test_hyper_conn.cu)

# La LoRA de la cabeza (kernels/matmul/head_lora.cu) contra la CPU, sin modelo.
helios_test(HeadLoraTest test_head_lora tests/test_head_lora.cu)

# El KV en 8 bits (kernels/attention/kv8.cu) contra la CPU y contra los mismos kernels en FP16, sin modelo.
helios_test(Kv8Test test_kv8 tests/test_kv8.cu)

# La caché K/V descrita capa a capa: formatos y anillos mezclados, sin modelo.
helios_test(KvCacheTest test_kv_cache tests/test_kv_cache.cu)

# ============================================================================
# Gemma 4
# ============================================================================

# Gemma 4 HNF/GM4X metadata contract (no model weights or CUDA allocations)
helios_test(Gemma4MetadataTest test_gemma4_metadata tests/test_gemma4_metadata.cpp)
target_compile_definitions(test_gemma4_metadata PRIVATE
    GM4X_V2_FIXTURES="${CMAKE_SOURCE_DIR}/tests/data/gm4x-v2")

# Gemma 4 numerical primitives, isolated from graph construction
helios_test(Gemma4PrimitivesTest test_gemma4_primitives tests/test_gemma4_primitives.cu)

# Gemma 4 MoE contra una referencia generada con Transformers
helios_program(test_gemma4_moe tests/test_gemma4_moe.cu)
add_test(NAME Gemma4MoeTest COMMAND test_gemma4_moe ${CMAKE_SOURCE_DIR}/tests/data/gemma4_moe_small.bin)

# Gemma 4 complete PLE preparation path and real-weight numerical reference
helios_test(Gemma4PleTest test_gemma4_ple tests/test_gemma4_ple.cu)

# Gemma 4 heterogeneous scratch and explicit first-layer graph
helios_test(Gemma4GraphTest test_gemma4_graph tests/test_gemma4_graph.cu
    tests/gemma4_graph/sinteticas.cu tests/gemma4_graph/referencia_cpu.cu tests/gemma4_graph/capa_real.cu)

# Gemma 4 heterogeneous/shared KV layout and local/global cached attention
helios_test(Gemma4KVTest test_gemma4_kv tests/test_gemma4_kv.cu)
helios_test(Gemma4SplitTest test_gemma4_split tests/test_gemma4_split.cu)

# Gemma 4 GM4V, visual inventory and optional real block load/unload
helios_test(Gemma4VisionMetadataTest test_gemma4_vision_metadata tests/test_gemma4_vision_metadata.cpp)

# Gemma 4 RGB resize/patchify/position preprocessing (no image decoder)
helios_test(Gemma4VisionPreprocessTest test_gemma4_vision_preprocess tests/test_gemma4_vision_preprocess.cpp)

# Gemma 4 independent FP16 vision runner, verified one boundary at a time
helios_test(Gemma4VisionRunnerTest test_gemma4_vision_runner tests/test_gemma4_vision_runner.cu)

# Gemma 4 12B unified image/audio embedders against the Python oracle
helios_test(Gemma4UnifiedEmbedderTest test_gemma4_unified_embedder tests/test_gemma4_unified_embedder.cu)
helios_test(Gemma4MultimodalTest test_gemma4_multimodal tests/test_gemma4_multimodal.cu)

# ============================================================================
# Imagen y vídeo
# ============================================================================

helios_test(Flux2KernelsTest test_flux2_kernels tests/test_flux2_kernels.cu)

# Los kernels propios de Wan 2.2 contra la CPU, sin modelo.
helios_test(Wan22KernelsTest test_wan22_kernels tests/test_wan22_kernels.cu)
helios_test(Wan22LoraTest test_wan22_lora tests/test_wan22_lora.cpp)

# PNG propio (deflate sin zlib): RGB y RGBA vuelven idénticos al leerlos con stb_image.
helios_test(PngWriteTest test_png_write tests/test_png_write.cpp tools/stb_image_impl.cpp)

# H.264 con el codificador de la tarjeta (NVENC) y el MP4 (src/diffusion/video_h264.cpp), sin modelo.
helios_test(VideoH264Test test_video_h264 tests/test_video_h264.cpp)
set_tests_properties(VideoH264Test PROPERTIES SKIP_RETURN_CODE 77)

# ============================================================================
# Chat y muestreo
# ============================================================================

# Canonical text-only Gemma 4 chat framing
helios_test(ChatTemplateTest test_chat_template tests/test_chat_template.cpp)

# How a model writes tool calls, read from its template and tokenizer.
helios_test(ToolFormatTest test_tool_format tests/test_tool_format.cpp)

# CK turn framing is deterministic and model/GPU independent.
helios_test(CkPolicyTest test_ck_policy tests/test_ck_policy.cpp heredado/ck_policy.cpp)
target_include_directories(test_ck_policy PRIVATE heredado)

# El muestreador: top_k recortado a su tope, top_k 0 y top_p, sin modelo
helios_test(SamplerTest test_sampler tests/test_sampler.cu)

# The close of the reasoning written as plain pieces instead of its token (no model)
helios_standalone(test_think_close tests/test_think_close.cpp)
add_test(NAME ThinkCloseTest COMMAND test_think_close)

# Answers written as messages with a recipient (Muse Glimmer), token by token (no model)
helios_standalone(test_message_channels tests/test_message_channels.cpp)
add_test(NAME MessageChannelsTest COMMAND test_message_channels)

# What wins between the sampling in the HNF, the one fixed at start and the engine's (no model)
helios_standalone(test_model_sampling tests/test_model_sampling.cpp)
add_test(NAME ModelSamplingTest COMMAND test_model_sampling)

# Estas pruebas comprueban con assert(), que en Release (NDEBUG) no hace nada: pasaban siempre,
# fallara lo que fallara. Se les quita NDEBUG para que comprueben de verdad.
foreach(asserting test_tensor test_command test_memory test_engine test_kernels test_ck_policy
                  test_hnf_loader)
    helios_keep_asserts(${asserting})
endforeach()
