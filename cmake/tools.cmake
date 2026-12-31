# cmake/tools.cmake
# Herramientas de tools/: inspección y refinado de HNF, volcados para comparar con las referencias,
# generadores de línea de comandos y bancos de medición. No se reparten.

# ============================================================================
# HNF: inspección y refinado
# ============================================================================

# Real HNF inspector (with block loading test)
helios_program(inspect_hnf tools/hnf/inspect_hnf.cpp)

# Stable metadata-only boundary consumed by HexOS. It does not create a CUDA
# context or load model weights.
helios_program(helios_model_probe tools/hnf/helios_model_probe.cpp)

# Configuración efectiva clave a clave, para comparar formatos del mismo modelo.
helios_program(hnf_config_dump tools/hnf/hnf_config_dump.cpp)

# GPTQ sobre rejillas HQS para las herramientas de refinado; el runtime no enlaza cuSOLVER.
add_library(helios-gptq STATIC src/quant/gptq.cu)
target_link_libraries(helios-gptq PUBLIC helios-engine CUDA::cublas CUDA::cusolver)
add_executable(hnf_refine tools/hnf/hnf_refine.cu
    tools/hnf/refine/json.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/comprobar.cpp
    tools/hnf/refine/capa.cu tools/hnf/refine/importancia.cu tools/hnf/refine/gptq_capa.cu)
target_link_libraries(hnf_refine PRIVATE helios-gptq)
add_executable(qwen35_refine tools/hnf/qwen35_refine.cu
    tools/hnf/refine/json.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/comprobar.cpp
    tools/hnf/qwen35_refine/pesos.cpp tools/hnf/qwen35_refine/capa.cu tools/hnf/qwen35_refine/mlp.cu
    tools/hnf/qwen35_refine/refinador.cu tools/hnf/qwen35_refine/atencion.cu
    tools/hnf/qwen35_refine/uso.cpp)
target_link_libraries(qwen35_refine PRIVATE helios-gptq)

# Los logits de todas las posiciones, capa a capa: para medir el KL de modelos que no caben en la GPU
add_executable(qwen35_logits tools/hnf/qwen35_logits.cu
    tools/hnf/refine/json.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/comprobar.cpp
    tools/hnf/qwen35_refine/capa.cu)
target_link_libraries(qwen35_logits PRIVATE helios-gptq)

# ============================================================================
# Texto: volcados y calibración
# ============================================================================

# Qwen3.5 capa a capa: vuelca cada salida para compararla con tools/qwen35/qwen35_ref.py.
# No es un add_test: necesita un HNF que no vive en el repositorio.
helios_program(qwen35_dump tools/qwen35/qwen35_dump.cu)
helios_program(qwen35_vision_dump tools/qwen35/qwen35_vision_dump.cu)
helios_program(inkling2_dump tools/inkling2/inkling2_dump.cu tools/stb_image_impl.cpp)
helios_program(glimmer_dump tools/glimmer/glimmer_dump.cu)
helios_program(glimmer_draft_dump tools/glimmer/glimmer_draft_dump.cu)
helios_program(glimmer_vision_dump tools/glimmer/glimmer_vision_dump.cu tools/stb_image_impl.cpp)

# Gemma 4 raw-logit dump for converter quantization experiments
helios_program(gemma4_dump_logits tools/gemma4/gemma4_dump_logits.cu)
helios_program(gemma4_multimodal_dump tools/gemma4/gemma4_multimodal_dump.cu)

# Gemma 4 token-by-token quality calibration (NLL/entropy/top-1)
helios_program(gemma4_calibrate tools/gemma4/gemma4_calibrate.cu)

# Cola MoE de una capa real contra el oraculo FP32. Necesita references/ y no es
# un add_test porque esos datos no viven en el repositorio.
helios_program(gemma4_moe_generate tools/gemma4/gemma4_moe_generate.cu)
helios_program(gemma4_moe_control_replay tools/gemma4/gemma4_moe_control_replay.cu)

# V6 product probe: PNG decoding remains a CLI dependency; the engine API
# continues to consume dependency-free RGB8 buffers supplied by HexOS/UI.
if(NOT WIN32 OR HELIOS_SYSTEM_DEPS)
    find_package(PNG QUIET)
endif()
if(PNG_FOUND)
    add_executable(gemma4_vision_chat tools/gemma4/gemma4_vision_chat.cu)
    target_link_libraries(gemma4_vision_chat PRIVATE helios-engine PNG::PNG)
else()
    message(STATUS "libpng not found: gemma4_vision_chat V6 will not be built")
endif()

# ============================================================================
# Imagen y vídeo
# ============================================================================

# FLUX.2 [klein] frente a tools/flux2/flux2_ref.py. No es un add_test: necesita el HNF y los
# volcados de la referencia, que no viven en el repositorio.
helios_program(flux2_dump tools/flux2/flux2_dump.cu tools/stb_image_impl.cpp)
helios_program(flux2_generate tools/flux2/flux2_generate.cu tools/stb_image_impl.cpp)
helios_program(qimage21_dump tools/qimage/qimage21_dump.cu)
helios_program(qimage21_generate tools/qimage/qimage21_generate.cu tools/stb_image_impl.cpp)
helios_program(qimage2512_generate tools/qimage/qimage2512_generate.cu)
helios_program(wan22_dump tools/wan22/wan22_dump.cu)
helios_program(wan22_generate tools/wan22/wan22_generate.cu tools/stb_image_impl.cpp)

# ============================================================================
# Medición
# ============================================================================

# Bancos y sondas de medición. No son pruebas: se compilan para que no se
# queden atrás cuando cambia el motor. Necesitan un HNF real para ejecutarse;
# tools/quant_bench/README.md explica cada uno.
foreach(bench
        tools/bench/bench_gemv.cu
        tools/bench/bench_gemv_hq51.cu
        tools/bench/bench_gemv_hq44.cu
        tools/bench/bench_expertos_cpu.cpp
        tools/bench/bench_gemv_hq31.cu
        tools/bench/gemv_batched_prototype.cu
        tools/quant_bench/argmax_all_positions.cu
        tools/quant_bench/argmax_all_positions_gemma4.cu
        tools/quant_bench/argmax_sesion.cpp
        tools/quant_bench/audit_matmul_dtypes.cu
        tools/quant_bench/dump_hidden_gemma4.cu
        tools/quant_bench/logprob_secuencias.cu
        tools/quant_bench/prefill_logits_gemma4.cu
        tools/quant_bench/tok_codec.cpp)
    get_filename_component(bench_name ${bench} NAME_WE)
    add_executable(${bench_name} ${bench})
    target_link_libraries(${bench_name} PRIVATE helios-engine)
endforeach()
