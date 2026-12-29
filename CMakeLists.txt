# CMakeLists.txt
# HELIOS ENGINE - Build Configuration
# ====================================
#
# Build (Linux):
#   mkdir build && cd build
#   cmake ..
#   make -j$(nproc)
#
# Build (Windows, desde "x64 Native Tools Command Prompt for VS 2022", con el
# CUDA Toolkit instalado):
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#
# Run tests:
#   ctest --test-dir build --output-on-failure
#

cmake_minimum_required(VERSION 3.18)
project(helios-engine LANGUAGES CXX CUDA)

# Ninja sabe qué cabeceras usa cada fichero leyendo el aviso de /showIncludes de
# MSVC, que compara byte a byte con el que CMake guardó al configurar. Con Visual
# Studio en un idioma que no sea inglés el aviso lleva letras acentuadas, cuyos
# bytes dependen de la página de códigos de la consola: si configurar y compilar
# no coinciden, Ninja se queda sin dependencias y un cambio en un .hpp no
# recompila nada, sin avisar (pasó el 2026-12-04 con el compilador en español).
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja" AND CMAKE_CXX_CL_SHOWINCLUDES_PREFIX MATCHES "[^ -~]")
    message(WARNING
        "El compilador no está en inglés (aviso de inclusión: "
        "'${CMAKE_CXX_CL_SHOWINCLUDES_PREFIX}'). Ninja puede no ver los cambios en "
        "las cabeceras y dejar binarios viejos sin avisar. Configura y compila "
        "siempre desde la misma consola y comprueba tras compilar que "
        "'ninja -C <carpeta> -t deps CMakeFiles/helios-engine.dir/src/inference_session.cpp.obj' "
        "lista cabeceras; si dice '#deps 0', reconfigura con 'cmake --fresh' y "
        "compila entero. Para evitarlo del todo, instala el paquete de idioma "
        "inglés de Visual Studio y define VSLANG=1033 antes de configurar.")
endif()

# ============================================================================
# C++ / CUDA Standards
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ============================================================================
# CUDA Architecture
# ============================================================================

# "native" detecta la GPU local (RTX 5070 = Blackwell sm_120, requiere CUDA 12.8+)
# Para builds portables usar lista explícita, p.ej. "86;89;120"
# (ojo: CUDA 13 eliminó soporte para < sm_75)
#
# Para repartir un binario: -DHELIOS_CUDA_ARCHITECTURES="75;86;89;120" (RTX 2000, 3000,
# 4000 y 5000). Lleva el código de todas y tarda varias veces más en compilar.
set(HELIOS_CUDA_ARCHITECTURES "native" CACHE STRING
    "Arquitecturas CUDA: native (la GPU de esta máquina) o una lista, p.ej. 75;86;89;120")
set(CMAKE_CUDA_ARCHITECTURES "${HELIOS_CUDA_ARCHITECTURES}")

# nvcc declara el directorio de su propio gcc. Si CXX es más nuevo, ese -L hace
# enlazar un libstdc++ viejo que no tiene los símbolos del código ya compilado.
list(FILTER CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES EXCLUDE REGEX "/gcc/")

# ============================================================================
# Compiler Flags
# ============================================================================

# Release by default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")

if(MSVC)
    # Windows: nvcc solo admite cl.exe como compilador anfitrión. Se dejan los
    # flags de optimización que CMake pone para MSVC (/O2 en Release) y se
    # añade lo que hace falta para que este código compile igual que con GCC.
    #   /utf-8   las fuentes y sus cadenas están en UTF-8
    #   /bigobj  unidades grandes (grafos, kernels con muchas plantillas)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    add_compile_definitions(
        _CRT_SECURE_NO_WARNINGS   # getenv, fopen, localtime: API estándar
        _USE_MATH_DEFINES
        NOMINMAX                  # que <windows.h> no pise std::min/std::max
        WIN32_LEAN_AND_MEAN)
    # Linux da 8 MiB de pila por hilo; Windows, 1 MiB. Igualarlo evita que
    # un desbordamiento de pila aparezca solo en este sistema.
    add_link_options(/STACK:8388608)
else()
    # Procesador para el que se compila el código de CPU. x86-64-v2 vale en cualquiera desde
    # 2009, que es lo que hace falta para repartir el binario; con "native" usa todo lo que
    # tenga el de este equipo y en uno más antiguo se cierra con «instrucción ilegal».
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(HELIOS_CPU_ARCH "x86-64-v2" CACHE STRING
            "Procesador de destino (-march): x86-64-v2 para repartir, native para este equipo")
    else()
        set(HELIOS_CPU_ARCH "" CACHE STRING "Procesador de destino (-march); vacío, el del compilador")
    endif()
    set(HELIOS_MARCH_FLAG "")
    if(HELIOS_CPU_ARCH)
        set(HELIOS_MARCH_FLAG "-march=${HELIOS_CPU_ARCH}")
    endif()

    # C++ flags
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${HELIOS_MARCH_FLAG} -DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -DDEBUG")

    # CUDA flags
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0 -DDEBUG")
endif()

# ============================================================================
# Source Files
# ============================================================================

set(ENGINE_SOURCES
    src/platform.cpp
    src/dtype.cpp
    src/optype.cpp
    src/tensor.cpp
    src/memory.cpp
    src/command.cpp
    src/engine.cpp
    src/engine_graph_segments.cpp
    src/hnf_loader.cpp
    src/hnf_loader_blocks.cpp
    src/hnf_loader_placement.cpp
    src/hnf_loader_vision.cpp
    src/hnf_loader_fuse.cpp
    src/hnf_loader_hints.cpp
    src/hnf_loader_gemma4.cpp
    src/hnf10.cpp
    src/model_capabilities.cpp
    src/multimodal_adapter.cpp
    src/mapped_weight_pipeline.cpp
    src/gemma4_ple.cpp
    src/gemma4_split.cpp
    src/gemma4_multimodal.cpp
    src/gemma4_validator.cpp
    src/gemma4_vision_validator.cpp
    src/gemma4_vision_preprocess.cpp
    src/gemma4_vision_runner.cpp
    kernels/qwen35_vision.cu
    src/gemma4_unified_embedder.cpp
    src/gemma4_unified_adapter.cpp
    src/graph_builder.cpp
    src/graph_detect.cpp
    src/graph_scratch.cpp
    src/graph_gemma4_scratch.cpp
    src/graph_blocks.cpp
    src/graph_gemma4.cpp
    src/graph_gemma4_layer.cpp
    src/graph_fuse.cpp
    src/graph_qwen4.cpp
    src/flux2_text_encoder.cpp
    src/flux2_dit.cpp
    src/flux2_vae.cpp
    src/flux2_pipeline.cpp
    src/vram_budget.cpp
    src/host_weight_streamer.cpp
    src/qimage21_text_encoder.cpp
    src/qimage21_dit.cpp
    src/qimage21_vae.cpp
    src/qimage21_pipeline.cpp
    src/qimage2512_dit.cpp
    src/wan22_dit.cpp
    src/wan22_lora.cpp
    src/safetensors.cpp
    src/head_lora.cpp
    src/peft_lora.cpp
    src/wan22_vae.cpp
    src/wan22_vae_encode.cpp
    src/wan22_photo.cpp
    src/wan22_pipeline.cpp
    src/video_h264.cpp
    src/wan22_text_encoder.cpp
    src/qimage2512_pipeline.cpp
    src/inkling2_model.cpp
    src/png_write.cpp
    src/sampler.cpp
    src/htf_tokenizer.cpp
    src/htf_tokenizer_domains.cpp
    src/htf_tokenizer_bpe.cpp
    src/htf_tokenizer_encode.cpp
    src/htf_tokenizer_unigram.cpp
    src/htf_pretokenizer.cpp
    src/chat_template.cpp
    src/tool_format.cpp
    src/expert_cache.cpp
    src/expert_cache_policy.cpp
    src/expert_cache_async.cpp
    src/expert_cache_io.cpp
    src/expert_cache_cpu.cpp
    src/expert_cache_profile.cpp
    src/expert_cache_prefill.cpp
    src/expert_cache_disk.cpp
    src/direct_file.cpp
    src/bulk_reader.cpp
    src/file_rows.cpp
    src/expert_memory.cpp
    src/moe_cpu.cpp
    src/moe_cpu_batch.cpp
    src/moe_cpu_fp4.cpp
    src/moe_cpu_hq3.cpp
    src/cpu_pool.cpp
    src/expert_cpu_rule.cpp
    src/inference_session.cpp
    src/inference_model.cpp
    src/inference_model_inkling2.cpp
    src/inkling2_vision_adapter.cpp
    src/inference_session_kv.cpp
    src/session_state_graph.cpp
    src/session_state_plain.cpp
    src/session_state_gemma4.cpp
    src/session_state_inkling2.cpp
    src/inference_session_prompt.cpp
    src/inference_session_forward.cpp
    src/inference_session_turn.cpp
    src/qwen35_vision_adapter.cpp
)

# CUDA kernels
set(KERNEL_SOURCES
    kernels/elementwise.cu
    kernels/activations.cu
    kernels/normalization.cu
    kernels/linear.cu
    kernels/gemv_fp16.cu
    kernels/head_lora.cu
    kernels/matmul_hq31.cu
    kernels/hqs_tune.cu
    kernels/matmul_hq41_hq51.cu
    kernels/matmul_hq42_hq52.cu
    kernels/matmul_hqs_v3_hq44_hq8.cu
    kernels/matmul_cublas.cu
    kernels/hqs_v3.cu
    kernels/hqs_v4.cu
    kernels/hq8.cu
    kernels/attention.cu
    kernels/attention_decode.cu
    kernels/rope.cu
    kernels/qsa.cu
    kernels/kv_cache.cu
    kernels/attention_flash_decode.cu
    kernels/attention_global_grouped.cu
    kernels/attention_prefill_gemm.cu
    kernels/attention_prefill_flash.cu
    kernels/sampling.cu
    kernels/fused_add_rmsnorm.cu
    kernels/gemma4_vision.cu
    kernels/moe.cu
    kernels/moe_split.cu
    kernels/moe_prefill_host.cu
    kernels/moe_prefill_stage.cu
    kernels/moe_fp4.cu
    kernels/moe_route.cu
    kernels/moe_shared.cu
    kernels/moe_host.cu
    kernels/delta_net.cu
    kernels/hyper_conn.cu
    kernels/flux2.cu
    kernels/dit_f32.cu
    kernels/flux2_vae.cu
    kernels/wan22.cu
    kernels/wan22_vae.cu
    kernels/inkling2.cu
    kernels/inkling2_vision.cu
    kernels/register_kernels.cpp
    kernels/register_memory_kernels.cpp
    kernels/quant_formats.cpp
    kernels/register_attention_kernels.cpp
    kernels/register_qwen_kernels.cpp
    kernels/register_flux2_kernels.cpp
    kernels/register_wan22_kernels.cpp
    kernels/register_inkling2_kernels.cpp
)

# ============================================================================
# Find CUDA Toolkit
# ============================================================================

find_package(CUDAToolkit REQUIRED)

# Preferir lo que reporta find_package: funciona con cualquier version y
# cualquier prefijo de instalacion. Las rutas fijas de abajo solo son el
# ultimo recurso — adivinar "cuda-12.6" rompia en maquinas con otra version.
set(CUDA_INCLUDE_DIR ${CUDAToolkit_INCLUDE_DIRS})
if(NOT CUDA_INCLUDE_DIR)
    set(CUDA_INCLUDE_DIR "/usr/local/cuda/include")
    if(NOT EXISTS "${CUDA_INCLUDE_DIR}/cuda_runtime.h")
        set(CUDA_INCLUDE_DIR "/usr/local/cuda-12.6/include")
    endif()
endif()

message(STATUS "CUDA include dir: ${CUDA_INCLUDE_DIR}")

# ============================================================================
# Library
# ============================================================================

add_library(helios-engine STATIC
    ${ENGINE_SOURCES}
    ${KERNEL_SOURCES}
)

target_include_directories(helios-engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CUDA_INCLUDE_DIR}
)

# HNFv10: CRC32 de zlib y xxh3-128 de libxxhash del sistema (no hay cabecera de desarrollo:
# src/hnf10.cpp declara la función con la misma ABI que xxhash.h 0.8).
if(WIN32)
    # Windows no trae ninguna de las dos de sistema.
    #  - zlib solo se usa por su CRC-32: si no aparece (vcpkg, conda...), el
    #    motor usa el de src/crc32.hpp, que da el mismo resultado.
    #  - xxhash: el paquete de vcpkg si está; si no, se baja la versión fijada
    #    y se compila su único fichero.
    # Las externas solo se buscan si se pide (-DHELIOS_SYSTEM_DEPS=ON, pensado
    # para vcpkg): una búsqueda a ciegas puede dar con las de MinGW/MSYS que
    # haya en el PATH, que no enlazan con MSVC.
    option(HELIOS_SYSTEM_DEPS "Windows: buscar zlib, xxhash y libpng ya instaladas" OFF)
    if(HELIOS_SYSTEM_DEPS)
        find_package(ZLIB QUIET)
        find_package(xxHash CONFIG QUIET)
    endif()
    if(TARGET xxHash::xxhash)
        set(XXHASH_LIBRARY xxHash::xxhash)
    else()
        include(FetchContent)
        FetchContent_Declare(helios_xxhash
            GIT_REPOSITORY https://github.com/Cyan4973/xxHash.git
            GIT_TAG e626a72bc2321cd320e953a0ccf1584cad60f363  # v0.8.3
            SOURCE_SUBDIR _sin_cmake_propio)                  # solo las fuentes
        FetchContent_MakeAvailable(helios_xxhash)
        enable_language(C)
        add_library(helios-xxhash STATIC ${helios_xxhash_SOURCE_DIR}/xxhash.c)
        set(XXHASH_LIBRARY helios-xxhash)
    endif()
else()
    find_package(ZLIB REQUIRED)
    find_library(XXHASH_LIBRARY NAMES xxhash libxxhash.so.0 PATHS /usr/lib/x86_64-linux-gnu REQUIRED)
endif()
target_link_libraries(helios-engine PUBLIC
    CUDA::cudart
    CUDA::cublas
    ${XXHASH_LIBRARY}
)
if(WIN32)
    # platform.cpp: presupuesto de memoria compartida de la GPU (gpu_shared_budget_bytes) y
    # la VRAM que usan otros procesos (contadores de rendimiento, gpu_vram_used_by_others).
    target_link_libraries(helios-engine PUBLIC dxgi pdh)
endif()
if(ZLIB_FOUND)
    target_link_libraries(helios-engine PUBLIC ZLIB::ZLIB)
else()
    target_compile_definitions(helios-engine PUBLIC HELIOS_BUILTIN_CRC32)
endif()

# ============================================================================
# Tests
# ============================================================================

# TensorRegistry test
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE helios-engine)

# MemoryPool test
add_executable(test_memory tests/test_memory.cpp)
target_link_libraries(test_memory PRIVATE helios-engine)

# CommandBuffer test
add_executable(test_command tests/test_command.cpp)
target_link_libraries(test_command PRIVATE helios-engine)

# Engine test
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE helios-engine)
add_executable(test_engine_capture tests/test_engine_capture.cpp)
target_link_libraries(test_engine_capture PRIVATE helios-engine)

# Kernel test (CUDA)
add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels PRIVATE helios-engine)

# HQ3.1 additive dtype/layout and CUDA GEMV
add_executable(test_hq31 tests/test_hq31.cu)
target_link_libraries(test_hq31 PRIVATE helios-engine)
# HQ3.1 with groups of 16 (hq31_g16): dequantization, GEMV and cuBLAS against a CPU decoder
add_executable(test_hq31_g16 tests/test_hq31_g16.cu)
target_link_libraries(test_hq31_g16 PRIVATE helios-engine)

add_executable(test_hq31_orden tests/test_hq31_orden.cu)
target_link_libraries(test_hq31_orden PRIVATE helios-engine)

# Experimental HQ6.2 input-embedding lookup (no general matmul contract)
add_executable(test_hq62_embedding tests/test_hq62_embedding.cu)
target_link_libraries(test_hq62_embedding PRIVATE helios-engine)

# Compact HQS matrices wider than one shared-memory window must keep using the
# native chunked GEMV (Qwen2.5-Coder down_proj: K=18944).
add_executable(test_hqs_wide tests/test_hqs_wide.cu)
target_link_libraries(test_hqs_wide PRIVATE helios-engine)

# Symmetric HQ4.2/HQ5.2 CPU/CUDA parity for decode, prefill and embedding.
add_executable(test_hqs_symmetric tests/test_hqs_symmetric.cu)
target_link_libraries(test_hqs_symmetric PRIVATE helios-engine)

# HNF Loader test
add_executable(test_hnf_loader tests/test_hnf_loader.cpp)
target_link_libraries(test_hnf_loader PRIVATE helios-engine)

# Gemma 4 HNF/GM4X metadata contract (no model weights or CUDA allocations)
add_executable(test_gemma4_metadata tests/test_gemma4_metadata.cpp)
target_link_libraries(test_gemma4_metadata PRIVATE helios-engine)
target_compile_definitions(test_gemma4_metadata PRIVATE
    GM4X_V2_FIXTURES="${CMAKE_SOURCE_DIR}/tests/data/gm4x-v2")

# Gemma 4 GM4V, visual inventory and optional real block load/unload
add_executable(test_gemma4_vision_metadata tests/test_gemma4_vision_metadata.cpp)
target_link_libraries(test_gemma4_vision_metadata PRIVATE helios-engine)

# Gemma 4 RGB resize/patchify/position preprocessing (no image decoder)
add_executable(test_gemma4_vision_preprocess tests/test_gemma4_vision_preprocess.cpp)
target_link_libraries(test_gemma4_vision_preprocess PRIVATE helios-engine)

# Gemma 4 independent FP16 vision runner, verified one boundary at a time
add_executable(test_gemma4_vision_runner tests/test_gemma4_vision_runner.cu)
target_link_libraries(test_gemma4_vision_runner PRIVATE helios-engine)

# Gemma 4 12B unified image/audio embedders against the Python oracle
add_executable(test_gemma4_unified_embedder tests/test_gemma4_unified_embedder.cu)
target_link_libraries(test_gemma4_unified_embedder PRIVATE helios-engine)

add_executable(test_gemma4_multimodal tests/test_gemma4_multimodal.cu)
target_link_libraries(test_gemma4_multimodal PRIVATE helios-engine)

# Gemma 4 numerical primitives, isolated from graph construction
add_executable(test_gemma4_primitives tests/test_gemma4_primitives.cu)
target_link_libraries(test_gemma4_primitives PRIVATE helios-engine)

# Gemma 4 MoE contra una referencia generada con Transformers
add_executable(test_gemma4_moe tests/test_gemma4_moe.cu)
target_link_libraries(test_gemma4_moe PRIVATE helios-engine)
add_executable(test_moe_fp4 tests/test_moe_fp4.cu)
add_executable(test_moe_cpu tests/test_moe_cpu.cu)
target_link_libraries(test_moe_fp4 PRIVATE helios-engine)
target_link_libraries(test_moe_cpu PRIVATE helios-engine)
# El muestreador: top_k recortado a su tope, top_k 0 y top_p, sin modelo
add_executable(test_sampler tests/test_sampler.cu)
target_link_libraries(test_sampler PRIVATE helios-engine)

# Gated DeltaNet (Qwen3.5) contra un cálculo en CPU, de golpe y por partes
add_executable(test_delta_net tests/test_delta_net.cu)
target_link_libraries(test_delta_net PRIVATE helios-engine)
add_executable(test_hyper_conn tests/test_hyper_conn.cu)
target_link_libraries(test_hyper_conn PRIVATE helios-engine)
add_executable(test_flux2_kernels tests/test_flux2_kernels.cu)
target_link_libraries(test_flux2_kernels PRIVATE helios-engine)

# Qwen3.5 capa a capa: vuelca cada salida para compararla con tools/qwen35/qwen35_ref.py.
# No es un add_test: necesita un HNF que no vive en el repositorio.
add_executable(qwen35_dump tools/qwen35/qwen35_dump.cu)
target_link_libraries(qwen35_dump PRIVATE helios-engine)
add_executable(inkling2_dump tools/inkling2/inkling2_dump.cu tools/stb_image_impl.cpp)
target_link_libraries(inkling2_dump PRIVATE helios-engine)
add_executable(qwen35_vision_dump tools/qwen35/qwen35_vision_dump.cu)
target_link_libraries(qwen35_vision_dump PRIVATE helios-engine)

# FLUX.2 [klein] frente a tools/flux2/flux2_ref.py. No es un add_test: necesita el HNF y los
# volcados de la referencia, que no viven en el repositorio.
add_executable(flux2_dump tools/flux2/flux2_dump.cu tools/stb_image_impl.cpp)
target_link_libraries(flux2_dump PRIVATE helios-engine)
add_executable(flux2_generate tools/flux2/flux2_generate.cu tools/stb_image_impl.cpp)
target_link_libraries(flux2_generate PRIVATE helios-engine)
add_executable(qimage21_dump tools/qimage/qimage21_dump.cu)
target_link_libraries(qimage21_dump PRIVATE helios-engine)
add_executable(qimage21_generate tools/qimage/qimage21_generate.cu tools/stb_image_impl.cpp)
target_link_libraries(qimage21_generate PRIVATE helios-engine)
add_executable(qimage2512_generate tools/qimage/qimage2512_generate.cu)
target_link_libraries(qimage2512_generate PRIVATE helios-engine)
add_executable(wan22_dump tools/wan22/wan22_dump.cu)
target_link_libraries(wan22_dump PRIVATE helios-engine)
add_executable(wan22_generate tools/wan22/wan22_generate.cu tools/stb_image_impl.cpp)
target_link_libraries(wan22_generate PRIVATE helios-engine)

# Cola MoE de una capa real contra el oraculo FP32. Necesita references/ y no es
# un add_test porque esos datos no viven en el repositorio.
add_executable(gemma4_moe_generate tools/gemma4/gemma4_moe_generate.cu)
target_link_libraries(gemma4_moe_generate PRIVATE helios-engine)

add_executable(gemma4_moe_control_replay tools/gemma4/gemma4_moe_control_replay.cu)
target_link_libraries(gemma4_moe_control_replay PRIVATE helios-engine)

# GPTQ sobre rejillas HQS para las herramientas de refinado; el runtime no enlaza cuSOLVER.
add_library(helios-gptq STATIC src/gptq.cu)
target_link_libraries(helios-gptq PUBLIC helios-engine CUDA::cublas CUDA::cusolver)
add_executable(test_gptq tests/test_gptq.cu)
target_link_libraries(test_gptq PRIVATE helios-gptq)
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
add_executable(test_qwen35_refine_plan tests/test_qwen35_refine_plan.cpp tools/hnf/qwen35_refine/pesos.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/json.cpp)
target_include_directories(test_qwen35_refine_plan PRIVATE tools/hnf)
target_link_libraries(test_qwen35_refine_plan PRIVATE helios-gptq)
add_test(NAME Qwen35RefinePlanTest COMMAND test_qwen35_refine_plan)
# Los logits de todas las posiciones, capa a capa: para medir el KL de modelos que no caben en la GPU
add_executable(qwen35_logits tools/hnf/qwen35_logits.cu
    tools/hnf/refine/json.cpp tools/hnf/refine/ficheros.cpp tools/hnf/refine/comprobar.cpp
    tools/hnf/qwen35_refine/capa.cu)
target_link_libraries(qwen35_logits PRIVATE helios-gptq)

add_executable(test_gemma4_split tests/test_gemma4_split.cu)
target_link_libraries(test_gemma4_split PRIVATE helios-engine)

add_executable(test_gemma4_moe_layer tests/test_gemma4_moe_layer.cu
    tests/gemma4_moe_layer/volcado.cu tests/gemma4_moe_layer/payloads.cu)
target_link_libraries(test_gemma4_moe_layer PRIVATE helios-engine)

# Gemma 4 complete PLE preparation path and real-weight numerical reference
add_executable(test_gemma4_ple tests/test_gemma4_ple.cu)
target_link_libraries(test_gemma4_ple PRIVATE helios-engine)

# Gemma 4 heterogeneous scratch and explicit first-layer graph
add_executable(test_gemma4_graph tests/test_gemma4_graph.cu
    tests/gemma4_graph/sinteticas.cu tests/gemma4_graph/referencia_cpu.cu tests/gemma4_graph/capa_real.cu)
target_link_libraries(test_gemma4_graph PRIVATE helios-engine)

# Gemma 4 heterogeneous/shared KV layout and local/global cached attention
add_executable(test_gemma4_kv tests/test_gemma4_kv.cu)
target_link_libraries(test_gemma4_kv PRIVATE helios-engine)

# Gemma 4 HTF3 tokenizer contract and reference vectors
add_executable(test_gemma4_tokenizer tests/test_gemma4_tokenizer.cpp)
target_link_libraries(test_gemma4_tokenizer PRIVATE helios-engine)

# Canonical text-only Gemma 4 chat framing
add_executable(test_chat_template tests/test_chat_template.cpp)
target_link_libraries(test_chat_template PRIVATE helios-engine)

# How a model writes tool calls, read from its template and tokenizer.
add_executable(test_tool_format tests/test_tool_format.cpp)
target_link_libraries(test_tool_format PRIVATE helios-engine)

# CK turn framing is deterministic and model/GPU independent.
add_executable(test_ck_policy tests/test_ck_policy.cpp heredado/ck_policy.cpp)
target_include_directories(test_ck_policy PRIVATE heredado)
target_link_libraries(test_ck_policy PRIVATE helios-engine)

# Real HNF inspector (with block loading test)
add_executable(inspect_hnf tools/hnf/inspect_hnf.cpp)
target_link_libraries(inspect_hnf PRIVATE helios-engine)

# Stable metadata-only boundary consumed by HexOS. It does not create a CUDA
# context or load model weights.
add_executable(helios_model_probe tools/hnf/helios_model_probe.cpp)
target_link_libraries(helios_model_probe PRIVATE helios-engine)

# Lector HNFv10 con ficheros del escritor de Rust (Hector-convert-v10, `hnf10 fixtures`).
add_executable(test_hnf10 tests/test_hnf10.cpp)
target_link_libraries(test_hnf10 PRIVATE helios-engine)

# Configuración efectiva clave a clave, para comparar formatos del mismo modelo.
add_executable(hnf_config_dump tools/hnf/hnf_config_dump.cpp)
target_link_libraries(hnf_config_dump PRIVATE helios-engine)

# Enable testing
enable_testing()

# Ningún fichero propio pasa de 700 líneas (ver cmake/check_file_sizes.cmake).
# Fuera quedan third_party/, heredado/ (código viejo de referencia) y las tablas
# Unicode, que se generan.
add_test(NAME FileSizeTest COMMAND ${CMAKE_COMMAND}
    -DROOT=${CMAKE_SOURCE_DIR} -DMAX_LINES=700 "-DDIRS=src;kernels;tools;tests"
    "-DEXCLUDE=unicode_(tables|categories)\\.hpp$"
    -P ${CMAKE_SOURCE_DIR}/cmake/check_file_sizes.cmake)

# Estas pruebas comprueban con assert(), que en Release (NDEBUG) no hace nada: pasaban siempre,
# fallara lo que fallara. Se les quita NDEBUG para que comprueben de verdad.
function(helios_keep_asserts target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>>
        $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
endfunction()
foreach(asserting test_tensor test_command test_memory test_engine test_kernels test_ck_policy
                  test_hnf_loader)
    helios_keep_asserts(${asserting})
endforeach()
add_test(NAME TensorRegistryTest COMMAND test_tensor)
add_test(NAME MemoryPoolTest COMMAND test_memory)
add_test(NAME CommandBufferTest COMMAND test_command)
add_test(NAME EngineTest COMMAND test_engine)
add_test(NAME EngineCaptureTest COMMAND test_engine_capture)
add_test(NAME KernelTest COMMAND test_kernels)
add_test(NAME HQ31Test COMMAND test_hq31)
add_test(NAME HQ31G16Test COMMAND test_hq31_g16)
add_test(NAME HQ31OrdenTest COMMAND test_hq31_orden)
add_test(NAME HQ62EmbeddingTest COMMAND test_hq62_embedding)
add_test(NAME HqsWideKTest COMMAND test_hqs_wide)
add_test(NAME HqsSymmetricTest COMMAND test_hqs_symmetric)
add_test(NAME HnfLoaderTest COMMAND test_hnf_loader)
add_test(NAME Gemma4MetadataTest COMMAND test_gemma4_metadata)
add_test(NAME Gemma4VisionMetadataTest COMMAND test_gemma4_vision_metadata)
add_test(NAME Gemma4VisionPreprocessTest COMMAND test_gemma4_vision_preprocess)
add_test(NAME Gemma4VisionRunnerTest COMMAND test_gemma4_vision_runner)
# Torre visual del 26B con pesos reales contra el oráculo FP32
# (tools/gemma4/gemma4_vision_oracle.py). Se salta si este equipo no tiene los ficheros.
set(HELIOS_26B_VISION_HNF
    "$ENV{HOME}/Documentos/GitHub/helios_convert_v10/output/gemma4-26b-moe-dense-hq8-gptq-vision.v10.hnf"
    CACHE FILEPATH "HNFv10 del 26B con visión para Gemma4VisionRunner26BTest")
set(HELIOS_26B_VISION_ORACLE "$ENV{HOME}/.cache/helios/gemma4_vision_oracle/26b-fp32"
    CACHE PATH "Oráculo FP32 de la torre del 26B")
add_test(NAME Gemma4VisionRunner26BTest
         COMMAND test_gemma4_vision_runner ${HELIOS_26B_VISION_HNF} ${HELIOS_26B_VISION_ORACLE})
set_tests_properties(Gemma4VisionRunner26BTest PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME Gemma4MultimodalTest COMMAND test_gemma4_multimodal)
add_test(NAME Gemma4UnifiedEmbedderTest COMMAND test_gemma4_unified_embedder)
add_test(NAME Gemma4PrimitivesTest COMMAND test_gemma4_primitives)
add_test(NAME Gemma4SplitTest COMMAND test_gemma4_split)
add_test(NAME Gemma4MoeTest COMMAND test_gemma4_moe ${CMAKE_SOURCE_DIR}/tests/data/gemma4_moe_small.bin)
add_test(NAME MoeFp4Test COMMAND test_moe_fp4)
add_test(NAME MoeCpuTest COMMAND test_moe_cpu)
add_test(NAME SamplerTest COMMAND test_sampler)
# The close of the reasoning written as plain pieces instead of its token (no model)
add_executable(test_think_close tests/test_think_close.cpp)
target_include_directories(test_think_close PRIVATE src)
add_test(NAME ThinkCloseTest COMMAND test_think_close)
# What wins between the sampling in the HNF, the one fixed at start and the engine's (no model)
add_executable(test_model_sampling tests/test_model_sampling.cpp)
target_include_directories(test_model_sampling PRIVATE src)
add_test(NAME ModelSamplingTest COMMAND test_model_sampling)
add_test(NAME DeltaNetTest COMMAND test_delta_net)
add_test(NAME HyperConnTest COMMAND test_hyper_conn)
add_test(NAME Flux2KernelsTest COMMAND test_flux2_kernels)
add_test(NAME Gemma4PleTest COMMAND test_gemma4_ple)
add_test(NAME Gemma4GraphTest COMMAND test_gemma4_graph)
add_test(NAME Gemma4KVTest COMMAND test_gemma4_kv)
add_executable(test_attention_split tests/test_attention_split.cu)
target_link_libraries(test_attention_split PRIVATE helios-engine)
add_test(NAME AttentionSplitTest COMMAND test_attention_split)
add_executable(test_attention_flash_decode tests/test_attention_flash_decode.cu)
target_link_libraries(test_attention_flash_decode PRIVATE helios-engine)
add_test(NAME AttentionFlashDecodeTest COMMAND test_attention_flash_decode)
add_executable(test_qsa_kernels tests/test_qsa_kernels.cu)
target_link_libraries(test_qsa_kernels PRIVATE helios-engine)
add_test(NAME QsaKernelTest COMMAND test_qsa_kernels)

# La LoRA de la cabeza (kernels/head_lora.cu) contra la CPU, sin modelo.
add_executable(test_head_lora tests/test_head_lora.cu)
target_link_libraries(test_head_lora PRIVATE helios-engine)
target_include_directories(test_head_lora PRIVATE kernels)
add_test(NAME HeadLoraTest COMMAND test_head_lora)
add_executable(test_flash_decode_default tests/test_flash_decode_default.cpp)
target_link_libraries(test_flash_decode_default PRIVATE helios-engine)
add_test(NAME FlashDecodeDefaultTest COMMAND test_flash_decode_default)
add_executable(test_gemv_variants tests/test_gemv_variants.cu)
target_link_libraries(test_gemv_variants PRIVATE helios-engine)
add_test(NAME GemvVariantsTest COMMAND test_gemv_variants)
add_executable(test_attention_prefill_gemm tests/test_attention_prefill_gemm.cu)
target_link_libraries(test_attention_prefill_gemm PRIVATE helios-engine)
add_test(NAME AttentionPrefillGemmTest COMMAND test_attention_prefill_gemm)
add_executable(test_attention_prefill_flash tests/test_attention_prefill_flash.cu)
target_link_libraries(test_attention_prefill_flash PRIVATE helios-engine)
add_test(NAME AttentionPrefillFlashTest COMMAND test_attention_prefill_flash)
add_executable(test_attention_split_model tests/test_attention_split_model.cu)
target_link_libraries(test_attention_split_model PRIVATE helios-engine)
add_executable(test_attention_prefill tests/test_attention_prefill.cu)
target_link_libraries(test_attention_prefill PRIVATE helios-engine)
add_test(NAME AttentionPrefillTest COMMAND test_attention_prefill)
add_executable(test_attention_prefill_model tests/test_attention_prefill_model.cu)
target_link_libraries(test_attention_prefill_model PRIVATE helios-engine)
add_test(NAME GptqTest COMMAND test_gptq)
add_test(NAME Hnf10ReaderTest COMMAND test_hnf10 ${CMAKE_SOURCE_DIR}/tests/data/hnf10)
add_test(NAME ChatTemplateTest COMMAND test_chat_template)
add_test(NAME ToolFormatTest COMMAND test_tool_format)
add_test(NAME CkPolicyTest COMMAND test_ck_policy)

# Generation test with KV cache
add_executable(test_generate_kv tests/test_generate_kv.cpp heredado/hexos_bridge.cpp)
target_include_directories(test_generate_kv PRIVATE heredado)
target_link_libraries(test_generate_kv PRIVATE helios-engine)

# Tokenizer test
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE helios-engine)

# Gemma 4 complete greedy/sampled generation through heterogeneous/shared KV
add_executable(test_gemma4_generate tests/test_gemma4_generate.cu)
target_link_libraries(test_gemma4_generate PRIVATE helios-engine)

# Gemma 4 raw-logit dump for converter quantization experiments
add_executable(gemma4_dump_logits tools/gemma4/gemma4_dump_logits.cu)
target_link_libraries(gemma4_dump_logits PRIVATE helios-engine)

add_executable(gemma4_multimodal_dump tools/gemma4/gemma4_multimodal_dump.cu)
target_link_libraries(gemma4_multimodal_dump PRIVATE helios-engine)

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

# Gemma 4 token-by-token quality calibration (NLL/entropy/top-1)
add_executable(gemma4_calibrate tools/gemma4/gemma4_calibrate.cu)
target_link_libraries(gemma4_calibrate PRIVATE helios-engine)

# ========== HELIOS CHAT (heredado) ==========
# Chat de terminal con bucle de generación y KV propios, anterior a
# InferenceSession. No recibe lo nuevo (plan de colocación, caché de expertos,
# contexto automático). Lleva además perfil, memoria y la política CK, que hoy
# son cosa del agente de Hexos. Se conserva con sus scripts de calibración
# (heredado/calibrate.py, heredado/hq31_ab.py); ver heredado/README.md.
add_executable(helios_chat heredado/helios_chat.cpp heredado/ck_policy.cpp heredado/hexos_bridge.cpp)
target_link_libraries(helios_chat PRIVATE helios-engine)

# ===== HELIOS RUNTIME (E1: eventos tipados, ruta paralela al REPL) ==========
# No sustituye a helios_chat: convive con el. helios_chat sigue siendo el
# oraculo contra el que se mide la paridad.
add_executable(test_mini_json tests/test_mini_json.cpp)
add_test(NAME mini_json COMMAND test_mini_json)

# PNG propio (deflate sin zlib): RGB y RGBA vuelven idénticos al leerlos con stb_image.
add_executable(test_png_write tests/test_png_write.cpp tools/stb_image_impl.cpp)
target_link_libraries(test_png_write PRIVATE helios-engine)
add_test(NAME PngWriteTest COMMAND test_png_write)

# La lectura directa de los pesos en Windows: los mismos bytes que con caché.
add_executable(test_bulk_reader tests/test_bulk_reader.cpp)
target_link_libraries(test_bulk_reader PRIVATE helios-engine)
add_test(NAME BulkReaderTest COMMAND test_bulk_reader)
set_tests_properties(BulkReaderTest PROPERTIES SKIP_RETURN_CODE 77)

# H.264 con el codificador de la tarjeta (NVENC) y el MP4 (src/video_h264.cpp), sin modelo.
add_executable(test_video_h264 tests/test_video_h264.cpp)
target_link_libraries(test_video_h264 PRIVATE helios-engine)
add_test(NAME VideoH264Test COMMAND test_video_h264)
set_tests_properties(VideoH264Test PROPERTIES SKIP_RETURN_CODE 77)

# Los kernels propios de Wan 2.2 contra la CPU, sin modelo.
add_executable(test_wan22_kernels tests/test_wan22_kernels.cu)
target_link_libraries(test_wan22_kernels PRIVATE helios-engine)
target_include_directories(test_wan22_kernels PRIVATE kernels)
add_test(NAME Wan22KernelsTest COMMAND test_wan22_kernels)
add_executable(test_wan22_lora tests/test_wan22_lora.cpp)
target_link_libraries(test_wan22_lora PRIVATE helios-engine)
add_test(NAME Wan22LoraTest COMMAND test_wan22_lora)

# Volcador de referencia del CK (E2): no toca CUDA, solo la politica.
add_executable(ck_dump heredado/ck_dump.cpp heredado/ck_policy.cpp)
target_include_directories(ck_dump PRIVATE src tools)

# Icono de los ejecutables que se reparten (solo Windows; en Linux lo pone el paquete).
if(WIN32)
    enable_language(RC)
    set(HELIOS_ICON_RC assets/icono/hector.rc)
endif()

# helios_runtime: main en tools/helios_runtime.cpp y sus piezas en tools/runtime/.
add_executable(helios_runtime tools/helios_runtime.cpp
    tools/runtime/salida.cpp tools/runtime/registro.cpp tools/runtime/cola.cpp
    tools/runtime/sesiones.cpp tools/runtime/turno.cpp tools/runtime/imagen.cpp
    tools/runtime/video.cpp
    ${HELIOS_ICON_RC})
target_link_libraries(helios_runtime PRIVATE helios-engine)

# helios_server: HTTP local (API compatible con OpenAI) con la página de chat
# dentro del binario. La página se vuelca a un array de bytes al configurar.
set(HELIOS_SERVER_PAGE ${CMAKE_CURRENT_SOURCE_DIR}/tools/helios_server.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${HELIOS_SERVER_PAGE})
file(READ ${HELIOS_SERVER_PAGE} HELIOS_SERVER_PAGE_HEX HEX)
string(LENGTH "${HELIOS_SERVER_PAGE_HEX}" HELIOS_SERVER_PAGE_SIZE)
math(EXPR HELIOS_SERVER_PAGE_SIZE "${HELIOS_SERVER_PAGE_SIZE} / 2")
string(REGEX REPLACE "(................................................................)" "\\1\n"
       HELIOS_SERVER_PAGE_HEX "${HELIOS_SERVER_PAGE_HEX}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," HELIOS_SERVER_PAGE_HEX "${HELIOS_SERVER_PAGE_HEX}")
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/helios_server_page.hpp CONTENT
"// Generado desde tools/helios_server.html: no editar.
#pragma once
#include <cstddef>
static const unsigned char kServerPage[] = {
${HELIOS_SERVER_PAGE_HEX}
};
static const size_t kServerPageSize = ${HELIOS_SERVER_PAGE_SIZE};
")
add_executable(helios_server tools/helios_server.cpp
    tools/server/chat.cpp tools/server/modelos.cpp tools/server/rutas.cpp
    tools/server/imagenes.cpp tools/server/ventana.cpp
    tools/stb_image_impl.cpp ${HELIOS_ICON_RC})
# stb_image es de terceros: se compila sin avisos.
if(MSVC)
    set_source_files_properties(tools/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "/w")
else()
    set_source_files_properties(tools/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()
target_link_libraries(helios_server PRIVATE helios-engine)
target_include_directories(helios_server PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
if(WIN32)
    target_link_libraries(helios_server PRIVATE ws2_32 shell32 advapi32)
endif()

# helios_server de extremo a extremo: arranca el ejecutable sin modelo y le habla
# por HTTP (carga, contexto, turnos, streaming, recorte). Se salta si este equipo
# no tiene el HNF; ocupa la GPU, así que no convive con otro servidor cargado.
set(HELIOS_TEST_GEMMA4_HNF
    "$ENV{HOME}/Documentos/GitHub/helios_convert_v10/output/gemma4-e4b-it-compacto-vision.v10.hnf"
    CACHE FILEPATH "HNF de Gemma 4 pequeño (E2B/E4B) para las pruebas con pesos reales")
add_executable(test_server_e2e tests/test_server_e2e.cpp)
if(WIN32)
    target_link_libraries(test_server_e2e PRIVATE ws2_32)
endif()
add_dependencies(test_server_e2e helios_server)
add_test(NAME ServerEndToEndTest
         COMMAND test_server_e2e $<TARGET_FILE:helios_server> ${HELIOS_TEST_GEMMA4_HNF})
set_tests_properties(ServerEndToEndTest PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

# Puente de prompts preformateados para clientes antiguos (heredado).
add_executable(helios_formatted heredado/helios_formatted.cpp)
target_link_libraries(helios_formatted PRIVATE helios-engine)
target_include_directories(helios_formatted PRIVATE src)

# Aislamiento entre sesiones sobre unos mismos pesos.
add_executable(sesiones_test tests/sesiones_test.cpp)
target_link_libraries(sesiones_test PRIVATE helios-engine)
target_include_directories(sesiones_test PRIVATE src)

# Regresiones con pesos reales. Reciben el HNF como argumento.
add_executable(test_inference_session_gemma4 tests/test_inference_session_gemma4.cpp)
helios_keep_asserts(test_inference_session_gemma4)
target_link_libraries(test_inference_session_gemma4 PRIVATE helios-engine)

add_executable(test_inference_cancellation tests/test_inference_cancellation.cpp)
target_link_libraries(test_inference_cancellation PRIVATE helios-engine)
add_executable(test_qwen35_session tests/test_qwen35_session.cpp)
target_link_libraries(test_qwen35_session PRIVATE helios-engine)

# RAM disponible antes de anclar: sin modelo comprueba la regla; con modelo, que
# la carga se niega con un mensaje claro si la RAM no da.
add_executable(test_host_ram tests/test_host_ram.cpp)
target_link_libraries(test_host_ram PRIVATE helios-engine)
target_include_directories(test_host_ram PRIVATE src)
add_test(NAME HostRamTest COMMAND test_host_ram)

# Ventana automática de los modelos que no caben enteros en una tarjeta. Sin modelo ni GPU.
add_executable(test_auto_window tests/test_auto_window.cpp)
target_include_directories(test_auto_window PRIVATE src)
add_test(NAME AutoWindowTest COMMAND test_auto_window)

# Las pruebas con pesos reales entran en CTest con el modelo como opción. Si el
# fichero no está, CTest las lista como no ejecutadas: no pasan en silencio.
# Cargan el modelo en la GPU, así que van una a una (ctest -j 1) y sin otro
# proceso que tenga un modelo cargado.
set(HELIOS_TEST_GEMMA4_16H_HNF "" CACHE FILEPATH
    "HNF de Gemma 4 con 16 cabezas de consulta para AttentionSplitModelTest")
set(HELIOS_TEST_QWEN35_HNF "" CACHE FILEPATH "HNF de la familia Qwen3.5 para Qwen35SessionTest")
set(HELIOS_TEST_FLUX2_HNF "" CACHE FILEPATH "HNF de FLUX.2 [klein] para Flux2PipelineTest")
set(HELIOS_TEST_QIMAGE21_HNF "" CACHE FILEPATH "HNF de Qwen-Image-2.1 (hex-image) para QImage21PipelineTest")
add_executable(test_qimage21_pipeline tests/test_qimage21_pipeline.cpp)
target_link_libraries(test_qimage21_pipeline PRIVATE helios-engine)
set(HELIOS_TEST_QIMAGE2512_HNF "" CACHE FILEPATH "HNF de Qwen-Image-2512 con Lightning para QImage2512PipelineTest")
set(HELIOS_TEST_WAN22_HNF "" CACHE FILEPATH "HNF de Wan 2.2 T2V-A14B con las LoRA de 4 pasos para Wan22PipelineTest y Wan22TokenizerTest")
set(HELIOS_TEST_WAN22_I2V_HNF "" CACHE FILEPATH "HNF de Wan 2.2 I2V-A14B con las LoRA de 4 pasos para Wan22PhotoPipelineTest y RuntimePhotoVideoTest")
add_executable(test_qimage2512_pipeline tests/test_qimage2512_pipeline.cpp)
target_link_libraries(test_qimage2512_pipeline PRIVATE helios-engine)
add_executable(test_wan22_pipeline tests/test_wan22_pipeline.cpp)
target_link_libraries(test_wan22_pipeline PRIVATE helios-engine)
set(HELIOS_TEST_INKLING2_HNF "" CACHE FILEPATH "HNF de Inkling 2 (vale el sintético) para Inkling2CacheTest, Inkling2RingTest y RuntimeInkling2Test")
set(HELIOS_TEST_MINICPM5_HNF "" CACHE FILEPATH "HNF de MiniCPM5 MoE (vale el sintético) para RuntimeMiniCPM5Test, RuntimeExpertosDiscoTest y MiniCPM5TokenizerTest")
add_executable(test_inkling2_cache tests/test_inkling2_cache.cpp)
target_link_libraries(test_inkling2_cache PRIVATE helios-engine)
set(HELIOS_TEST_QWEN4_QSA_HNF "" CACHE FILEPATH "Qwen4 sintético con presupuesto QSA de 64 (tools/qwen4/qwen4_sintetico.py --presupuesto 64) para Qwen4QsaTest")
add_executable(test_qwen4_qsa tests/test_qwen4_qsa.cpp)
target_link_libraries(test_qwen4_qsa PRIVATE helios-engine)
add_executable(test_inkling2_ring tests/test_inkling2_ring.cpp)
target_link_libraries(test_inkling2_ring PRIVATE helios-engine)
add_executable(test_wan22_tokenizer tests/test_wan22_tokenizer.cpp)
target_link_libraries(test_wan22_tokenizer PRIVATE helios-engine)
add_executable(test_minicpm5_tokenizer tests/test_minicpm5_tokenizer.cpp)
target_link_libraries(test_minicpm5_tokenizer PRIVATE helios-engine)
add_executable(test_flux2_pipeline tests/test_flux2_pipeline.cpp)
target_link_libraries(test_flux2_pipeline PRIVATE helios-engine)
function(helios_model_test name target model)
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:${target}>
             "-DMODEL=${model}" "-DARGS=${ARGN}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
endfunction()
# --long-ring: el recorrido largo cruza también el anillo de un modelo con visión.
helios_model_test(InferenceSessionGemma4Test test_inference_session_gemma4 "${HELIOS_TEST_GEMMA4_HNF}" --long-ring)
helios_model_test(InferenceCancellationTest test_inference_cancellation "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(AttentionPrefillModelTest test_attention_prefill_model "${HELIOS_TEST_GEMMA4_HNF}")
# Las capas reales del E4B contra la referencia de CPU (sin modelo, Gemma4GraphTest
# solo prueba las sintéticas: así esta parte se quedó atrás sin que nadie lo viera).
helios_model_test(Gemma4GraphModelTest test_gemma4_graph "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(Gemma4TokenizerModelTest test_gemma4_tokenizer "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(AttentionSplitModelTest test_attention_split_model "${HELIOS_TEST_GEMMA4_16H_HNF}")
helios_model_test(Qwen35SessionTest test_qwen35_session "${HELIOS_TEST_QWEN35_HNF}")
helios_model_test(SessionIsolationTest sesiones_test "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(HostRamModelTest test_host_ram "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(Flux2PipelineTest test_flux2_pipeline "${HELIOS_TEST_FLUX2_HNF}")
helios_model_test(QImage21PipelineTest test_qimage21_pipeline "${HELIOS_TEST_QIMAGE21_HNF}")
helios_model_test(QImage2512PipelineTest test_qimage2512_pipeline "${HELIOS_TEST_QIMAGE2512_HNF}")
helios_model_test(Wan22PipelineTest test_wan22_pipeline "${HELIOS_TEST_WAN22_HNF}")
helios_model_test(Wan22PhotoPipelineTest test_wan22_pipeline "${HELIOS_TEST_WAN22_I2V_HNF}")
helios_model_test(Wan22TokenizerTest test_wan22_tokenizer "${HELIOS_TEST_WAN22_HNF}")
helios_model_test(Inkling2CacheTest test_inkling2_cache "${HELIOS_TEST_INKLING2_HNF}")
helios_model_test(Inkling2RingTest test_inkling2_ring "${HELIOS_TEST_INKLING2_HNF}")
helios_model_test(Qwen4QsaTest test_qwen4_qsa "${HELIOS_TEST_QWEN4_QSA_HNF}")
helios_model_test(MiniCPM5TokenizerTest test_minicpm5_tokenizer "${HELIOS_TEST_MINICPM5_HNF}")
# helios_runtime en modo imagen (alfa, adjuntos RGBA), con Python sin paquetes de fuera.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME RuntimeImageTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_image.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_QIMAGE21_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeImageTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # helios_runtime en modo vídeo (MP4, progreso, cancelar a mitad de un paso, LoRA y rechazos).
    add_test(NAME RuntimeVideoTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_video.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_WAN22_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    add_test(NAME RuntimePhotoVideoTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_video.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_WAN22_I2V_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeVideoTest RuntimePhotoVideoTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # Lo del protocolo que no depende del modelo (líneas rotas, adjuntos que no cuadran, sesiones
    # que no existen): con el primer HNF de texto que haya configurado.
    set(HELIOS_PROTOCOL_HNF "")
    foreach(candidate "${HELIOS_TEST_QWEN35_HNF}" "${HELIOS_TEST_GEMMA4_HNF}" "${HELIOS_TEST_MINICPM5_HNF}")
        if(NOT HELIOS_PROTOCOL_HNF AND candidate)
            set(HELIOS_PROTOCOL_HNF "${candidate}")
        endif()
    endforeach()
    add_test(NAME RuntimeProtocolTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_protocolo.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_PROTOCOL_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeProtocolTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # La línea [prompt] del registro: dónde cambia lo que manda el cliente cuando no se reaprovecha.
    add_test(NAME RuntimePromptLogTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_registro_prompt.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_PROTOCOL_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimePromptLogTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # El protocolo de texto con el E4B: cancelar, progreso, orden, reaprovechar e imágenes en el KV.
    add_test(NAME RuntimeCancellationTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_cancellation.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_GEMMA4_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeCancellationTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # La misma prueba con ChatML y atención lineal (Qwen 3.5).
    add_test(NAME RuntimeCancellationQwenTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_cancellation.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_QWEN35_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeCancellationQwenTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # Inkling 2 por el runtime con el sintético: texto, imagen en su mensaje, rejilla y reaprovechar.
    add_test(NAME RuntimeInkling2Test COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_inkling2.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_INKLING2_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeInkling2Test PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # MiniCPM5 MoE por el runtime con el sintético: <s>, formato del motor, reaprovechar y caché de expertos.
    add_test(NAME RuntimeMiniCPM5Test COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_minicpm5.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_MINICPM5_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeMiniCPM5Test PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # LoRA sueltas de la cabeza (--lora) con el Qwen4 sintético o, si no, el MiniCPM5: se suman, se anuncian y se rechazan.
    set(HELIOS_LORA_HNF "${HELIOS_TEST_QWEN4_QSA_HNF}")
    if(NOT HELIOS_LORA_HNF)
        set(HELIOS_LORA_HNF "${HELIOS_TEST_MINICPM5_HNF}")
    endif()
    add_test(NAME RuntimeLoraTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_lora.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_LORA_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeLoraTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
    # Expertos en la reserva de RAM con el 26B: mismo texto intercambiando antes de cada capa y después.
    add_test(NAME RuntimeReservaTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_reserva.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_26B_VISION_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeReservaTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 1800)
    # Expertos que no caben ni en la RAM: mismo texto leyéndolos del disco que con la reserva entera.
    add_test(NAME RuntimeExpertosDiscoTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_expertos_disco.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_MINICPM5_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    # Lo mismo con el Qwen4, que además lee su tabla de n-gramas del mismo fichero.
    add_test(NAME RuntimeExpertosDiscoQwen4Test COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_expertos_disco.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_QWEN4_QSA_HNF}" "-DARGS=8;una" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeExpertosDiscoTest RuntimeExpertosDiscoQwen4Test PROPERTIES
                         SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
endif()

# ============================================================================
# Info
# ============================================================================

message(STATUS "")
message(STATUS "=== HELIOS ENGINE ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "")

# HQS x.3 integration check.
add_executable(test_hqs_v3 tests/test_hqs_v3.cu)
target_link_libraries(test_hqs_v3 PRIVATE helios-engine)
add_test(NAME HqsV3Integration COMMAND test_hqs_v3)

# HQS v4 kernel check on synthetic blocks.
add_executable(test_hqs_v4 tests/test_hqs_v4.cu)
target_include_directories(test_hqs_v4 PRIVATE kernels)
target_link_libraries(test_hqs_v4 PRIVATE helios-engine)
add_test(NAME HqsV4Kernels COMMAND test_hqs_v4)

add_executable(test_hq8 tests/test_hq8.cu)
target_include_directories(test_hq8 PRIVATE kernels)
target_link_libraries(test_hq8 PRIVATE helios-engine)
add_test(NAME Hq8Kernels COMMAND test_hq8)

add_executable(test_global_grouped tests/test_global_grouped.cu)
target_link_libraries(test_global_grouped PRIVATE helios-engine)
add_test(NAME AttentionGlobalGroupedTest COMMAND test_global_grouped)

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
    target_include_directories(${bench_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endforeach()
