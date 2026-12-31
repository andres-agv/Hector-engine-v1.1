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
        "'ninja -C <carpeta> -t deps CMakeFiles/helios-engine.dir/src/inference/inference_session.cpp.obj' "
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

include(cmake/compiler.cmake)

# ============================================================================
# Source Files
# ============================================================================

set(ENGINE_SOURCES
    # src/core/: tensores, memoria, órdenes, el motor y lo que depende del sistema
    src/core/platform.cpp
    src/core/dtype.cpp
    src/core/optype.cpp
    src/core/tensor.cpp
    src/core/memory.cpp
    src/core/command.cpp
    src/core/engine.cpp
    src/core/engine_graph_segments.cpp
    src/core/vram_budget.cpp
    src/core/cpu_pool.cpp
    # src/io/: lectura de ficheros
    src/io/safetensors.cpp
    src/io/direct_file.cpp
    src/io/bulk_reader.cpp
    src/io/file_rows.cpp
    # src/hnf/: el fichero del modelo y sus pesos
    src/hnf/hnf_loader.cpp
    src/hnf/hnf_loader_blocks.cpp
    src/hnf/hnf_loader_placement.cpp
    src/hnf/hnf_loader_vision.cpp
    src/hnf/hnf_loader_fuse.cpp
    src/hnf/hnf_loader_hints.cpp
    src/hnf/hnf_loader_gemma4.cpp
    src/hnf/hnf10.cpp
    src/hnf/model_capabilities.cpp
    src/hnf/mapped_weight_pipeline.cpp
    src/hnf/host_weight_streamer.cpp
    # src/tokenizer/: tokenizer y plantillas de chat
    src/tokenizer/htf_tokenizer.cpp
    src/tokenizer/htf_tokenizer_domains.cpp
    src/tokenizer/htf_tokenizer_bpe.cpp
    src/tokenizer/htf_tokenizer_encode.cpp
    src/tokenizer/htf_tokenizer_unigram.cpp
    src/tokenizer/htf_pretokenizer.cpp
    src/tokenizer/chat_template.cpp
    src/tokenizer/tool_format.cpp
    # src/graph/: los grafos de los modelos de texto
    src/graph/graph_builder.cpp
    src/graph/graph_detect.cpp
    src/graph/graph_scratch.cpp
    src/graph/graph_gemma4_scratch.cpp
    src/graph/graph_blocks.cpp
    src/graph/graph_gemma4.cpp
    src/graph/graph_gemma4_layer.cpp
    src/graph/graph_fuse.cpp
    src/graph/graph_qwen4.cpp
    # src/inference/: cargar un modelo, sesiones y turnos
    src/inference/head_lora.cpp
    src/inference/peft_lora.cpp
    src/inference/sampler.cpp
    src/inference/inference_session.cpp
    src/inference/inference_model.cpp
    src/inference/inference_model_graph.cpp
    src/inference/inference_model_inkling2.cpp
    src/inference/inference_model_glimmer.cpp
    src/inference/inference_model_memory.cpp
    src/inference/inference_model_info.cpp
    src/inference/inference_session_kv.cpp
    src/inference/session_state_graph.cpp
    src/inference/session_state_plain.cpp
    src/inference/session_state_gemma4.cpp
    src/inference/session_state_inkling2.cpp
    src/inference/session_state_glimmer.cpp
    src/inference/inference_session_prompt.cpp
    src/inference/inference_session_forward.cpp
    src/inference/inference_session_turn.cpp
    # src/experts/: expertos de los MoE: caché, disco y CPU
    src/experts/expert_cache.cpp
    src/experts/expert_cache_policy.cpp
    src/experts/expert_cache_async.cpp
    src/experts/expert_cache_io.cpp
    src/experts/expert_cache_cpu.cpp
    src/experts/expert_cache_profile.cpp
    src/experts/expert_cache_prefill.cpp
    src/experts/expert_cache_disk.cpp
    src/experts/expert_memory.cpp
    src/experts/moe_cpu.cpp
    src/experts/moe_cpu_batch.cpp
    src/experts/moe_cpu_fp4.cpp
    src/experts/moe_cpu_hq3.cpp
    src/experts/expert_cpu_rule.cpp
    # src/vision/: adjuntos y visión de Qwen
    src/vision/multimodal_adapter.cpp
    src/vision/qwen35_vision_adapter.cpp
    # src/gemma4/
    src/gemma4/gemma4_ple.cpp
    src/gemma4/gemma4_split.cpp
    src/gemma4/gemma4_multimodal.cpp
    src/gemma4/gemma4_validator.cpp
    src/gemma4/gemma4_vision_validator.cpp
    src/gemma4/gemma4_vision_preprocess.cpp
    src/gemma4/gemma4_vision_runner.cpp
    src/gemma4/gemma4_unified_embedder.cpp
    src/gemma4/gemma4_unified_adapter.cpp
    # src/inkling2/
    src/inkling2/inkling2_model.cpp
    src/inkling2/inkling2_vision_adapter.cpp
    # src/glimmer/
    src/glimmer/glimmer_model.cpp
    src/glimmer/glimmer_draft.cpp
    src/glimmer/glimmer_vision.cpp
    src/glimmer/glimmer_vision_adapter.cpp
    # src/diffusion/: imagen y vídeo
    src/diffusion/video_h264.cpp
    src/diffusion/png_write.cpp
    # src/diffusion/flux2/
    src/diffusion/flux2/flux2_text_encoder.cpp
    src/diffusion/flux2/flux2_dit.cpp
    src/diffusion/flux2/flux2_vae.cpp
    src/diffusion/flux2/flux2_pipeline.cpp
    # src/diffusion/qimage/
    src/diffusion/qimage/qimage21_text_encoder.cpp
    src/diffusion/qimage/qimage21_dit.cpp
    src/diffusion/qimage/qimage21_vae.cpp
    src/diffusion/qimage/qimage21_pipeline.cpp
    src/diffusion/qimage/qimage2512_dit.cpp
    src/diffusion/qimage/qimage2512_pipeline.cpp
    # src/diffusion/wan22/
    src/diffusion/wan22/wan22_dit.cpp
    src/diffusion/wan22/wan22_lora.cpp
    src/diffusion/wan22/wan22_vae.cpp
    src/diffusion/wan22/wan22_vae_encode.cpp
    src/diffusion/wan22/wan22_photo.cpp
    src/diffusion/wan22/wan22_pipeline.cpp
    src/diffusion/wan22/wan22_text_encoder.cpp
)

# CUDA kernels
set(KERNEL_SOURCES
    # kernels/basic/
    kernels/basic/elementwise.cu
    kernels/basic/activations.cu
    kernels/basic/normalization.cu
    kernels/basic/rope.cu
    kernels/basic/sampling.cu
    kernels/basic/fused_add_rmsnorm.cu
    # kernels/matmul/
    kernels/matmul/linear.cu
    kernels/matmul/gemv_fp16.cu
    kernels/matmul/head_lora.cu
    kernels/matmul/matmul_fq4.cu
    kernels/matmul/matmul_hq31.cu
    kernels/matmul/hqs_tune.cu
    kernels/matmul/matmul_hq41_hq51.cu
    kernels/matmul/matmul_hq42_hq52.cu
    kernels/matmul/matmul_hqs_v3_hq44_hq8.cu
    kernels/matmul/matmul_cublas.cu
    kernels/matmul/hqs_v3.cu
    kernels/matmul/hqs_v4.cu
    kernels/matmul/hq8.cu
    kernels/matmul/quant_formats.cpp
    # kernels/attention/
    kernels/attention/attention.cu
    kernels/attention/attention_decode.cu
    kernels/attention/qsa.cu
    kernels/attention/kv_cache.cu
    kernels/attention/kv8.cu
    kernels/attention/attention_flash_decode_kv8.cu
    kernels/attention/attention_flash_decode.cu
    kernels/attention/attention_global_grouped.cu
    kernels/attention/attention_prefill_gemm.cu
    kernels/attention/attention_prefill_flash.cu
    kernels/attention/attention_prefill_flash_hd128.cu
    # kernels/moe/
    kernels/moe/moe.cu
    kernels/moe/moe_split.cu
    kernels/moe/moe_prefill_host.cu
    kernels/moe/moe_prefill_stage.cu
    kernels/moe/moe_fp4.cu
    kernels/moe/moe_route.cu
    kernels/moe/moe_shared.cu
    kernels/moe/moe_host.cu
    # kernels/models/
    kernels/models/gemma4_vision.cu
    kernels/models/qwen35_vision.cu
    kernels/models/delta_net.cu
    kernels/models/hyper_conn.cu
    kernels/models/flux2.cu
    kernels/models/dit_f32.cu
    kernels/models/flux2_vae.cu
    kernels/models/wan22.cu
    kernels/models/wan22_vae.cu
    kernels/models/inkling2.cu
    kernels/models/inkling2_vision.cu
    kernels/models/glimmer.cu
    kernels/models/glimmer_attention.cu
    kernels/models/glimmer_draft.cu
    kernels/models/glimmer_vision.cu
    # kernels/register/
    kernels/register/register_kernels.cpp
    kernels/register/register_memory_kernels.cpp
    kernels/register/register_attention_kernels.cpp
    kernels/register/register_qwen_kernels.cpp
    kernels/register/register_flux2_kernels.cpp
    kernels/register/register_wan22_kernels.cpp
    kernels/register/register_inkling2_kernels.cpp
    kernels/register/register_glimmer_kernels.cpp
)

# Una cabecera se incluye por su nombre, sin carpeta: #include "engine.hpp". Por eso los nombres no se
# repiten entre carpetas, y una carpeta nueva se añade aquí.
set(HELIOS_INCLUDE_DIRS)
foreach(dir
        src/core
        src/io
        src/hnf
        src/tokenizer
        src/graph
        src/inference
        src/experts
        src/vision
        src/gemma4
        src/inkling2
        src/glimmer
        src/quant
        src/diffusion
        src/diffusion/flux2
        src/diffusion/qimage
        src/diffusion/wan22
        kernels
        kernels/basic
        kernels/matmul
        kernels/attention
        kernels/moe
        kernels/models
        kernels/register)
    list(APPEND HELIOS_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/${dir})
endforeach()

# ============================================================================
# Find CUDA Toolkit
# ============================================================================

# Las bibliotecas, del mismo CUDA que el compilador. Con dos versiones instaladas se compilaba con una y se enlazaba con
# otra: cudaMemAdvise cambió de firma en CUDA 13 y con la biblioteca del 12 daba «invalid device ordinal» (2026-12-31).
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
    set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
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
    ${HELIOS_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIR}
)

include(cmake/dependencies.cmake)

# ============================================================================
# Programs, tools and tests
# ============================================================================

# Una prueba nueva sin modelo va en cmake/tests.cmake; con modelo, en cmake/tests_model.cmake.
enable_testing()
include(cmake/helpers.cmake)
include(cmake/programs.cmake)
include(cmake/tools.cmake)
include(cmake/tests.cmake)
include(cmake/tests_model.cmake)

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
