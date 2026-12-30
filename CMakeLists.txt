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

include(cmake/compiler.cmake)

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
    src/inference_model_graph.cpp
    src/inference_model_inkling2.cpp
    src/inference_model_memory.cpp
    src/inference_model_info.cpp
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
