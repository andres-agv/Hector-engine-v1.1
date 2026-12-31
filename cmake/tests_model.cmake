# cmake/tests_model.cmake
# Las pruebas con pesos reales y las opciones que dicen dónde está cada modelo.

# ============================================================================
# Dónde está cada modelo
# ============================================================================

# Las pruebas con pesos reales entran en CTest con el modelo como opción. Si el
# fichero no está, CTest las lista como no ejecutadas: no pasan en silencio.
# Cargan el modelo en la GPU, así que van una a una (ctest -j 1) y sin otro
# proceso que tenga un modelo cargado.
set(HELIOS_TEST_GEMMA4_HNF
    "$ENV{HOME}/Documentos/GitHub/helios_convert_v10/output/gemma4-e4b-it-compacto-vision.v10.hnf"
    CACHE FILEPATH "HNF de Gemma 4 pequeño (E2B/E4B) para las pruebas con pesos reales")
set(HELIOS_TEST_GEMMA4_16H_HNF "" CACHE FILEPATH
    "HNF de Gemma 4 con 16 cabezas de consulta para AttentionSplitModelTest")
set(HELIOS_TEST_QWEN35_HNF "" CACHE FILEPATH "HNF de la familia Qwen3.5 para Qwen35SessionTest")
set(HELIOS_TEST_FLUX2_HNF "" CACHE FILEPATH "HNF de FLUX.2 [klein] para Flux2PipelineTest")
set(HELIOS_TEST_QIMAGE21_HNF "" CACHE FILEPATH "HNF de Qwen-Image-2.1 (hex-image) para QImage21PipelineTest")
set(HELIOS_TEST_QIMAGE2512_HNF "" CACHE FILEPATH "HNF de Qwen-Image-2512 con Lightning para QImage2512PipelineTest")
set(HELIOS_TEST_WAN22_HNF "" CACHE FILEPATH "HNF de Wan 2.2 T2V-A14B con las LoRA de 4 pasos para Wan22PipelineTest y Wan22TokenizerTest")
set(HELIOS_TEST_WAN22_I2V_HNF "" CACHE FILEPATH "HNF de Wan 2.2 I2V-A14B con las LoRA de 4 pasos para Wan22PhotoPipelineTest y RuntimePhotoVideoTest")
set(HELIOS_TEST_INKLING2_HNF "" CACHE FILEPATH "HNF de Inkling 2 (vale el sintético) para Inkling2CacheTest, Inkling2RingTest y RuntimeInkling2Test")
set(HELIOS_TEST_MINICPM5_HNF "" CACHE FILEPATH "HNF de MiniCPM5 MoE (vale el sintético) para RuntimeMiniCPM5Test, RuntimeExpertosDiscoTest y MiniCPM5TokenizerTest")
set(HELIOS_TEST_GLIMMER_HNF "" CACHE FILEPATH "HNF de Muse Glimmer sintético (tools/glimmer/glimmer_sintetico.py) para GlimmerRingTest y RuntimeGlimmerTest")
set(HELIOS_TEST_QWEN4_QSA_HNF "" CACHE FILEPATH "Qwen4 sintético con presupuesto QSA de 64 (tools/qwen4/qwen4_sintetico.py --presupuesto 64) para Qwen4QsaTest")

# ============================================================================
# Sesiones y modelos de texto
# ============================================================================

# Regresiones con pesos reales. Reciben el HNF como argumento.
helios_program(test_inference_session_gemma4 tests/test_inference_session_gemma4.cpp)
helios_keep_asserts(test_inference_session_gemma4)

# --long-ring: el recorrido largo cruza también el anillo de un modelo con visión.
helios_model_test(InferenceSessionGemma4Test test_inference_session_gemma4 "${HELIOS_TEST_GEMMA4_HNF}" --long-ring)
helios_program(test_inference_cancellation tests/test_inference_cancellation.cpp)
helios_model_test(InferenceCancellationTest test_inference_cancellation "${HELIOS_TEST_GEMMA4_HNF}")

# Aislamiento entre sesiones sobre unos mismos pesos.
helios_program(sesiones_test tests/sesiones_test.cpp)
helios_model_test(SessionIsolationTest sesiones_test "${HELIOS_TEST_GEMMA4_HNF}")
helios_model_test(HostRamModelTest test_host_ram "${HELIOS_TEST_GEMMA4_HNF}")
helios_program(test_attention_prefill_model tests/test_attention_prefill_model.cu)
helios_model_test(AttentionPrefillModelTest test_attention_prefill_model "${HELIOS_TEST_GEMMA4_HNF}")
helios_program(test_attention_split_model tests/test_attention_split_model.cu)
helios_model_test(AttentionSplitModelTest test_attention_split_model "${HELIOS_TEST_GEMMA4_16H_HNF}")

# Las capas reales del E4B contra la referencia de CPU (sin modelo, Gemma4GraphTest
# solo prueba las sintéticas: así esta parte se quedó atrás sin que nadie lo viera).
helios_model_test(Gemma4GraphModelTest test_gemma4_graph "${HELIOS_TEST_GEMMA4_HNF}")

# Gemma 4 HTF3 tokenizer contract and reference vectors
helios_program(test_gemma4_tokenizer tests/test_gemma4_tokenizer.cpp)
helios_model_test(Gemma4TokenizerModelTest test_gemma4_tokenizer "${HELIOS_TEST_GEMMA4_HNF}")
helios_program(test_qwen35_session tests/test_qwen35_session.cpp)
helios_model_test(Qwen35SessionTest test_qwen35_session "${HELIOS_TEST_QWEN35_HNF}")
helios_program(test_qwen4_qsa tests/test_qwen4_qsa.cpp)
helios_model_test(Qwen4QsaTest test_qwen4_qsa "${HELIOS_TEST_QWEN4_QSA_HNF}")
helios_program(test_minicpm5_tokenizer tests/test_minicpm5_tokenizer.cpp)
helios_model_test(MiniCPM5TokenizerTest test_minicpm5_tokenizer "${HELIOS_TEST_MINICPM5_HNF}")
helios_program(test_inkling2_cache tests/test_inkling2_cache.cpp)
helios_model_test(Inkling2CacheTest test_inkling2_cache "${HELIOS_TEST_INKLING2_HNF}")
helios_program(test_inkling2_ring tests/test_inkling2_ring.cpp)
helios_model_test(Inkling2RingTest test_inkling2_ring "${HELIOS_TEST_INKLING2_HNF}")
# Muse Glimmer con el sintético (tools/glimmer/glimmer_sintetico.py): el anillo contra la caché entera.
helios_program(test_glimmer_ring tests/test_glimmer_ring.cpp)
helios_model_test(GlimmerRingTest test_glimmer_ring "${HELIOS_TEST_GLIMMER_HNF}")
# El borrador: los logits de los puestos que salen de un paso anterior, contra los de calcularlos uno a uno.
helios_program(test_glimmer_ahead tests/test_glimmer_ahead.cpp)
helios_model_test(GlimmerAheadTest test_glimmer_ahead "${HELIOS_TEST_GLIMMER_HNF}")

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

# ============================================================================
# Imagen y vídeo
# ============================================================================

helios_program(test_flux2_pipeline tests/test_flux2_pipeline.cpp)
helios_model_test(Flux2PipelineTest test_flux2_pipeline "${HELIOS_TEST_FLUX2_HNF}")
helios_program(test_qimage21_pipeline tests/test_qimage21_pipeline.cpp)
helios_model_test(QImage21PipelineTest test_qimage21_pipeline "${HELIOS_TEST_QIMAGE21_HNF}")
helios_program(test_qimage2512_pipeline tests/test_qimage2512_pipeline.cpp)
helios_model_test(QImage2512PipelineTest test_qimage2512_pipeline "${HELIOS_TEST_QIMAGE2512_HNF}")
helios_program(test_wan22_pipeline tests/test_wan22_pipeline.cpp)
helios_model_test(Wan22PipelineTest test_wan22_pipeline "${HELIOS_TEST_WAN22_HNF}")
helios_model_test(Wan22PhotoPipelineTest test_wan22_pipeline "${HELIOS_TEST_WAN22_I2V_HNF}")
helios_program(test_wan22_tokenizer tests/test_wan22_tokenizer.cpp)
helios_model_test(Wan22TokenizerTest test_wan22_tokenizer "${HELIOS_TEST_WAN22_HNF}")

# ============================================================================
# Los ejecutables de punta a punta
# ============================================================================

# helios_server de extremo a extremo: arranca el ejecutable sin modelo y le habla
# por HTTP (carga, contexto, turnos, streaming, recorte). Se salta si este equipo
# no tiene el HNF; ocupa la GPU, así que no convive con otro servidor cargado.
helios_standalone(test_server_e2e tests/test_server_e2e.cpp)
if(WIN32)
    target_link_libraries(test_server_e2e PRIVATE ws2_32)
endif()
add_dependencies(test_server_e2e helios_server)
add_test(NAME ServerEndToEndTest
         COMMAND test_server_e2e $<TARGET_FILE:helios_server> ${HELIOS_TEST_GEMMA4_HNF})
set_tests_properties(ServerEndToEndTest PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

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
    # Muse Glimmer por el runtime con el sintético: formato, reaprovechar, anillo, razonamiento y reparto.
    add_test(NAME RuntimeGlimmerTest COMMAND ${CMAKE_COMMAND} -DEXE=${Python3_EXECUTABLE}
             "-DPRE=${CMAKE_CURRENT_SOURCE_DIR}/tests/test_runtime_glimmer.py;$<TARGET_FILE:helios_runtime>"
             "-DMODEL=${HELIOS_TEST_GLIMMER_HNF}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(RuntimeGlimmerTest PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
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
# Se compilan, pero se lanzan a mano con sus datos
# ============================================================================

# Tokenizer test
helios_program(test_tokenizer tests/test_tokenizer.cpp)

# Generation test with KV cache
helios_program(test_generate_kv tests/test_generate_kv.cpp heredado/hexos_bridge.cpp)
target_include_directories(test_generate_kv PRIVATE heredado)

# Gemma 4 complete greedy/sampled generation through heterogeneous/shared KV
helios_program(test_gemma4_generate tests/test_gemma4_generate.cu)
helios_program(test_gemma4_moe_layer tests/test_gemma4_moe_layer.cu
    tests/gemma4_moe_layer/volcado.cu tests/gemma4_moe_layer/payloads.cu)
