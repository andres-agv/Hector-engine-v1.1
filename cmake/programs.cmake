# cmake/programs.cmake
# Los ejecutables: helios_runtime y helios_server, que son los que se reparten, y los heredados.

# Icono de los ejecutables que se reparten (solo Windows; en Linux lo pone el paquete).
if(WIN32)
    enable_language(RC)
    set(HELIOS_ICON_RC assets/icono/hector.rc)
endif()

# helios_runtime: main en tools/helios_runtime.cpp y sus piezas en tools/runtime/.
helios_program(helios_runtime tools/helios_runtime.cpp
    tools/runtime/salida.cpp tools/runtime/registro.cpp tools/runtime/cola.cpp
    tools/runtime/sesiones.cpp tools/runtime/turno.cpp tools/runtime/imagen.cpp
    tools/runtime/video.cpp
    ${HELIOS_ICON_RC})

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
helios_program(helios_server tools/helios_server.cpp
    tools/server/chat.cpp tools/server/modelos.cpp tools/server/rutas.cpp
    tools/server/imagenes.cpp tools/server/ventana.cpp
    tools/stb_image_impl.cpp ${HELIOS_ICON_RC})
target_include_directories(helios_server PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
if(WIN32)
    target_link_libraries(helios_server PRIVATE ws2_32 shell32 advapi32)
endif()

# stb_image es de terceros: se compila sin avisos.
if(MSVC)
    set_source_files_properties(tools/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "/w")
else()
    set_source_files_properties(tools/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

# ============================================================================
# Heredados (heredado/)
# ============================================================================

# ========== HELIOS CHAT (heredado) ==========
# Chat de terminal con bucle de generación y KV propios, anterior a
# InferenceSession. No recibe lo nuevo (plan de colocación, caché de expertos,
# contexto automático). Lleva además perfil, memoria y la política CK, que hoy
# son cosa del agente de Hexos. Se conserva con sus scripts de calibración
# (heredado/calibrate.py, heredado/hq31_ab.py); ver heredado/README.md.
helios_program(helios_chat heredado/helios_chat.cpp heredado/ck_policy.cpp heredado/hexos_bridge.cpp)

# Puente de prompts preformateados para clientes antiguos (heredado).
helios_program(helios_formatted heredado/helios_formatted.cpp)
target_include_directories(helios_formatted PRIVATE src)

# Volcador de referencia del CK (E2): no toca CUDA, solo la politica.
add_executable(ck_dump heredado/ck_dump.cpp heredado/ck_policy.cpp)
target_include_directories(ck_dump PRIVATE src tools)
