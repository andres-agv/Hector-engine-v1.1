# Ningún fichero de código propio pasa de MAX_LINES líneas.
#
# El Hexos viejo se hundió con ficheros de miles de líneas que nadie se atrevía
# a tocar. Esta prueba falla en cuanto uno crece de más: se parte por
# responsabilidades en ese momento, no "más adelante".
#
# Uso: cmake -DROOT=<repo> -DMAX_LINES=700 -DDIRS="core;app;tests"
#            -DEXCLUDE="<regex>" -P check_file_sizes.cmake

if(NOT DEFINED MAX_LINES)
    set(MAX_LINES 700)
endif()

set(patterns "${ROOT}/CMakeLists.txt")
foreach(dir IN LISTS DIRS)
    foreach(ext cpp hpp h c cu cuh qml js py cmake)
        list(APPEND patterns "${ROOT}/${dir}/*.${ext}")
    endforeach()
endforeach()
file(GLOB_RECURSE files LIST_DIRECTORIES false ${patterns})

set(too_big)
foreach(path IN LISTS files)
    file(RELATIVE_PATH relative "${ROOT}" "${path}")
    if(DEFINED EXCLUDE AND NOT EXCLUDE STREQUAL "" AND relative MATCHES "${EXCLUDE}")
        continue()
    endif()
    file(READ "${path}" text)
    string(REGEX MATCHALL "\n" breaks "${text}")
    list(LENGTH breaks lines)
    if(lines GREATER MAX_LINES)
        list(APPEND too_big "  ${relative}: ${lines}")
    endif()
endforeach()

if(too_big)
    list(JOIN too_big "\n" report)
    message(FATAL_ERROR "Ficheros de más de ${MAX_LINES} líneas; pártelos por responsabilidades:\n${report}")
endif()
list(LENGTH files count)
message(STATUS "${count} ficheros, ninguno pasa de ${MAX_LINES} líneas")
