# Ejecuta una prueba que necesita un HNF real, o la da por saltada si el
# fichero no está en este equipo.
#
#   cmake -DEXE=<prueba> -DMODEL=<modelo.hnf> [-DARGS=<a;b>] -P run_with_model.cmake
#
# CTest reconoce la línea "SALTADA:" (SKIP_REGULAR_EXPRESSION) y la lista entre
# las pruebas que no corrieron, en vez de contarla como pasada.
if(NOT MODEL OR NOT EXISTS "${MODEL}")
    message("SALTADA: no está el modelo '${MODEL}'")
    return()
endif()
execute_process(COMMAND "${EXE}" "${MODEL}" ${ARGS} RESULT_VARIABLE code)
if(NOT code EQUAL 0)
    message(FATAL_ERROR "${EXE} terminó con ${code}")
endif()
