# cmake/helpers.cmake
# Lo que se repite en cada programa y en cada prueba.

# Un ejecutable enlazado con el motor: helios_program(nombre fuentes...)
function(helios_program target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE helios-engine)
endfunction()

# Un ejecutable que solo usa cabeceras del motor, sin enlazarlo ni necesitar CUDA: helios_standalone(nombre fuentes...)
function(helios_standalone target)
    add_executable(${target} ${ARGN})
    target_include_directories(${target} PRIVATE ${HELIOS_INCLUDE_DIRS})
endfunction()

# Lo mismo que helios_program, y además una prueba de CTest que lo lanza sin argumentos: helios_test(Prueba nombre fuentes...)
function(helios_test name target)
    helios_program(${target} ${ARGN})
    add_test(NAME ${name} COMMAND ${target})
endfunction()

# Una prueba con pesos reales: helios_model_test(Prueba programa modelo argumentos...). Si el modelo
# no está, tests/run_with_model.cmake la da por saltada.
function(helios_model_test name target model)
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:${target}>
             "-DMODEL=${model}" "-DARGS=${ARGN}" -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_with_model.cmake)
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SALTADA:" TIMEOUT 900)
endfunction()

# Para pruebas que comprueban con assert(): les quita NDEBUG (la lista está al final de tests.cmake).
function(helios_keep_asserts target)
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>>
        $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
endfunction()
