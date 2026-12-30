# cmake/compiler.cmake
# Las opciones de compilación de cada sistema.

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
