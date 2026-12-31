# cmake/dependencies.cmake
# Las bibliotecas que enlaza el motor. CUDA se busca antes, en CMakeLists.txt: sus cabeceras hacen falta para declararlo.

# HNFv10: CRC32 de zlib y xxh3-128 de libxxhash del sistema (no hay cabecera de desarrollo:
# src/hnf/hnf10.cpp declara la función con la misma ABI que xxhash.h 0.8).
if(WIN32)
    # Windows no trae ninguna de las dos de sistema.
    #  - zlib solo se usa por su CRC-32: si no aparece (vcpkg, conda...), el
    #    motor usa el de src/io/crc32.hpp, que da el mismo resultado.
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
