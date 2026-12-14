"""Lo que comparten package_engine_windows.py y package_engine_linux.py."""
import os
import re
import sys

# Lo que promete el manifiesto: RTX 2000 (75), 3000 (86), 4000 (89) y 5000 (120).
RELEASE_ARCHITECTURES = [75, 86, 89, 120]


def cache_value(build, key):
    """El valor de `key` en el CMakeCache.txt de la carpeta de compilación, o None."""
    path = os.path.join(build, "CMakeCache.txt")
    if not os.path.exists(path):
        sys.exit(f"{path} no existe: ¿es la carpeta de compilación?")
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(rf"{re.escape(key)}:[A-Z]+=(.*)", line.rstrip("\r\n"))
            if m:
                return m.group(1)
    return None


def release_architectures(build):
    """Las arquitecturas CUDA con las que se compiló, que tienen que ser las de la release.

    El manifiesto las publica y Hex se fía de él: un build `native` empaquetado diría que sirve
    para RTX 2000 con un binario que solo lleva el código de la gráfica de este equipo.
    """
    value = cache_value(build, "HELIOS_CUDA_ARCHITECTURES") or ""
    try:
        built = sorted(int(a) for a in value.split(";") if a)
    except ValueError:
        built = None
    if built != RELEASE_ARCHITECTURES:
        sys.exit(f"El build está compilado con HELIOS_CUDA_ARCHITECTURES={value!r}; la release pide "
                 + ";".join(map(str, RELEASE_ARCHITECTURES)) + ".")
    return built
