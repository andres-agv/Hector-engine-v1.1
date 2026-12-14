"""Empaqueta el motor de Linux x86-64 para Hex: los ficheros sueltos y su manifiesto.

Uso (desde la raíz del repositorio, con el motor ya compilado para 75;86;89;120):

    python3 tools/package_engine_linux.py <build-dir> <salida> <versión>

Es el gemelo de package_engine_windows.py y va a la misma release (engine-<versión>):
Hex en Linux lee engine-linux-x64.json de releases/latest. Deja en <salida> el
runtime, las bibliotecas que no trae el sistema (cudart, cuBLAS y xxhash) y el
manifiesto. El runtime y las bibliotecas llevan RPATH $ORIGIN, así que se cargan
de su propia carpeta sin tocar LD_LIBRARY_PATH; libcuda.so.1 la pone el driver.
Necesita patchelf. Los pasos completos están en CLAUDE.md, «Publicar una versión
del motor para Hex».
"""
import hashlib, json, os, re, shutil, stat, subprocess, sys

from package_engine_common import cache_value, release_architectures

REPO = "andres-agv/Hector-engine-v1.1"
# Sube con tools/RUNTIME_PROTOCOL.md: Hex no carga un motor de otro protocolo.
PROTOCOL = 2
# Lo que se lleva el paquete; lo demás (glibc, libstdc++, zlib, libcuda) es del sistema.
SHIPPED = re.compile(r"^lib(cudart|cublas|cublasLt|xxhash)\.so")
SYSTEM_OK = re.compile(r"^(linux-vdso|ld-linux[-\w]*|libc|libm|libdl|librt|libpthread|libstdc\+\+|libgcc_s|libz|libcuda)\.so")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ldd(path, env=None):
    """{soname: ruta o None} de lo que el cargador resuelve para path."""
    out = subprocess.check_output(["ldd", path], text=True, env=env)
    libs = {}
    for line in out.splitlines():
        m = re.match(r"\s*(\S+)\s+=>\s+(not found|\S+)", line)
        if m:
            libs[m.group(1)] = None if m.group(2) == "not found" else m.group(2)
        elif line.strip():
            libs[line.split()[0].rsplit("/", 1)[-1]] = line.split()[0]
    return libs


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    build, out, version = sys.argv[1:4]
    tag = f"engine-{version}"
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        sys.exit("Hay cambios sin commit: la release tiene que salir de un commit publicado.")
    if not shutil.which("patchelf"):
        sys.exit("Falta patchelf (apt install patchelf).")
    architectures = release_architectures(build)
    # Con `native` el binario usa las instrucciones del procesador de este equipo y en uno más
    # antiguo se cierra con «instrucción ilegal».
    cpu = cache_value(build, "HELIOS_CPU_ARCH") or ""
    if cpu == "native":
        sys.exit("El build está compilado con HELIOS_CPU_ARCH=native: no sirve para repartirlo.")
    nvcc = subprocess.check_output(["nvcc", "--version"], text=True)
    cuda = re.search(r"release (\d+\.\d+)", nvcc).group(1)

    runtime = os.path.join(build, "helios_runtime")
    files = [(runtime, "helios_runtime")]
    for name, path in ldd(runtime).items():
        if SHIPPED.match(name):
            if not path:
                sys.exit(f"{name} no aparece: compila con el CUDA Toolkit y libxxhash instalados.")
            files.append((os.path.realpath(path), name))  # con el nombre que pide el cargador
        elif not SYSTEM_OK.match(name):
            sys.exit(f"helios_runtime depende de {name}, que ni se empaqueta ni es del sistema base.")

    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    entries = []
    for src, name in files:
        dst = os.path.join(out, name)
        shutil.copy2(src, dst)
        os.chmod(dst, os.stat(dst).st_mode | stat.S_IWUSR)
        subprocess.check_call(["patchelf", "--set-rpath", "$ORIGIN", dst])
        if name == "helios_runtime":
            os.chmod(dst, os.stat(dst).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Lo empaquetado tiene que resolverse desde su carpeta, sin el Toolkit a la vista.
    env = {"PATH": "/usr/bin:/bin"}
    for name in sorted(os.listdir(out)):
        dst = os.path.join(out, name)
        for dep, path in ldd(dst, env).items():
            if SHIPPED.match(dep) and (not path or os.path.dirname(os.path.realpath(path)) != os.path.realpath(out)):
                sys.exit(f"{name}: {dep} no se resuelve dentro del paquete ({path})")
            if path is None:
                sys.exit(f"{name}: no se encuentra {dep}")

    for name in ["helios_runtime"] + sorted(n for n in os.listdir(out) if n != "helios_runtime"):
        dst = os.path.join(out, name)
        entries.append({"name": name, "size": os.path.getsize(dst), "sha256": sha256(dst),
                        "url": f"https://github.com/{REPO}/releases/download/{tag}/{name}"})
        print(f"{name:22s} {entries[-1]['size']:>12,d}  {entries[-1]['sha256']}")

    manifest = {
        "format": "hex-engine",
        "version": 1,
        "engine": {
            "version": version,
            "commit": commit,
            "platform": "linux-x64",
            "protocol": PROTOCOL,
            "runtime": "helios_runtime",
            "cuda": cuda,
            "cuda_architectures": architectures,
            "min_driver": "580",
            "notes": {
                "en": "NVIDIA RTX 2000 series or newer, driver 580 or later, glibc 2.34 or later.",
                "es": "NVIDIA RTX serie 2000 o posterior, driver 580 o más reciente, glibc 2.34 o posterior.",
            },
            "files": entries,
        },
    }
    path = os.path.join(out, "engine-linux-x64.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"manifiesto: {path}  ({sum(e['size'] for e in entries) / 1e6:.0f} MB, commit {commit}, etiqueta {tag})")


if __name__ == "__main__":
    main()
