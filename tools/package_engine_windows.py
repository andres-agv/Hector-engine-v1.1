"""Empaqueta el motor de Windows para Hex: los ficheros sueltos y su manifiesto.

Uso (desde la raíz del repositorio, con el motor ya compilado para 75;86;89;120):

    python tools/package_engine_windows.py <build-dir> <salida> <versión>

La versión es la fecha con puntos (2026.12.06); si ese día ya hay una, se añade
un número (2026.12.06.1). Hex compara las versiones por números y solo instala una
más nueva que la suya. La etiqueta de la release será engine-<versión>.

Deja en <salida> el exe, las DLL de cuBLAS y de Visual C++ y engine-windows-x64.json,
con el tamaño, el SHA-256 y la URL de descarga de cada fichero. Hex lee ese
manifiesto de la última release del repositorio (releases/latest), así que todos
los ficheros de <salida> se suben a la release. Los pasos completos están en
CLAUDE.md, «Publicar una versión del motor para Hex».
"""
import glob, hashlib, json, os, shutil, subprocess, sys

from package_engine_common import release_architectures

REPO = "andres-agv/Hector-engine-v1.1"
CUDA_VERSION = "13.5"
CUDA_BIN = rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v{CUDA_VERSION}\bin\x64"
VC_REDIST = r"C:\Program Files\Microsoft Visual Studio\2022\*\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT"
# Sube con tools/RUNTIME_PROTOCOL.md: Hex no carga un motor de otro protocolo.
PROTOCOL = 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    build, out, version = sys.argv[1:4]
    tag = f"engine-{version}"
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        sys.exit("Hay cambios sin commit: la release tiene que salir de un commit publicado.")

    architectures = release_architectures(build)
    # Lo que haya en la carpeta se sube entero a la release: tiene que estar vacía.
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} ya tiene ficheros: bórrala o usa otra carpeta de salida.")

    vc = sorted(glob.glob(VC_REDIST))
    if not vc:
        sys.exit(f"No encuentro el runtime de Visual C++ en {VC_REDIST}")
    files = [os.path.join(build, "helios_runtime.exe"),
             os.path.join(CUDA_BIN, "cublas64_13.dll"),
             os.path.join(CUDA_BIN, "cublasLt64_13.dll")]
    files += [os.path.join(vc[-1], n) for n in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")]

    os.makedirs(out, exist_ok=True)
    entries = []
    for src in files:
        name = os.path.basename(src)
        dst = os.path.join(out, name)
        shutil.copy2(src, dst)
        entries.append({"name": name, "size": os.path.getsize(dst), "sha256": sha256(dst),
                        "url": f"https://github.com/{REPO}/releases/download/{tag}/{name}"})
        print(f"{name:22s} {entries[-1]['size']:>12,d}  {entries[-1]['sha256']}")

    manifest = {
        "format": "hex-engine",
        "version": 1,
        "engine": {
            "version": version,
            "commit": commit,
            "platform": "windows-x64",
            "protocol": PROTOCOL,
            "runtime": "helios_runtime.exe",
            "cuda": CUDA_VERSION,
            "cuda_architectures": architectures,
            "min_driver": "580",
            "notes": {
                "en": "NVIDIA RTX 2000 series or newer, driver 580 or later.",
                "es": "NVIDIA RTX serie 2000 o posterior, driver 580 o más reciente.",
            },
            "files": entries,
        },
    }
    path = os.path.join(out, "engine-windows-x64.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"manifiesto: {path}  ({sum(e['size'] for e in entries) / 1e6:.0f} MB, commit {commit}, etiqueta {tag})")


if __name__ == "__main__":
    main()
