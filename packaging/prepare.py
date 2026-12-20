"""Готовит файлы вокруг сборки: сведения о версии до неё, лицензии компонентов — после.

    python packaging/prepare.py version
    python packaging/prepare.py licenses
"""

from __future__ import annotations

import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DIST = ROOT / "dist" / "ChessVisionAI"
BUILD_ONLY = {"pip", "setuptools", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes",
              "pytest", "pytest-qt", "pluggy", "iniconfig", "pygments", "onnxruntime", "flatbuffers", "protobuf"}


def version() -> None:
    from chessvision import __version__

    nums = tuple(int(x) for x in (__version__ + ".0.0.0").split(".")[:4])
    (ROOT / "build").mkdir(exist_ok=True)
    (ROOT / "build" / "version_info.txt").write_text(
        f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={nums}, prodvers={nums}),
  kids=[
    StringFileInfo([StringTable('041904B0', [
      StringStruct('FileDescription', 'ChessVision AI'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('ProductName', 'ChessVision AI'),
      StringStruct('ProductVersion', '{__version__}'),
      StringStruct('LegalCopyright', 'GPL-3.0-or-later; исходный код под MIT'),
      StringStruct('OriginalFilename', 'ChessVisionAI.exe')])]),
    VarFileInfo([VarStruct('Translation', [1049, 1200])])
  ]
)
""",
        encoding="utf-8",
    )
    (ROOT / "build" / "version.ini").write_text(f"[app]\nversion={__version__}\n", encoding="ascii")


def licenses() -> None:
    out = DIST / "licenses"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "third_party" / "licenses", out)
    shutil.copy(ROOT / "LICENSE", out / "ChessVision-MIT.txt")
    shutil.copy(ROOT / "third_party" / "README.md", out / "README.md")
    shutil.copy(ROOT / "packaging" / "LICENSE-сборки.txt", DIST / "LICENSE.txt")
    python = Path(sys.base_prefix) / "LICENSE.txt"
    if python.exists():
        shutil.copy(python, out / "Python.txt")
    missing = []
    for d in distributions():
        name = d.metadata["Name"]
        if name.lower() in BUILD_ONLY:
            continue
        files = [f for f in d.files or [] if any(k in f.name.lower() for k in ("license", "copying", "notice")) and f.suffix != ".py"]
        for f in files:
            src = Path(str(d.locate_file(f)))
            if src.is_file():
                target = out / "python" / name / f.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, target)
        if not files:
            missing.append(f"{name} {d.version}: {d.metadata.get('License-Expression') or d.metadata.get('License') or 'см. страницу проекта'}")
    (out / "python" / "без-файла-лицензии.txt").write_text("\n".join(sorted(missing)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"version": version, "licenses": licenses}[sys.argv[1]]()
