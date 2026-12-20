"""Готовит файлы вокруг сборки: сведения о версии до неё, лицензии компонентов — после.

    python packaging/prepare.py version
    python packaging/prepare.py licenses
"""

from __future__ import annotations

import shutil
import sys
from importlib.metadata import distribution, packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DIST = ROOT / "dist" / "ChessVisionAI"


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


def bundled_packages() -> set[str]:
    """Имена пакетов Python, которые действительно попали в сборку."""
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(DIST / "ChessVisionAI.exe"))
    pyz = archive.open_embedded_archive(next(n for n in archive.toc if "PYZ" in n))
    names = {n.split(".")[0] for n in pyz.toc}
    names |= {p.name for p in (DIST / "_internal").iterdir() if p.is_dir() and p.name.isidentifier()}
    return names - set(sys.stdlib_module_names) - {"chessvision"}


def licenses() -> None:
    """Кладёт рядом с программой лицензии всего, что в неё вошло. Пакет без лицензии останавливает сборку."""
    out = DIST / "licenses"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "third_party" / "licenses", out)
    shutil.copy(ROOT / "LICENSE", out / "ChessVision-MIT.txt")
    shutil.copy(ROOT / "third_party" / "README.md", out / "README.md")
    shutil.copy(ROOT / "packaging" / "LICENSE-сборки.txt", DIST / "LICENSE.txt")
    # здесь же лицензии OpenSSL, libffi, bzip2, liblzma и среды выполнения Microsoft из состава Python
    shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", out / "Python.txt")

    owners = packages_distributions()
    table, problems = [], []
    for package in sorted(bundled_packages(), key=str.lower):
        if package not in owners:
            if not package.startswith(("_", "pyi")):
                problems.append(f"{package}: неизвестно, из какого он дистрибутива")
            continue
        name = sorted(owners[package])[0]
        if name.lower().startswith(("pyside6", "shiboken6")):
            continue  # LGPL-3.0, см. Qt.txt: в самих пакетах лежит только заметка о коммерческой лицензии
        d = distribution(name)
        found = 0
        for f in d.files or []:
            if any(k in f.name.lower() for k in ("license", "copying", "notice")) and f.suffix.lower() in ("", ".txt", ".md", ".rst", ".apache", ".bsd", ".mit", ".apache2"):
                src = Path(str(d.locate_file(f)))
                if src.is_file():
                    target = out / "python" / name / f.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, target)
                    found += 1
        m = d.metadata
        label = m.get("License-Expression") or next((c.split(" :: ")[-1] for c in m.get_all("Classifier") or [] if c.startswith("License")), "") or (m.get("License") or "?")
        table.append(f"{name} {d.version} — {label}")
        if not found:
            problems.append(f"{name}: нет текста лицензии")
    for qt in ("PySide6_Essentials", "shiboken6"):
        table.append(f"{qt} {distribution(qt).version} — LGPL-3.0-only (см. Qt.txt)")
    (out / "python" / "состав.txt").write_text("\n".join(sorted(set(table), key=str.lower)) + "\n", encoding="utf-8")
    if problems:
        raise SystemExit("Лицензии не в порядке:\n  " + "\n  ".join(problems))
    print("\n".join(sorted(set(table), key=str.lower)))


if __name__ == "__main__":
    {"version": version, "licenses": licenses}[sys.argv[1]]()
