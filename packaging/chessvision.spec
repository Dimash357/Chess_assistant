# Сборка программы в папку dist/ChessVisionAI. Запускается из packaging/build.ps1.
from pathlib import Path

ROOT = Path(SPECPATH).parent
PKG = ROOT / "chessvision"

datas = [
    (str(PKG / "vision" / "data"), "chessvision/vision/data"),
    (str(PKG / "training" / "data"), "chessvision/training/data"),
    (str(PKG / "ui" / "assets"), "chessvision/ui/assets"),
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=["anthropic", "chessvision.selftest"],
    excludes=[
        "tkinter", "pytest", "_pytest", "onnxruntime", "matplotlib", "IPython",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore", "PySide6.QtPdf", "PySide6.QtNetwork",
        "pygments", "setuptools", "pkg_resources", "_distutils_hack",
    ],
)
# лишнее от Qt, что приезжает вместе с плагинами, и FFmpeg из OpenCV: видео программа не читает
SKIP = ("opencv_videoio_ffmpeg", "opengl32sw", "Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard", "qtvirtualkeyboard", "translations")
a.binaries = [b for b in a.binaries if not any(s.lower() in b[0].lower() for s in SKIP)]
a.datas = [d for d in a.datas if not ("PySide6" in d[0] and "translations" in d[0])]

exe = EXE(
    PYZ(a.pure),
    a.scripts,
    exclude_binaries=True,
    name="ChessVisionAI",
    console=False,
    icon=str(ROOT / "packaging" / "chessvision.ico"),
    version=str(ROOT / "build" / "version_info.txt"),
)
COLLECT(exe, a.binaries, a.datas, name="ChessVisionAI")
