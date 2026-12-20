"""Собирает бинарные ресурсы распознавания из открытых исходников.

    python tools/build_open_assets.py                      # наборы фигур из third_party/pieces
    python tools/build_open_assets.py --digits A.ttf B.ttf # ещё и шаблоны цифр 1-8 из открытых шрифтов

Результат: chessvision/vision/data/open_sets.npz и digits.npz. Лицензии исходников —
third_party/README.md.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

from chessvision.vision.coordinates import CELL, DIGITS_PATH, PATCH, extract_glyph, normalise  # noqa: E402
from chessvision.vision.piece_sets import BUILTIN_PATH, PIECE_LABELS, SIZE  # noqa: E402

PIECES = ROOT / "third_party" / "pieces"
RENDER = 256


def render_svg(path: Path, size: int = RENDER) -> np.ndarray:
    """SVG → size×size×4 float32: цвет, умноженный на альфу (BGR), и альфа, всё 0..255."""
    renderer = QSvgRenderer(str(path))
    if not renderer.isValid():
        raise ValueError(f"не удалось прочитать {path}")
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, size, size))
    p.end()
    return np.frombuffer(img.constBits(), np.uint8).reshape(size, size, 4).astype(np.float32)


def build_sets() -> None:
    names, sets = [], []
    for folder in sorted(p for p in PIECES.iterdir() if p.is_dir()):
        files = [folder / f"{'w' if s.isupper() else 'b'}{s.upper()}.svg" for s in PIECE_LABELS]
        sets.append(np.stack([cv2.resize(render_svg(f), (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in files]))
        names.append(folder.name)
    np.savez_compressed(BUILTIN_PATH, names=np.array(names), templates=np.clip(np.stack(sets).round(), 0, 255).astype(np.uint8))
    print(f"{BUILTIN_PATH.name}: {len(names)} наборов, {BUILTIN_PATH.stat().st_size // 1024} КБ — {', '.join(names)}")


def build_digits(fonts: list[str]) -> None:
    """Средний вид каждой цифры по шрифтам и размерам, пропущенный через тот же extract_glyph."""
    acc = [[] for _ in range(8)]
    for f in fonts:
        family = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(f))[0]
        for weight in (QFont.Weight.Normal, QFont.Weight.Bold):
            for px in (13, 15, 17):
                for d in range(8):
                    img = QImage(CELL, CELL, QImage.Format.Format_RGB32)
                    img.fill(QColor(235, 236, 208))
                    p = QPainter(img)
                    p.setRenderHint(QPainter.RenderHint.Antialiasing)
                    font = QFont(family)
                    font.setPixelSize(px)
                    font.setWeight(weight)
                    p.setFont(font)
                    p.setPen(QColor(115, 149, 82))
                    p.drawText(QRectF(4, 3, 30, 30), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, str(d + 1))
                    p.end()
                    a = np.frombuffer(img.constBits(), np.uint8).reshape(CELL, CELL, 4)[:PATCH, :PATCH, :3]
                    # доска на экране масштабируется: учитываем и чёткие, и слегка размытые цифры
                    for sigma in (0.0, 0.6, 1.0):
                        g = extract_glyph(cv2.GaussianBlur(a, (0, 0), sigma) if sigma else a)
                        if g is not None:
                            acc[d].append(normalise(g))
    counts = [len(a) for a in acc]
    if min(counts) == 0:
        raise SystemExit(f"не все цифры прочитаны: {counts}")
    np.savez_compressed(DIGITS_PATH, digits=np.stack([normalise(np.mean(a, axis=0)) for a in acc]).astype(np.float32))
    print(f"digits.npz: образцов на цифру {counts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--digits", nargs="+", metavar="TTF", default=[])
    args = ap.parse_args()
    app = QGuiApplication([])
    build_sets()
    if args.digits:
        build_digits(args.digits)
