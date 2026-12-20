"""Рисует значок приложения: конь набора rhosgfx (CC0) на доске 2×2. Результат — icon.png и chessvision.ico."""

from __future__ import annotations

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parent.parent
KNIGHT = ROOT / "third_party" / "pieces" / "rhosgfx" / "wN.svg"


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), size * 0.18, size * 0.18)
    p.setClipPath(path)
    h = size / 2
    for i in range(4):
        x, y = i % 2, i // 2
        p.fillRect(QRectF(x * h, y * h, h + 1, h + 1), QColor("#3d5a80" if (x + y) % 2 else "#5b9cf0"))
    m = size * 0.06
    QSvgRenderer(str(KNIGHT)).render(p, QRectF(m, m, size - 2 * m, size - 2 * m))
    p.end()
    return img


def png(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data)


def main() -> None:
    app = QGuiApplication([])  # noqa: F841
    (ROOT / "chessvision" / "ui" / "assets" / "icon.png").write_bytes(png(draw(256)))
    sizes = [16, 24, 32, 48, 64, 128, 256]
    images = [png(draw(s)) for s in sizes]
    head, offset = struct.pack("<HHH", 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for s, data in zip(sizes, images):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    (ROOT / "packaging" / "chessvision.ico").write_bytes(head + b"".join(images))


if __name__ == "__main__":
    main()
