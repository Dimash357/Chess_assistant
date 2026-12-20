"""Доски для тестов из открытых SVG-наборов (third_party/pieces): любые темы, размеры и позиции."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import chess
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIECES = ROOT / "third_party" / "pieces"
SETS = sorted(p.name for p in PIECES.iterdir() if p.is_dir())
COLORS = {  # BGR: светлое поле, тёмное поле
    "brown": ((181, 217, 240), (99, 136, 181)),
    "green": ((208, 236, 235), (82, 149, 115)),
    "blue": ((230, 227, 222), (173, 162, 140)),
    "dark": ((120, 112, 104), (70, 62, 56)),
}


@lru_cache(maxsize=None)
def svg(name: str, symbol: str, size: int) -> np.ndarray:
    """Фигура нужного размера, отрисованная из SVG заново (не из шаблонов распознавателя)."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(str(PIECES / name / f"{'w' if symbol.isupper() else 'b'}{symbol.upper()}.svg")).render(p, QRectF(0, 0, size, size))
    p.end()
    return np.frombuffer(img.constBits(), np.uint8).reshape(size, size, 4).astype(np.float32)


def screen(board: chess.Board, pieces: str, colors: str = "brown", cell: int = 60, white_bottom: bool = True, jpeg: int | None = None) -> np.ndarray:
    """Кадр с доской на фоне страницы, с подсветкой последнего хода и подписями."""
    from chessvision.vision.synthetic import Theme, render_board, render_screen

    light, dark = COLORS[colors]
    hl = [board.peek().from_square, board.peek().to_square] if board.move_stack else []
    img = render_board({}, cell * 8, Theme(colors, light, dark), white_bottom, highlight=hl).astype(np.float32)
    for sq, piece in board.piece_map().items():
        f, r = chess.square_file(sq), chess.square_rank(sq)
        x, y = (f, 7 - r) if white_bottom else (7 - f, r)
        t = svg(pieces, piece.symbol(), cell)
        roi = img[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell]
        roi[:] = roi * (1 - t[..., 3:] / 255) + t[..., :3]
    out = render_screen(np.clip(img, 0, 255).astype(np.uint8), canvas=(cell * 8 + 500, cell * 8 + 160), offset=(280, 80), seed=cell)
    if jpeg:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], cv2.IMREAD_COLOR)
    return out


def played(sans: str) -> chess.Board:
    b = chess.Board()
    for s in sans.split():
        b.push_san(s)
    return b


ITALIAN = "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O Re1 a6 Bb3 Ba7 h3 h6 Nbd2 Re8 Nf1 Be6"
SICILIAN = "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6 Bg5 e6 f4 Be7 Qf3 Qc7 O-O-O Nbd7 g4 b5 Bxf6 Nxf6 g5 Nd7 f5"
