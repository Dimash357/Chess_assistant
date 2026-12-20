"""Генерация синтетических «скриншотов» шахматных досок (для тестов и демо-режима).

Фигуры рисуются векторно средствами OpenCV в нескольких стилях и темах доски,
доска помещается на «страницу» с элементами интерфейса, подписями координат
и подсветкой последнего хода — как на реальных сайтах.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import chess
import cv2
import numpy as np

BGR = tuple[int, int, int]


@dataclass(frozen=True)
class Theme:
    name: str
    light: BGR
    dark: BGR
    highlight: BGR = (100, 230, 245)


THEMES: dict[str, Theme] = {
    "green": Theme("green", light=(210, 238, 238), dark=(86, 150, 118), highlight=(105, 246, 246)),
    "brown": Theme("brown", light=(181, 217, 240), dark=(99, 136, 181), highlight=(90, 210, 205)),
    "blue": Theme("blue", light=(230, 227, 222), dark=(173, 162, 140), highlight=(140, 220, 200)),
}


def _pts(points: Iterable[tuple[float, float]], s: int, ox: int, oy: int) -> np.ndarray:
    return np.array([[ox + x * s, oy + y * s] for x, y in points], dtype=np.int32)


def draw_piece(img: np.ndarray, piece: chess.Piece, x: int, y: int, s: int, style: int = 0) -> None:
    """Рисует фигуру в клетке с левым верхним углом (x, y) и стороной s."""
    fill: BGR = (245, 245, 245) if piece.color == chess.WHITE else (45, 45, 50)
    edge: BGR = (20, 20, 20) if piece.color == chess.WHITE else (215, 215, 215) if style == 0 else (10, 10, 10)
    th = max(1, s // 30)
    polys: list[np.ndarray] = []
    circles: list[tuple[float, float, float]] = []
    pt = piece.piece_type
    base = [(0.22, 0.86), (0.78, 0.86), (0.78, 0.78), (0.22, 0.78)]
    if pt == chess.PAWN:
        polys.append(_pts([(0.36, 0.48), (0.64, 0.48), (0.70, 0.78), (0.30, 0.78)], s, x, y))
        polys.append(_pts([(0.28, 0.86), (0.72, 0.86), (0.72, 0.78), (0.28, 0.78)], s, x, y))
        circles.append((0.5, 0.36, 0.13))
    elif pt == chess.ROOK:
        polys.append(_pts(base, s, x, y))
        polys.append(_pts([(0.32, 0.36), (0.68, 0.36), (0.68, 0.78), (0.32, 0.78)], s, x, y))
        polys.append(
            _pts(
                [(0.26, 0.18), (0.36, 0.18), (0.36, 0.26), (0.45, 0.26), (0.45, 0.18), (0.55, 0.18), (0.55, 0.26),
                 (0.64, 0.26), (0.64, 0.18), (0.74, 0.18), (0.74, 0.36), (0.26, 0.36)],
                s, x, y,
            )
        )
    elif pt == chess.KNIGHT:
        polys.append(_pts(base, s, x, y))
        polys.append(
            _pts(
                [(0.30, 0.78), (0.36, 0.55), (0.24, 0.50), (0.22, 0.40), (0.42, 0.22), (0.46, 0.12), (0.52, 0.20),
                 (0.66, 0.26), (0.76, 0.48), (0.74, 0.78)],
                s, x, y,
            )
        )
    elif pt == chess.BISHOP:
        polys.append(_pts(base, s, x, y))
        polys.append(_pts([(0.40, 0.64), (0.60, 0.64), (0.66, 0.78), (0.34, 0.78)], s, x, y))
        circles.append((0.5, 0.14, 0.06))
    elif pt == chess.QUEEN:
        polys.append(_pts(base, s, x, y))
        polys.append(
            _pts(
                [(0.28, 0.78), (0.18, 0.30), (0.36, 0.56), (0.40, 0.22), (0.50, 0.52), (0.60, 0.22), (0.64, 0.56),
                 (0.82, 0.30), (0.72, 0.78)],
                s, x, y,
            )
        )
        for cx, cy in ((0.18, 0.27), (0.40, 0.19), (0.60, 0.19), (0.82, 0.27)):
            circles.append((cx, cy, 0.05))
    elif pt == chess.KING:
        polys.append(_pts(base, s, x, y))
        polys.append(_pts([(0.28, 0.78), (0.22, 0.42), (0.50, 0.34), (0.78, 0.42), (0.72, 0.78)], s, x, y))
        polys.append(_pts([(0.46, 0.08), (0.54, 0.08), (0.54, 0.16), (0.62, 0.16), (0.62, 0.23), (0.54, 0.23),
                           (0.54, 0.34), (0.46, 0.34), (0.46, 0.23), (0.38, 0.23), (0.38, 0.16), (0.46, 0.16)], s, x, y))
    for p in polys:
        cv2.fillPoly(img, [p], fill, lineType=cv2.LINE_AA)
        cv2.polylines(img, [p], True, edge, th, lineType=cv2.LINE_AA)
    if pt == chess.BISHOP:
        center = (int(x + 0.5 * s), int(y + 0.42 * s))
        axes = (int(0.15 * s), int(0.24 * s))
        cv2.ellipse(img, center, axes, 0, 0, 360, fill, -1, cv2.LINE_AA)
        cv2.ellipse(img, center, axes, 0, 0, 360, edge, th, cv2.LINE_AA)
        cv2.line(img, (int(x + 0.44 * s), int(y + 0.36 * s)), (int(x + 0.56 * s), int(y + 0.46 * s)), edge, th, cv2.LINE_AA)
    for cx, cy, r in circles:
        c = (int(x + cx * s), int(y + cy * s))
        cv2.circle(img, c, int(r * s), fill, -1, cv2.LINE_AA)
        cv2.circle(img, c, int(r * s), edge, th, cv2.LINE_AA)
    if style == 1 and piece.color == chess.BLACK:
        # альтернативный стиль: светлая внутренняя линия у чёрных фигур
        cv2.line(img, (int(x + 0.32 * s), int(y + 0.74 * s)), (int(x + 0.68 * s), int(y + 0.74 * s)), (200, 200, 200), th)


def render_board(
    placement: Mapping[chess.Square, chess.Piece],
    size: int = 480,
    theme: Theme | str = "green",
    white_bottom: bool = True,
    highlight: Iterable[chess.Square] = (),
    coordinates: bool = True,
    style: int = 0,
) -> np.ndarray:
    th = THEMES[theme] if isinstance(theme, str) else theme
    s = size // 8
    img = np.zeros((s * 8, s * 8, 3), dtype=np.uint8)
    hl = set(highlight)
    for r in range(8):
        for c in range(8):
            sq = chess.square(c, 7 - r) if white_bottom else chess.square(7 - c, r)
            light = (r + c) % 2 == 0
            color = th.light if light else th.dark
            if sq in hl:
                color = tuple(int(0.5 * a + 0.5 * b) for a, b in zip(color, th.highlight))  # type: ignore[assignment]
            cv2.rectangle(img, (c * s, r * s), (c * s + s - 1, r * s + s - 1), color, -1)
            if coordinates:
                txt_color = th.dark if light else th.light
                font_scale = s / 160
                if c == 0:
                    cv2.putText(img, chess.RANK_NAMES[chess.square_rank(sq)], (c * s + 2, r * s + int(s * 0.2)),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, 1, cv2.LINE_AA)
                if r == 7:
                    cv2.putText(img, chess.FILE_NAMES[chess.square_file(sq)], (c * s + s - int(s * 0.18), r * s + s - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_color, 1, cv2.LINE_AA)
            piece = placement.get(sq)
            if piece is not None:
                draw_piece(img, piece, c * s, r * s, s, style)
    return img


def render_screen(
    board_img: np.ndarray,
    canvas: tuple[int, int] = (1280, 800),
    offset: tuple[int, int] = (300, 120),
    seed: int = 0,
    frame: bool = True,
) -> np.ndarray:
    """Помещает доску на «страницу» с шумом интерфейса."""
    w, h = canvas
    rng = np.random.default_rng(seed)
    screen = np.full((h, w, 3), (36, 34, 32), dtype=np.uint8)
    # панели интерфейса
    for _ in range(8):
        x0, y0 = int(rng.integers(0, w - 200)), int(rng.integers(0, h - 60))
        cv2.rectangle(screen, (x0, y0), (x0 + int(rng.integers(80, 260)), y0 + int(rng.integers(20, 60))),
                      tuple(int(v) for v in rng.integers(40, 90, 3)), -1)
    for i in range(12):
        cv2.putText(screen, f"Player {i} 1500 rating 3+2", (20, 40 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
    ox, oy = offset
    bh, bw = board_img.shape[:2]
    if frame:
        cv2.rectangle(screen, (ox - 14, oy - 14), (ox + bw + 13, oy + bh + 13), (24, 22, 20), -1)
    screen[oy : oy + bh, ox : ox + bw] = board_img
    return screen
