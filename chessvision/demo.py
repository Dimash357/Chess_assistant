"""Демо-источник кадров: синтетический «сайт», на котором разыгрывается партия.

Позволяет проверить весь конвейер (распознавание → трекер → Stockfish → разбор)
без открытого шахматного сайта.
"""

from __future__ import annotations

import time

import chess
import numpy as np

from .vision.synthetic import render_board, render_screen

# «Оперная партия» (Морфи — герцог Брауншвейгский и граф Изуар, Париж, 1858)
OPERA_GAME = (
    "e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 "
    "Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#"
).split()


class DemoSource:
    """Источник кадров с тем же интерфейсом, что и ScreenCapture (метод grab)."""

    def __init__(self, sans: list[str] | None = None, interval: float = 1.6, theme: str = "green", loop: bool = True) -> None:
        self.sans = sans or OPERA_GAME
        self.interval = interval
        self.theme = theme
        self.loop = loop
        self._start = time.monotonic()
        self._boards = self._build()
        self._cache: dict[int, np.ndarray] = {}

    def _build(self) -> list[chess.Board]:
        b = chess.Board()
        out = [b.copy()]
        for s in self.sans:
            b.push_san(s)
            out.append(b.copy())
        return out

    def index(self) -> int:
        steps = int((time.monotonic() - self._start) / self.interval)
        total = len(self._boards) + 3  # пауза на финальной позиции
        if self.loop:
            steps %= total
        return min(steps, len(self._boards) - 1)

    def grab(self) -> np.ndarray:
        i = self.index()
        if i not in self._cache:
            board = self._boards[i]
            hl = [board.peek().from_square, board.peek().to_square] if board.move_stack else []
            img = render_board(board.piece_map(), 480, self.theme, True, highlight=hl)
            self._cache[i] = render_screen(img, canvas=(900, 640), offset=(260, 70))
        return self._cache[i]

    def close(self) -> None:
        pass
