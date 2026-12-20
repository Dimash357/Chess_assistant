"""Интерактивная шахматная доска (QPainter): ходы мышью, стрелки, подсветка."""

from __future__ import annotations

from dataclasses import dataclass

import chess
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QInputDialog, QSizePolicy, QWidget

from . import theme

GLYPHS = {
    chess.KING: "♚",
    chess.QUEEN: "♛",
    chess.ROOK: "♜",
    chess.BISHOP: "♝",
    chess.KNIGHT: "♞",
    chess.PAWN: "♟",
}


@dataclass
class Arrow:
    move: chess.Move
    color: str
    width: float = 0.18  # доля клетки
    alpha: int = 200


class BoardWidget(QWidget):
    move_made = Signal(object)  # chess.Move

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.board = chess.Board()
        self.flipped = False
        self.interactive = True
        self.arrows: list[Arrow] = []
        self.marked: set[chess.Square] = set()
        self._selected: chess.Square | None = None
        self._drag_from: chess.Square | None = None
        self._drag_pos: QPointF | None = None
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._font = QFont("Segoe UI Symbol")

    # ------------------------------------------------------------------ API
    def set_board(self, board: chess.Board) -> None:
        self.board = board.copy()
        self._selected = None
        self.update()

    def set_flipped(self, flipped: bool) -> None:
        self.flipped = flipped
        self.update()

    def set_arrows(self, arrows: list[Arrow]) -> None:
        self.arrows = arrows
        self.update()

    def heightForWidth(self, w: int) -> int:  # noqa: N802
        return w

    # ------------------------------------------------------------------ геометрия
    def _geom(self) -> tuple[float, float, float]:
        side = min(self.width(), self.height())
        cell = side / 8.0
        return (self.width() - side) / 2.0, (self.height() - side) / 2.0, cell

    def _square_rect(self, sq: chess.Square) -> QRectF:
        ox, oy, cell = self._geom()
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col, row = (7 - f, r) if self.flipped else (f, 7 - r)
        return QRectF(ox + col * cell, oy + row * cell, cell, cell)

    def _square_at(self, pos: QPointF) -> chess.Square | None:
        ox, oy, cell = self._geom()
        col, row = int((pos.x() - ox) // cell), int((pos.y() - oy) // cell)
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        return chess.square(7 - col, row) if self.flipped else chess.square(col, 7 - row)

    # ------------------------------------------------------------------ отрисовка
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ox, oy, cell = self._geom()
        last = self.board.peek() if self.board.move_stack else None
        light, dark = QColor(theme.BOARD_LIGHT), QColor(theme.BOARD_DARK)
        for sq in chess.SQUARES:
            rect = self._square_rect(sq)
            is_light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
            p.fillRect(rect, light if is_light else dark)
            if last and sq in (last.from_square, last.to_square):
                p.fillRect(rect, QColor(246, 246, 105, 110))
            if sq == self._selected:
                p.fillRect(rect, QColor(91, 156, 240, 120))
            if sq in self.marked:
                p.fillRect(rect, QColor(202, 52, 49, 90))
        king = self.board.king(self.board.turn)
        if self.board.is_check() and king is not None:
            r = self._square_rect(king)
            p.fillRect(r, QColor(220, 50, 50, 140))
        # координаты
        p.setFont(QFont("Segoe UI", max(7, int(cell * 0.14)), QFont.Weight.DemiBold))
        for i in range(8):
            file_sq = chess.square(7 - i if self.flipped else i, 7 if self.flipped else 0)
            rr = self._square_rect(file_sq)
            p.setPen(dark if (chess.square_file(file_sq) + chess.square_rank(file_sq)) % 2 == 1 else light)
            p.drawText(rr.adjusted(0, 0, -3, -1), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, chess.FILE_NAMES[chess.square_file(file_sq)])
            rank_sq = chess.square(7 if self.flipped else 0, i)
            rr = self._square_rect(rank_sq)
            p.setPen(dark if (chess.square_file(rank_sq) + chess.square_rank(rank_sq)) % 2 == 1 else light)
            p.drawText(rr.adjusted(3, 1, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, chess.RANK_NAMES[i])
        # подсказки легальных ходов
        if self._selected is not None and self.interactive:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(20, 20, 20, 60))
            for mv in self.board.legal_moves:
                if mv.from_square == self._selected:
                    c = self._square_rect(mv.to_square).center()
                    p.drawEllipse(c, cell * 0.15, cell * 0.15)
        # фигуры
        for sq, piece in self.board.piece_map().items():
            if sq == self._drag_from and self._drag_pos is not None:
                continue
            self._draw_piece(p, piece, self._square_rect(sq))
        for a in self.arrows:
            self._draw_arrow(p, a, cell)
        if self._drag_from is not None and self._drag_pos is not None:
            piece = self.board.piece_at(self._drag_from)
            if piece:
                r = QRectF(self._drag_pos.x() - cell / 2, self._drag_pos.y() - cell / 2, cell, cell)
                self._draw_piece(p, piece, r)
        p.end()

    def _draw_piece(self, p: QPainter, piece: chess.Piece, rect: QRectF) -> None:
        font = QFont(self._font)
        font.setPixelSize(int(rect.height() * 0.82))
        path = QPainterPath()
        path.addText(0, 0, font, GLYPHS[piece.piece_type])
        br = path.boundingRect()
        path.translate(rect.center().x() - br.center().x(), rect.center().y() - br.center().y() + rect.height() * 0.02)
        if piece.color == chess.WHITE:
            fill, edge = QColor("#f8f8f8"), QColor("#202020")
        else:
            fill, edge = QColor("#2b2b2b"), QColor("#0a0a0a")
        p.setPen(QPen(edge, max(1.0, rect.height() * 0.035), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(QBrush(fill))
        p.drawPath(path)

    def _draw_arrow(self, p: QPainter, a: Arrow, cell: float) -> None:
        s = self._square_rect(a.move.from_square).center()
        e = self._square_rect(a.move.to_square).center()
        dx, dy = e.x() - s.x(), e.y() - s.y()
        length = (dx * dx + dy * dy) ** 0.5
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        w = cell * a.width
        head = cell * 0.42
        tip = QPointF(e.x() - ux * cell * 0.15, e.y() - uy * cell * 0.15)
        base = QPointF(tip.x() - ux * head, tip.y() - uy * head)
        start = QPointF(s.x() + ux * cell * 0.25, s.y() + uy * cell * 0.25)
        px, py = -uy, ux
        color = QColor(a.color)
        color.setAlpha(a.alpha)
        poly = QPolygonF(
            [
                QPointF(start.x() + px * w / 2, start.y() + py * w / 2),
                QPointF(base.x() + px * w / 2, base.y() + py * w / 2),
                QPointF(base.x() + px * head * 0.55, base.y() + py * head * 0.55),
                tip,
                QPointF(base.x() - px * head * 0.55, base.y() - py * head * 0.55),
                QPointF(base.x() - px * w / 2, base.y() - py * w / 2),
                QPointF(start.x() - px * w / 2, start.y() - py * w / 2),
            ]
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPolygon(poly)

    # ------------------------------------------------------------------ мышь
    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if not self.interactive or e.button() != Qt.MouseButton.LeftButton:
            return
        sq = self._square_at(e.position())
        if sq is None:
            return
        if self._selected is not None and sq != self._selected and self._try_move(self._selected, sq):
            return
        piece = self.board.piece_at(sq)
        if piece and piece.color == self.board.turn:
            self._selected = sq
            self._drag_from = sq
            self._drag_pos = e.position()
        else:
            self._selected = None
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self._drag_from is not None:
            self._drag_pos = e.position()
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self._drag_from is None:
            return
        src = self._drag_from
        self._drag_from, self._drag_pos = None, None
        sq = self._square_at(e.position())
        if sq is not None and sq != src:
            self._try_move(src, sq)
        self.update()

    def _try_move(self, src: chess.Square, dst: chess.Square) -> bool:
        candidates = [m for m in self.board.legal_moves if m.from_square == src and m.to_square == dst]
        if not candidates:
            return False
        move = candidates[0]
        if len(candidates) > 1:  # превращение
            names = {"Ферзь": chess.QUEEN, "Ладья": chess.ROOK, "Слон": chess.BISHOP, "Конь": chess.KNIGHT}
            choice, ok = QInputDialog.getItem(self, "Превращение", "Фигура:", list(names), 0, False)
            if not ok:
                return False
            move = next(m for m in candidates if m.promotion == names[choice])
        self._selected = None
        self.move_made.emit(move)
        return True
