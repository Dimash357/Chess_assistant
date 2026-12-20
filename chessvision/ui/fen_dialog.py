"""Диалог «Данные FEN»: то, чего не видно на картинке доски."""

from __future__ import annotations

import chess
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import theme


class FenDataDialog(QDialog):
    def __init__(self, board: chess.Board, note: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Данные FEN")
        self.setMinimumWidth(460)
        self.source = board.copy(stack=False)
        self.result_board: chess.Board | None = None

        hint = QLabel("Расстановка берётся с экрана. Остальное по картинке видно не всегда — поправьте, если знаете точно.")
        hint.setWordWrap(True)
        hint.setObjectName("Dim")
        self.turn = QComboBox()
        self.turn.addItem("Белые", True)
        self.turn.addItem("Чёрные", False)
        self.turn.setCurrentIndex(0 if board.turn else 1)
        self.castling: dict[str, QCheckBox] = {}
        grid = QGridLayout()
        specs = [("K", "Белые 0-0", chess.H1, chess.E1, True), ("Q", "Белые 0-0-0", chess.A1, chess.E1, True),
                 ("k", "Чёрные 0-0", chess.H8, chess.E8, False), ("q", "Чёрные 0-0-0", chess.A8, chess.E8, False)]
        for i, (sym, text, rook, king, color) in enumerate(specs):
            box = QCheckBox(text)
            possible = board.piece_at(rook) == chess.Piece(chess.ROOK, color) and board.piece_at(king) == chess.Piece(chess.KING, color)
            box.setEnabled(possible)
            box.setChecked(possible and bool(board.castling_rights & chess.BB_SQUARES[rook]))
            if not possible:
                box.setToolTip("Король или ладья не на исходном поле")
            self.castling[sym] = box
            grid.addWidget(box, i // 2, i % 2)
        self.ep = QComboBox()
        self.halfmove = QSpinBox()
        self.halfmove.setRange(0, 150)
        self.halfmove.setValue(board.halfmove_clock)
        self.fullmove = QSpinBox()
        self.fullmove.setRange(1, 999)
        self.fullmove.setValue(board.fullmove_number)
        self.preview = QLabel("")
        self.preview.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Очередь хода:", self.turn)
        form.addRow("Рокировки:", grid)
        form.addRow("Взятие на проходе:", self.ep)
        form.addRow("Номер хода:", self.fullmove)
        form.addRow("Полуходов без взятий и ходов пешек:", self.halfmove)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Применить")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(hint)
        if note:
            n = QLabel("Определено: " + note)
            n.setWordWrap(True)
            root.addWidget(n)
        root.addLayout(form)
        root.addWidget(self.preview)
        root.addWidget(self.buttons)

        self._fill_ep()
        self.turn.currentIndexChanged.connect(self._fill_ep)
        for w in self.castling.values():
            w.toggled.connect(self._update)
        self.ep.currentIndexChanged.connect(self._update)
        self.halfmove.valueChanged.connect(self._update)
        self.fullmove.valueChanged.connect(self._update)

    def _fill_ep(self) -> None:
        """Только поля, где взятие на проходе действительно возможно."""
        self.ep.blockSignals(True)
        self.ep.clear()
        self.ep.addItem("нет", None)
        b = self.source.copy(stack=False)
        b.turn = self.turn.currentData()
        rank = 5 if b.turn else 2
        for file in range(8):
            b.ep_square = chess.square(file, rank)
            if b.is_valid() and b.has_legal_en_passant():
                self.ep.addItem(chess.square_name(b.ep_square), b.ep_square)
        i = self.ep.findData(self.source.ep_square) if self.source.ep_square is not None else 0
        self.ep.setCurrentIndex(max(0, i))
        self.ep.blockSignals(False)
        self._update()

    def _update(self) -> None:
        b = self.source.copy(stack=False)
        b.turn = self.turn.currentData()
        b.set_castling_fen("".join(s for s, w in self.castling.items() if w.isChecked()) or "-")
        b.ep_square = self.ep.currentData()
        b.halfmove_clock = self.halfmove.value()
        b.fullmove_number = self.fullmove.value()
        ok = b.is_valid()
        self.result_board = b if ok else None
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
        if ok:
            self.preview.setText(b.fen())
            self.preview.setStyleSheet(f"color:{theme.TEXT_DIM};")
        else:
            self.preview.setText("Такая позиция невозможна: соперник стороны, которая ходит, уже под шахом")
            self.preview.setStyleSheet(f"color:{theme.BAD};")
