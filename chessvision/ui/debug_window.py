"""Отладка распознавания: что программа видит на каждой клетке и насколько уверена."""

from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..controller import AppController
from ..core.position import placement_to_board_fen
from ..vision.recognizer import RecognitionResult, cell_of
from . import theme

GLYPH = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙", "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
KIND = {"k": "король", "q": "ферзь", "r": "ладья", "b": "слон", "n": "конь", "p": "пешка"}
FEMALE = {"r", "p"}


def piece_name(label: str) -> str:
    if label in ("", "empty"):
        return "пусто"
    kind = label.lower()
    white, black = ("белая", "чёрная") if kind in FEMALE else ("белый", "чёрный")
    return f"{white if label.isupper() else black} {KIND[kind]}"


def confidence_color(conf: float) -> str:
    return theme.GOOD if conf >= 0.8 else (theme.WARN if conf >= 0.55 else theme.BAD)


class OverlayBoard(QWidget):
    """Захваченная доска с подписью типа фигуры и уверенности на каждой клетке."""

    def __init__(self) -> None:
        super().__init__()
        self.res: RecognitionResult | None = None
        self.image: QImage | None = None
        self.show_empty = False
        self.setMinimumSize(520, 520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_result(self, res: RecognitionResult) -> None:
        self.res = res
        self.image = None
        if res.board_image is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(res.board_image, cv2.COLOR_BGR2RGB))
            self.image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        side = min(self.width(), self.height())
        area = QRectF((self.width() - side) / 2, (self.height() - side) / 2, side, side)
        if self.image is None or self.res is None:
            p.fillRect(area, QColor(theme.SURFACE_2))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(area, Qt.AlignmentFlag.AlignCenter, self.res.status if self.res else "Запустите захват экрана")
            return
        p.drawImage(area, self.image)
        self.paint_overlay(p, area)

    def paint_overlay(self, p: QPainter, area: QRectF) -> None:
        assert self.res is not None
        c = area.width() / 8
        for sq, pred in self.res.predictions.items():
            row, col = cell_of(sq, self.res.white_bottom)
            cell = QRectF(area.left() + col * c, area.top() + row * c, c, c)
            if sq in self.res.last_move_squares:
                p.setPen(QPen(QColor(theme.ACCENT), 3, Qt.PenStyle.DashLine))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(cell.adjusted(2, 2, -2, -2))
            if pred.label == "empty" and not self.show_empty and pred.confidence >= 0.55:
                continue
            color = QColor(confidence_color(pred.confidence))
            if pred.label != "empty":
                p.setPen(QPen(color, 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(cell.adjusted(1, 1, -1, -1))
            tag = QRectF(cell.left() + 1, cell.bottom() - c * 0.30, c - 2, c * 0.29)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(16, 18, 22, 225))
            p.drawRect(tag)
            percent = QRectF(tag)
            if pred.label != "empty":
                icon = QRectF(tag.left(), tag.top(), tag.width() * 0.36, tag.height())
                percent.setLeft(icon.right())
                p.setPen(QColor("#ffffff") if pred.label.isupper() else QColor("#8fb8ff"))
                p.setFont(QFont("Segoe UI Symbol", max(6, int(c * 0.17))))
                p.drawText(icon, Qt.AlignmentFlag.AlignCenter, GLYPH[pred.label])
            p.setFont(QFont("Segoe UI", max(6, int(c * 0.125)), QFont.Weight.Bold))
            p.setPen(color)
            p.drawText(percent, Qt.AlignmentFlag.AlignCenter, f"{pred.confidence * 100:.0f}%")


class DebugWindow(QDialog):
    def __init__(self, ctrl: AppController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctrl = ctrl
        self.res: RecognitionResult | None = None
        self.setWindowTitle("Отладка распознавания")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1080, 720)

        self.board = OverlayBoard()
        self.info = QLabel("Запустите захват экрана")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Поле", "Фигура", "Уверенность", "Второй вариант"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.empty = QCheckBox("Показывать уверенность и для пустых полей")
        self.empty.toggled.connect(self._toggle_empty)
        self.btn_save = QPushButton("Сохранить снимок")
        self.btn_save.setToolTip("Картинка доски, картинка с подписями и данные распознавания (JSON)")
        self.btn_save.clicked.connect(self.save_snapshot)
        self.saved = QLabel("")
        self.saved.setObjectName("Dim")
        self.saved.setWordWrap(True)
        self.saved.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        right = QVBoxLayout()
        right.addWidget(self.info)
        right.addWidget(self.table, 1)
        right.addWidget(self.empty)
        right.addWidget(self.btn_save)
        right.addWidget(self.saved)
        side = QWidget()
        side.setLayout(right)
        side.setFixedWidth(400)
        root = QHBoxLayout(self)
        root.addWidget(self.board, 1)
        root.addWidget(side)

        ctrl.recognition.connect(self.on_recognition)
        ctrl.board_changed.connect(lambda _b: self._refresh_info())

    def _toggle_empty(self, on: bool) -> None:
        self.board.show_empty = on
        self.board.update()

    def on_recognition(self, res: RecognitionResult) -> None:
        self.res = res
        if not self.isVisible():
            return
        self.board.set_result(res)
        self._refresh_info()
        self._fill_table()

    def showEvent(self, e) -> None:  # noqa: ANN001, N802
        super().showEvent(e)
        if self.res is not None:
            self.on_recognition(self.res)

    def _rows(self) -> list[tuple[str, str]]:
        r = self.res
        if r is None:
            return []
        quality = f"{r.set_name or '—'}, совпадение {r.quality * 100:.0f}%" + ("" if r.calibrated else " — набор незнаком")
        rows = [("Статус", r.status), ("Набор фигур", quality)]
        if r.location:
            rows.append(("Доска", f"{r.location.w}×{r.location.h}, x={r.location.x}, y={r.location.y} в области захвата"))
        rows.append(("Ориентация", f"{'белые' if r.white_bottom else 'чёрные'} снизу — {r.orientation_source or 'не определена'}"))
        rows.append(("Подсветка хода", ", ".join(chess.square_name(s) for s in sorted(r.last_move_squares)) or "нет"))
        rows.append(("Средняя уверенность", f"{r.confidence * 100:.0f}%, обработка {r.time_ms:.0f} мс"))
        tracker = self.ctrl.tracker
        if tracker.board is not None:
            rows.append(("FEN партии", tracker.board.fen()))
            if tracker.sync_info is not None:
                rows.append(("Данные FEN", tracker.sync_info.summary(tracker.board)))
        return rows

    def _refresh_info(self) -> None:
        if not self.isVisible() or self.res is None:
            return
        html = "".join(f"<p style='margin:3px 0'><span style='color:{theme.TEXT_DIM}'>{k}:</span> {v}</p>" for k, v in self._rows())
        self.info.setText(html)

    def _fill_table(self) -> None:
        assert self.res is not None
        items = [(sq, p) for sq, p in self.res.predictions.items() if p.label != "empty" or p.confidence < 0.55]
        items.sort(key=lambda t: t[1].confidence)  # сомнительные — сверху
        self.table.setRowCount(len(items))
        for i, (sq, p) in enumerate(items):
            alt = f"{piece_name(p.alternative)}, {p.alt_confidence * 100:.0f}%" if p.alternative else ""
            for j, text in enumerate((chess.square_name(sq), piece_name(p.label), f"{p.confidence * 100:.0f}%", alt)):
                item = QTableWidgetItem(text)
                if j == 2:
                    item.setForeground(QColor(confidence_color(p.confidence)))
                self.table.setItem(i, j, item)

    def save_snapshot(self) -> Path | None:
        r = self.res
        if r is None or r.board_image is None:
            self.saved.setText("Нечего сохранять: доска ещё не найдена")
            return None
        folder = self.ctrl.data_dir / "debug"
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / time.strftime("%Y%m%d_%H%M%S")
        ok, buf = cv2.imencode(".png", r.board_image)  # imwrite не понимает кириллицу в путях
        if ok:
            stem.with_name(stem.name + "_board.png").write_bytes(buf.tobytes())
        self.board.grab().save(str(stem.with_name(stem.name + "_labels.png")))
        tracker = self.ctrl.tracker
        data = {
            "status": r.status,
            "placement": placement_to_board_fen(r.placement),
            "game_fen": tracker.board.fen() if tracker.board is not None else None,
            "set": r.set_name,
            "quality": round(r.quality, 3),
            "known_set": r.calibrated,
            "white_bottom": r.white_bottom,
            "orientation_source": r.orientation_source,
            "last_move_squares": sorted(map(chess.square_name, r.last_move_squares)),
            "squares": {
                chess.square_name(sq): {
                    "label": p.label, "confidence": round(p.confidence, 3),
                    "second": p.alternative, "second_confidence": round(p.alt_confidence, 3),
                }
                for sq, p in sorted(r.predictions.items())
            },
        }
        path = stem.with_suffix(".json")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        self.saved.setText("Сохранено: " + str(path).replace("\\", "\\\u200b"))  # место переноса строки
        return path
