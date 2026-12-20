"""Выбор области захвата по снимку экрана (координаты MSS — физические пиксели)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..vision.capture import ScreenCapture
from ..vision.detector import detect_board
from .widgets import bgr_to_pixmap


class _SelectLabel(QLabel):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.sel: QRect | None = None  # в координатах виджета
        self._origin: QPoint | None = None

    def mousePressEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        self._origin = e.position().toPoint()
        self.sel = QRect(self._origin, self._origin)
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if self._origin is not None:
            self.sel = QRect(self._origin, e.position().toPoint()).normalized()
            self.update()

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        self._origin = None
        self.changed.emit()

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        if self.sel is not None and self.sel.width() > 2:
            p = QPainter(self)
            p.setPen(QPen(QColor("#5b9cf0"), 2))
            p.setBrush(QColor(91, 156, 240, 50))
            p.drawRect(self.sel)
            p.end()


class RegionDialog(QDialog):
    """Показывает снимок монитора; пользователь выделяет доску или жмёт «Найти автоматически»."""

    def __init__(self, monitor: int = 1, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Выбор области захвата")
        self.resize(1100, 720)
        self.region: tuple[int, int, int, int] | None = None
        self.capture = ScreenCapture(None, monitor)
        self.label = _SelectLabel()
        self.label.changed.connect(self._update_info)
        self.info = QLabel("Выделите мышью доску (или область окна с доской) либо нажмите «Найти автоматически».")
        self.info.setObjectName("Dim")
        self.monitors = QComboBox()
        try:
            import mss

            with mss.mss() as sct:
                n = len(sct.monitors)
        except Exception:  # noqa: BLE001
            n = 2
        self.monitors.addItem("Все мониторы", 0)
        for i in range(1, n):
            self.monitors.addItem(f"Монитор {i}", i)
        self.monitors.setCurrentIndex(min(monitor, n - 1))
        self.monitors.currentIndexChanged.connect(self._reshoot)
        auto = QPushButton("Найти автоматически")
        auto.clicked.connect(self._auto)
        ok = QPushButton("Использовать область")
        ok.setObjectName("Primary")
        ok.clicked.connect(self._accept)
        cancel = QPushButton("Отмена")
        cancel.clicked.connect(self.reject)
        top = QHBoxLayout()
        top.addWidget(QLabel("Экран:"))
        top.addWidget(self.monitors)
        top.addStretch(1)
        top.addWidget(auto)
        bottom = QHBoxLayout()
        bottom.addWidget(self.info, 1)
        bottom.addWidget(cancel)
        bottom.addWidget(ok)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.label, 1)
        lay.addLayout(bottom)
        self.shot: np.ndarray | None = None
        self.offset = (0, 0)
        self._reshoot()

    @property
    def monitor(self) -> int:
        return int(self.monitors.currentData())

    def _reshoot(self) -> None:
        self.capture.monitor = self.monitor
        left, top, _, _ = self.capture.monitor_rect()
        self.offset = (left, top)
        self.capture.region = None
        self.shot = self.capture.grab()
        self.label.sel = None
        self._show()

    def _show(self) -> None:
        if self.shot is None:
            return
        pm = bgr_to_pixmap(self.shot, 4000).scaled(
            self.label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.label.setPixmap(pm)

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._show()

    def _scale(self) -> tuple[float, int, int]:
        assert self.shot is not None
        pm = self.label.pixmap()
        s = pm.width() / self.shot.shape[1]
        ox = (self.label.width() - pm.width()) // 2
        oy = (self.label.height() - pm.height()) // 2
        return s, ox, oy

    def _sel_to_image(self) -> tuple[int, int, int, int] | None:
        if self.label.sel is None or self.shot is None or self.label.sel.width() < 10:
            return None
        s, ox, oy = self._scale()
        r = self.label.sel
        x, y = int((r.x() - ox) / s), int((r.y() - oy) / s)
        w, h = int(r.width() / s), int(r.height() / s)
        H, W = self.shot.shape[:2]
        x, y = max(0, x), max(0, y)
        return x, y, min(w, W - x), min(h, H - y)

    def _update_info(self) -> None:
        r = self._sel_to_image()
        if r:
            self.info.setText(f"Область: {r[2]}×{r[3]} пикс. в точке ({r[0] + self.offset[0]}, {r[1] + self.offset[1]})")

    def _auto(self) -> None:
        if self.shot is None:
            return
        loc = detect_board(self.shot)
        if loc is None:
            self.info.setText("Доска не найдена — выделите её вручную.")
            return
        pad = int(loc.w * 0.04)
        s, ox, oy = self._scale()
        self.label.sel = QRect(int((loc.x - pad) * s) + ox, int((loc.y - pad) * s) + oy, int((loc.w + 2 * pad) * s), int((loc.h + 2 * pad) * s))
        self.label.update()
        self._update_info()

    def _accept(self) -> None:
        r = self._sel_to_image()
        if r is None:
            self.info.setText("Сначала выделите область.")
            return
        self.region = (r[0] + self.offset[0], r[1] + self.offset[1], r[2], r[3])
        self.capture.close()
        self.accept()
