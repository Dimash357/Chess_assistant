"""Небольшие виджеты: шкала оценки, карточки линий, графики, предпросмотр."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from . import theme


def bgr_to_pixmap(img: np.ndarray, max_side: int = 360) -> QPixmap:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class EvalBar(QWidget):
    """Вертикальная шкала оценки (доля белых снизу/сверху в зависимости от ориентации)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.white_pct = 50.0
        self.text = "0.00"
        self.flipped = False
        self.hidden_eval = False
        self.setFixedWidth(30)
        self.setMinimumHeight(200)

    def set_eval(self, white_pct: float, text: str) -> None:
        self.white_pct = max(0.0, min(100.0, white_pct))
        self.text = text
        self.update()

    def set_flipped(self, flipped: bool) -> None:
        self.flipped = flipped
        self.update()

    def set_hidden(self, hidden: bool) -> None:
        self.hidden_eval = hidden
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        path = QPainterPath()
        path.addRoundedRect(r, 6, 6)
        p.setClipPath(path)
        p.fillRect(r, QColor("#3a3a3a"))
        if self.hidden_eval:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "?")
            return
        h = r.height() * self.white_pct / 100.0
        white_rect = QRectF(r.left(), r.top(), r.width(), h) if self.flipped else QRectF(r.left(), r.bottom() - h, r.width(), h)
        p.fillRect(white_rect, QColor("#eeeeee"))
        p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        white_ahead = self.white_pct >= 50
        at_bottom = white_ahead != self.flipped
        p.setPen(QColor("#202020") if white_ahead else QColor("#eeeeee"))
        tr = QRectF(r.left(), r.bottom() - 18, r.width(), 16) if at_bottom else QRectF(r.left(), r.top() + 2, r.width(), 16)
        p.drawText(tr, Qt.AlignmentFlag.AlignCenter, self.text.replace("+", ""))


class LineCard(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self.score = QLabel("—")
        self.score.setFixedWidth(64)
        self.score.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.score.setStyleSheet("font-weight:700; font-size:11pt; border-radius:6px; padding:4px;")
        right = QVBoxLayout()
        right.setSpacing(2)
        self.pv = QLabel("")
        self.pv.setWordWrap(True)
        self.pv.setTextFormat(Qt.TextFormat.RichText)
        self.tags = QLabel("")
        self.tags.setObjectName("Dim")
        self.tags.setWordWrap(True)
        right.addWidget(self.pv)
        right.addWidget(self.tags)
        lay.addWidget(self.score)
        lay.addLayout(right, 1)

    def set_line(self, score_text: str, white_good: bool, pv_html: str, tags: str, accent: str) -> None:
        self.score.setText(score_text)
        bg, fg = ("#eeeeee", "#111") if white_good else ("#2a2a2a", "#eee")
        self.score.setStyleSheet(
            f"font-weight:700; font-size:11pt; border-radius:6px; padding:4px; background:{bg}; color:{fg};"
            f" border-left: 4px solid {accent};"
        )
        self.pv.setText(pv_html)
        self.tags.setText(tags)
        self.tags.setVisible(bool(tags))


class Preview(QLabel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"background:{theme.SURFACE_2}; border-radius:8px; color:{theme.TEXT_DIM};")
        self.setText("Нет изображения")

    def set_image(self, img: np.ndarray | None) -> None:
        if img is None or img.size == 0:
            return
        self.setPixmap(bgr_to_pixmap(img, max(self.width(), self.height())).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class TrendChart(QWidget):
    """Линейный график точности по партиям: одна серия, одна ось, тултип при наведении."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.points: list[tuple[str, float]] = []
        self.setMinimumHeight(180)
        self.setMouseTracking(True)
        self._hover: int | None = None

    def set_points(self, points: list[tuple[str, float]]) -> None:
        self.points = points
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(40, 12, -16, -26)

    def _xy(self, i: int, v: float) -> QPointF:
        r = self._plot_rect()
        n = max(1, len(self.points) - 1)
        x = r.left() + r.width() * (i / n if len(self.points) > 1 else 0.5)
        y = r.bottom() - r.height() * v / 100.0
        return QPointF(x, y)

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._plot_rect()
        p.setFont(QFont("Segoe UI", 8))
        for v in (0, 25, 50, 75, 100):
            y = r.bottom() - r.height() * v / 100
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(0, y - 8, 34, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{v}%")
        if not self.points:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Нет разобранных партий")
            return
        path = QPainterPath(self._xy(0, self.points[0][1]))
        for i, (_, v) in enumerate(self.points[1:], start=1):
            path.lineTo(self._xy(i, v))
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        for i, (_, v) in enumerate(self.points):
            c = self._xy(i, v)
            p.setPen(QPen(QColor(theme.SURFACE), 2))  # кольцо цвета фона отделяет маркеры
            p.setBrush(QColor(theme.ACCENT))
            rad = 5 if i == self._hover else 4
            p.drawEllipse(c, rad, rad)
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(r.left(), r.bottom() + 6, r.width(), 16), Qt.AlignmentFlag.AlignLeft, "старые")
        p.drawText(QRectF(r.left(), r.bottom() + 6, r.width(), 16), Qt.AlignmentFlag.AlignRight, "новые")

    def mouseMoveEvent(self, e: QMouseEvent) -> None:  # noqa: N802
        if not self.points:
            return
        best, dist = None, 1e9
        for i, (_, v) in enumerate(self.points):
            d = abs(self._xy(i, v).x() - e.position().x())
            if d < dist:
                best, dist = i, d
        if best is not None and dist < 30:
            self._hover = best
            label, v = self.points[best]
            QToolTip.showText(e.globalPosition().toPoint(), f"{label}\nТочность: {v:.1f}%", self)
        else:
            self._hover = None
            QToolTip.hideText()
        self.update()


class BarChart(QWidget):
    """Горизонтальные столбцы (точность по фазам): одна величина, один оттенок, подписи значений."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.items: list[tuple[str, float]] = []
        self.max_value = 100.0
        self.label_width = 130
        self.suffix = "%"
        self.setMinimumHeight(120)

    def set_items(self, items: list[tuple[str, float]], max_value: float = 100.0, suffix: str = "%") -> None:
        self.items = items
        self.max_value = max_value or 1.0
        self.suffix = suffix
        self.setMinimumHeight(max(60, 34 * len(items) + 10))
        self.update()

    def paintEvent(self, _e) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.items:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет данных")
            return
        label_w, value_w = self.label_width, 60
        bar_w = max(10, self.width() - label_w - value_w - 10)
        p.setFont(QFont("Segoe UI", 9))
        for i, (label, v) in enumerate(self.items):
            y = 6 + i * 34
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(0, y, label_w - 8, 22), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.SURFACE_2))
            p.drawRoundedRect(QRectF(label_w, y + 4, bar_w, 14), 4, 4)
            p.setBrush(QColor(theme.ACCENT))
            w = bar_w * max(0.0, min(1.0, v / self.max_value))
            if w > 0:
                p.drawRoundedRect(QRectF(label_w, y + 4, max(w, 4), 14), 4, 4)
            p.setPen(QColor(theme.TEXT))
            txt = f"{v:.0f}{self.suffix}" if self.suffix else f"{v:.0f}"
            p.drawText(QRectF(label_w + bar_w + 6, y, value_w, 22), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)


class StatTile(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        t = QLabel(title)
        t.setObjectName("Dim")
        self.value = QLabel("—")
        self.value.setObjectName("Big")
        lay.addWidget(t)
        lay.addWidget(self.value)

    def set_value(self, text: str) -> None:
        self.value.setText(text)
