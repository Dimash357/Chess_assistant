"""Главное окно: навигация слева, страницы справа."""

from __future__ import annotations

import chess
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, __version__
from ..analysis.review import GameReview
from ..controller import AppController
from . import theme
from .live_page import LivePage
from .pages import HistoryPage, ReviewPage, SettingsPage, StatsPage
from .trainer_page import TrainerPage


class MainWindow(QMainWindow):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)

        self.stack = QStackedWidget()
        self.live = LivePage(ctrl)
        self.review = ReviewPage(ctrl)
        self.trainer = TrainerPage(ctrl)
        self.history = HistoryPage(ctrl, self.open_game)
        self.stats = StatsPage(ctrl)
        self.settings_page = SettingsPage(ctrl)
        nav = QVBoxLayout()
        nav.setContentsMargins(10, 14, 10, 14)
        logo = QLabel("♞ ChessVision AI")
        logo.setStyleSheet("font-size:13pt; font-weight:700; padding:6px 8px 14px 8px;")
        nav.addWidget(logo)
        self.nav_group = QButtonGroup(self)
        for i, (name, page) in enumerate(
            (
                ("Анализ", self.live),
                ("Разбор партии", self.review),
                ("Тренажёр", self.trainer),
                ("История", self.history),
                ("Статистика", self.stats),
                ("Настройки", self.settings_page),
            )
        ):
            self.stack.addWidget(page)
            b = QPushButton(name)
            b.setObjectName("Nav")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, idx=i: self.stack.setCurrentIndex(idx))
            self.nav_group.addButton(b, i)
            nav.addWidget(b)
        self.nav_group.button(0).setChecked(True)
        nav.addStretch(1)
        engine = QLabel(f"Движок: {'готов' if ctrl.engine_ready else 'не найден'}")
        engine.setObjectName("Dim")
        engine.setWordWrap(True)
        nav.addWidget(engine)
        side = QWidget()
        side.setFixedWidth(200)
        side.setLayout(nav)
        side.setObjectName("Side")
        side.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        root = QWidget()
        root.setObjectName("Root")
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(side)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        ctrl.status.connect(lambda m: self.statusBar().showMessage(m, 8000))
        ctrl.review_started.connect(lambda _: self.statusBar().showMessage("Разбор партии запущен в фоне…", 5000))
        ctrl.review_ready.connect(self._review_ready)

    def go(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        self.nav_group.button(idx).setChecked(True)

    def _review_ready(self, game_id: int, review: GameReview, md: str, note: str) -> None:
        self.statusBar().showMessage(f"Разбор партии №{game_id} готов", 8000)
        self.go(1)

    def open_game(self, game_id: int, force_wait: bool = False) -> None:
        row = self.ctrl.db.get_game(game_id)
        if row is None:
            return
        self.go(1)
        if row.reviewed and not force_wait:
            self.review.show_review(game_id, GameReview.from_dict(row.review()), row.coach_md or "", "")
        elif not force_wait:
            self.ctrl.review_game(game_id)

    def closeEvent(self, e: QCloseEvent) -> None:  # noqa: N802
        self.ctrl.shutdown()
        super().closeEvent(e)


__all__ = ["MainWindow", "chess"]
