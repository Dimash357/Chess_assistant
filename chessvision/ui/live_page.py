"""Страница живого анализа: доска, шкала оценки, лучшие ходы, распознавание, запись PGN."""

from __future__ import annotations

import chess
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..controller import AppController, LineInfo
from ..engine.types import PositionAnalysis
from ..vision.recognizer import RecognitionResult
from . import theme
from .board_widget import Arrow, BoardWidget
from .debug_window import DebugWindow
from .fen_dialog import FenDataDialog
from .region_dialog import RegionDialog
from .widgets import EvalBar, LineCard, Preview


def card(title: str) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("Card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(8)
    if title:
        t = QLabel(title)
        t.setStyleSheet(f"color:{theme.TEXT_DIM}; font-weight:600; letter-spacing:0.5px;")
        lay.addWidget(t)
    return f, lay


class LivePage(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl

        # ---------- панель управления
        self.btn_region = QPushButton("Выбрать область")
        self.btn_capture = QPushButton("▶  Старт захвата")
        self.btn_capture.setObjectName("Primary")
        self.btn_demo = QPushButton("Демо")
        self.btn_demo.setToolTip("Синтетическая доска с партией — проверка без открытого сайта")
        self.btn_debug = QPushButton("Отладка")
        self.btn_debug.setToolTip("Какая фигура и с какой уверенностью распознана на каждом поле")
        self.debug_window: DebugWindow | None = None
        self.mode_training = QPushButton("Тренировка")
        self.mode_rated = QPushButton("Рейтинговая запись")
        for b in (self.mode_training, self.mode_rated):
            b.setCheckable(True)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        grp.addButton(self.mode_training)
        grp.addButton(self.mode_rated)
        self.mode_training.setChecked(ctrl.settings.mode == "training")
        self.mode_rated.setChecked(ctrl.settings.mode == "rated")
        top = QHBoxLayout()
        for w in (self.btn_region, self.btn_capture, self.btn_demo, self.btn_debug):
            top.addWidget(w)
        top.addSpacing(16)
        top.addWidget(self.mode_training)
        top.addWidget(self.mode_rated)
        top.addStretch(1)

        # ---------- доска
        self.board = BoardWidget()
        self.eval_bar = EvalBar()
        self.eval_label = QLabel("—")
        self.eval_label.setObjectName("Big")
        self.depth_label = QLabel("")
        self.depth_label.setObjectName("Dim")
        board_tools = QHBoxLayout()
        self.btn_flip = QPushButton("⇅ Перевернуть")
        self.btn_turn = QPushButton("Очередь хода")
        self.btn_turn.setToolTip("Исправить очередь хода, если она определена неверно")
        self.btn_back = QPushButton("⟲ К партии")
        self.btn_undo = QPushButton("↶ Отменить")
        self.btn_fen = QPushButton("Позиция / FEN…")
        self.btn_fen_data = QPushButton("Данные FEN…")
        self.btn_fen_data.setToolTip("Очередь хода, рокировки, взятие на проходе, номер хода")
        for w in (self.btn_flip, self.btn_turn, self.btn_undo, self.btn_back, self.btn_fen_data, self.btn_fen):
            board_tools.addWidget(w)
        board_tools.addStretch(1)

        center = QVBoxLayout()
        head = QHBoxLayout()
        head.addWidget(self.eval_label)
        head.addSpacing(10)
        head.addWidget(self.depth_label)
        head.addStretch(1)
        center.addLayout(head)
        bl = QHBoxLayout()
        bl.addWidget(self.eval_bar)
        bl.addWidget(self.board, 1)
        center.addLayout(bl, 1)
        center.addLayout(board_tools)

        # ---------- правая колонка
        rec_card, rec_lay = card("РАСПОЗНАВАНИЕ")
        self.rec_status = QLabel("Захват не запущен")
        self.rec_status.setWordWrap(True)
        self.rec_stats = QLabel("")
        self.rec_stats.setObjectName("Dim")
        self.rec_stats.setWordWrap(True)
        self.preview = Preview()
        self.preview.setMinimumSize(180, 100)
        self.preview.setMaximumHeight(210)
        rec_lay.addWidget(self.preview)
        rec_lay.addWidget(self.rec_status)
        rec_lay.addWidget(self.rec_stats)
        self.sync_label = QLabel("")
        self.sync_label.setWordWrap(True)
        self.sync_label.hide()
        rec_lay.addWidget(self.sync_label)

        lines_card, lines_lay = card("ЛУЧШИЕ ХОДЫ")
        self.hidden_label = QLabel("Рейтинговая запись: подсказки скрыты до завершения партии.\nДвижок не анализирует текущую партию.")
        self.hidden_label.setWordWrap(True)
        self.hidden_label.setStyleSheet(f"color:{theme.WARN};")
        lines_lay.addWidget(self.hidden_label)
        self.line_cards = [LineCard() for _ in range(5)]
        for lc in self.line_cards:
            lines_lay.addWidget(lc)
            lc.hide()
        if not ctrl.engine_ready:
            warn = QLabel("Stockfish не найден. Укажите путь в настройках.")
            warn.setStyleSheet(f"color:{theme.BAD};")
            lines_lay.addWidget(warn)

        moves_card, moves_lay = card("ПАРТИЯ (PGN)")
        self.moves_view = QTextBrowser()
        self.moves_view.setMinimumHeight(70)
        mv_btns = QGridLayout()
        mv_btns.setSpacing(6)
        self.btn_copy = QPushButton("Копировать PGN")
        self.btn_save_pgn = QPushButton("Сохранить…")
        self.btn_new = QPushButton("Новая партия")
        self.btn_end = QPushButton("Завершить и разобрать")
        self.btn_end.setObjectName("Primary")
        for i, w in enumerate((self.btn_copy, self.btn_save_pgn, self.btn_new, self.btn_end)):
            mv_btns.addWidget(w, i // 2, i % 2)
        self.opening_label = QLabel("")
        self.opening_label.setWordWrap(True)
        self.opening_label.hide()
        moves_lay.addWidget(self.opening_label)
        moves_lay.addWidget(self.moves_view, 1)
        moves_lay.addLayout(mv_btns)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(rec_card)
        right.addWidget(lines_card, 1)
        right.addWidget(moves_card, 1)

        grid = QGridLayout()
        grid.addLayout(center, 0, 0)
        rw = QWidget()
        rw.setLayout(right)
        # в невысоком окне карточки не помещаются: прокрутка вместо наезжающих друг на друга надписей
        self.side = QScrollArea()
        self.side.setWidgetResizable(True)
        self.side.setFrameShape(QFrame.Shape.NoFrame)
        self.side.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.side.setWidget(rw)
        self.side.setMinimumWidth(380)
        self.side.setMaximumWidth(520)
        grid.addWidget(self.side, 0, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addLayout(top)
        root.addLayout(grid, 1)

        # ---------- сигналы
        self.btn_region.clicked.connect(self.choose_region)
        self.btn_capture.clicked.connect(self.toggle_capture)
        self.btn_demo.clicked.connect(lambda: self.ctrl.start_capture(demo=True))
        self.mode_training.clicked.connect(lambda: self.ctrl.set_mode("training"))
        self.mode_rated.clicked.connect(lambda: self.ctrl.set_mode("rated"))
        self.btn_flip.clicked.connect(self.ctrl.flip)
        self.btn_turn.clicked.connect(self.ctrl.toggle_turn)
        self.btn_back.clicked.connect(self.ctrl.back_to_game)
        self.btn_undo.clicked.connect(self.ctrl.undo)
        self.btn_fen.clicked.connect(self.enter_fen)
        self.btn_fen_data.clicked.connect(self.edit_fen_data)
        self.btn_debug.clicked.connect(self.open_debug)
        self.btn_copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self._pgn()))
        self.btn_save_pgn.clicked.connect(self.save_pgn)
        self.btn_new.clicked.connect(self.ctrl.new_game)
        self.btn_end.clicked.connect(lambda: self.ctrl.finish_game(auto=False))
        self.board.move_made.connect(self.ctrl.user_move)

        ctrl.board_changed.connect(self.on_board)
        ctrl.analysis_changed.connect(self.on_analysis)
        ctrl.recognition.connect(self.on_recognition)
        ctrl.preview.connect(self.preview.set_image)
        ctrl.capture_state.connect(self.on_capture_state)
        ctrl.fps.connect(lambda f: setattr(self, "_fps", f))
        ctrl.orientation_changed.connect(self.on_orientation)
        ctrl.mode_changed.connect(self.on_mode)
        self._fps = 0.0
        self._last_res: RecognitionResult | None = None
        self.on_mode(ctrl.settings.mode)
        self.on_board(ctrl.display_board())

    # ------------------------------------------------------------------ действия
    def choose_region(self) -> None:
        dlg = RegionDialog(self.ctrl.settings.capture.monitor, self)
        if dlg.exec() and dlg.region:
            self.ctrl.settings.capture.region = dlg.region
            self.ctrl.settings.capture.monitor = dlg.monitor
            self.ctrl.settings.save()
            self.rec_status.setText(f"Область: {dlg.region[2]}×{dlg.region[3]} @ ({dlg.region[0]}, {dlg.region[1]})")

    def toggle_capture(self) -> None:
        if self.ctrl.capturing:
            self.ctrl.stop_capture()
        else:
            if self.ctrl.settings.capture.region is None:
                self.choose_region()
                if self.ctrl.settings.capture.region is None:
                    return
            self.ctrl.start_capture()

    def open_debug(self) -> None:
        if self.debug_window is None:
            self.debug_window = DebugWindow(self.ctrl, self)
            if self._last_res is not None:
                self.debug_window.on_recognition(self._last_res)
        self.debug_window.show()
        self.debug_window.raise_()

    def edit_fen_data(self) -> None:
        board = self.ctrl.tracker.board
        if board is None:
            self.ctrl.status.emit("Позиция ещё не определена")
            return
        info = self.ctrl.tracker.sync_info
        dlg = FenDataDialog(board, info.summary(board) if info else "", self)
        if dlg.exec() and dlg.result_board is not None:
            if self.ctrl.tracker.board is None or self.ctrl.tracker.board.piece_map() != dlg.result_board.piece_map():
                self.ctrl.status.emit("Пока окно было открыто, на доске сделали ход — данные не применены")
                return
            self.ctrl.correct_fen_data(dlg.result_board)

    def enter_fen(self) -> None:
        items = ["Только установить позицию", "Установить и откалибровать распознавание (позиция сейчас на экране)"]
        fen, ok = QInputDialog.getText(self, "Позиция", "FEN:", text=self.ctrl.display_board().fen())
        if not ok or not fen.strip():
            return
        choice, ok = QInputDialog.getItem(self, "Позиция", "Действие:", items, 1 if self.ctrl.capturing else 0, False)
        if not ok:
            return
        try:
            msg = self.ctrl.set_position_fen(fen.strip(), calibrate=choice == items[1])
            self.ctrl.status.emit(msg)
        except ValueError as exc:
            self.ctrl.status.emit(f"Неверный FEN: {exc}")

    def _pgn(self) -> str:
        return self.ctrl.tracker.pgn({"White": "?", "Black": "?"})

    def save_pgn(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить PGN", "game.pgn", "PGN (*.pgn)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._pgn())

    # ------------------------------------------------------------------ обновления
    def on_capture_state(self, running: bool) -> None:
        self.btn_capture.setText("■  Стоп" if running else "▶  Старт захвата")
        if not running:
            self.rec_status.setText("Захват остановлен")

    def on_orientation(self, white_bottom: bool) -> None:
        self.board.set_flipped(not white_bottom)
        self.eval_bar.set_flipped(not white_bottom)

    def on_mode(self, mode: str) -> None:
        rated = mode == "rated"
        self.mode_rated.setChecked(rated)
        self.mode_training.setChecked(not rated)
        self.hidden_label.setVisible(rated and self.ctrl.exploration is None)
        if rated:
            for lc in self.line_cards:
                lc.hide()
            self.board.set_arrows([])
            self.eval_bar.set_hidden(True)
            self.eval_label.setText("Скрыто")
            self.depth_label.setText("")
        else:
            self.eval_bar.set_hidden(False)

    def on_board(self, board: chess.Board) -> None:
        self.board.set_board(board)
        self.board.set_arrows([])
        self.moves_view.setPlainText(self._moves_text())
        opening = self.ctrl.opening_info()
        self.opening_label.setVisible(bool(opening and opening.opening))
        if opening and opening.opening:
            gambit = f" · {opening.gambit.ru}" if opening.gambit and opening.gambit.name != opening.opening.name else ""
            self.opening_label.setText(f"<b>{opening.title}</b>{gambit}")
        turn = "белых" if board.turn == chess.WHITE else "чёрных"
        self.btn_turn.setText(f"Ход {turn}")
        self.btn_back.setVisible(self.ctrl.exploration is not None)
        info = self.ctrl.tracker.sync_info
        self.sync_label.setVisible(info is not None)
        if info is not None and self.ctrl.tracker.board is not None:
            color = theme.TEXT_DIM if info.turn_certain else theme.WARN
            seg = self.ctrl.tracker.segments[-1]
            start = chess.Board(seg.start_fen)
            self.sync_label.setText(f"<span style='color:{color}'>Подключение с середины: {info.summary(start)}</span>")
        if self.ctrl.rated and self.ctrl.exploration is None:
            self.on_mode("rated")
        if board.is_game_over():
            self.eval_label.setText("Партия окончена: " + board.result())

    def _moves_text(self) -> str:
        pgn = self._pgn()
        body = [l for l in pgn.splitlines() if l and not l.startswith("[")]
        return " ".join(body) or "Ходов пока нет"

    def on_analysis(self, a: PositionAnalysis, infos: list[LineInfo]) -> None:
        self.hidden_label.setVisible(False)
        self.eval_bar.set_hidden(False)
        self.eval_bar.set_eval(a.white_win_percent(), a.eval_text())
        self.eval_label.setText(a.eval_text())
        src = " · кеш" if a.from_cache else ""
        speed = f" · {a.nps // 1000} тыс. поз/с" if a.nps else ""
        self.depth_label.setText(f"глубина {a.depth}{speed}{src}" if a.lines else "")
        board = self.ctrl.display_board()
        arrows = []
        for i, lc in enumerate(self.line_cards):
            if i < len(infos):
                info = infos[i]
                accent = theme.ARROW_COLORS[i] if i < len(theme.ARROW_COLORS) else theme.TEXT_DIM
                badge = ""
                if info.brilliant:
                    badge = f"<span style='color:#26c2a3; font-weight:700'>!! </span>"
                elif info.great:
                    badge = f"<span style='color:#5c8bb0; font-weight:700'>! </span>"
                san = info.san
                first = f"<b style='font-size:11pt'>{san[0] if san else ''}</b>"
                rest = " ".join(san[1:8])
                tags = list(info.motifs)
                if info.brilliant:
                    tags.insert(0, "потенциально блестящий ход (жертва с сохранением оценки)")
                elif info.great:
                    tags.insert(0, "единственный сильный ход")
                lc.set_line(info.score_text, info.white_pct >= 50, f"{badge}{first} <span style='color:{theme.TEXT_DIM}'>{rest}</span>", " · ".join(tags), accent)
                lc.show()
                if self.ctrl.settings.show_arrows and i < 3 and a.lines[i].pv:
                    arrows.append(Arrow(a.lines[i].pv[0], accent, 0.17 if i == 0 else 0.12, 210 if i == 0 else 150))
            else:
                lc.hide()
        if board.fen() == self.board.board.fen():
            self.board.set_arrows(arrows[::-1])

    def on_recognition(self, res: RecognitionResult) -> None:
        self._last_res = res
        txt = res.status
        if res.just_calibrated:
            txt += " · калибровка выполнена"
        color = theme.GOOD if res.found and res.plausible else (theme.WARN if res.found else theme.TEXT_DIM)
        self.rec_status.setText(f"<span style='color:{color}'>●</span> {txt}")
        parts = []
        if res.found and res.location:
            parts.append(f"доска {res.location.w}×{res.location.h}")
        if res.calibrated:
            name = "угаданы нейросетью" if res.auto_set else "свои" if res.set_name.startswith("custom") else res.set_name
            parts.append(f"фигуры {name}")
            parts.append(f"уверенность {res.confidence * 100:.0f}%")
        parts.append(f"{res.time_ms:.0f} мс/кадр")
        if self._fps:
            parts.append(f"{self._fps:.1f} к/с")
        parts.append("белые снизу" if res.white_bottom else "чёрные снизу")
        self.rec_stats.setText(" · ".join(parts))
