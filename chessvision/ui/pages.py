"""Страницы: разбор партии, история, статистика, настройки."""

from __future__ import annotations

import chess
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import secret_store
from ..analysis.classify import PHASE_RU, QUALITY_COLOR, QUALITY_RU, QUALITY_SYMBOL, Quality
from ..analysis.review import GameReview
from ..analysis.tactics import KIND_RU
from ..config import Settings, find_stockfish
from ..controller import AppController
from . import theme
from .board_widget import Arrow, BoardWidget
from .widgets import BarChart, StatTile, TrendChart


# ====================================================================== разбор
class ReviewPage(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        self.review: GameReview | None = None
        self.game_id: int | None = None
        title = QLabel("Разбор партии")
        title.setObjectName("Title")
        self.btn_open = QPushButton("Открыть PGN…")
        self.btn_again = QPushButton("Разобрать заново")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(260)
        self.progress.hide()
        self.note = QLabel("")
        self.note.setObjectName("Dim")
        self.note.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(self.progress)
        top.addWidget(self.btn_again)
        top.addWidget(self.btn_open)

        self.tiles = {k: StatTile(t) for k, t in (("acc", "Ваша точность"), ("opp", "Соперник"), ("err", "Ошибки / зевки"), ("br", "Блестящие ходы"))}
        tiles = QHBoxLayout()
        for t in self.tiles.values():
            tiles.addWidget(t)

        self.board = BoardWidget()
        self.board.interactive = False
        self.board.setMinimumSize(300, 300)
        self.move_info = QLabel("")
        self.move_info.setWordWrap(True)
        self.move_info.setTextFormat(Qt.TextFormat.RichText)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.board, 1)
        ll.addWidget(self.move_info)

        self.moves = QListWidget()
        self.moves.setMinimumWidth(200)
        self.moves.currentRowChanged.connect(self.show_move)
        self.report = QTextBrowser()
        self.report.setOpenExternalLinks(True)
        self.report.setMarkdown("Здесь появится AI-разбор завершённой партии.\n\nЗавершите партию на странице «Анализ», выберите партию в «Истории» или откройте PGN-файл.")

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.moves)
        split.addWidget(self.report)
        split.setSizes([420, 220, 560])

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addLayout(top)
        root.addWidget(self.note)
        root.addLayout(tiles)
        root.addWidget(split, 1)

        self.btn_open.clicked.connect(self.open_pgn)
        self.btn_again.clicked.connect(lambda: self.game_id is not None and self.ctrl.review_game(self.game_id))
        ctrl.review_started.connect(self.on_started)
        ctrl.review_progress.connect(self.on_progress)
        ctrl.review_ready.connect(self.on_ready)
        ctrl.review_failed.connect(self.on_failed)

    def open_pgn(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Открыть PGN", "", "PGN (*.pgn);;Все файлы (*)")
        if not path:
            return
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        gid = self.ctrl.import_pgn_game(text, self._ask_color(text))
        if gid is None:
            QMessageBox.warning(self, "PGN", "Не удалось прочитать партию из файла")
            return
        self.ctrl.review_game(gid)

    def _ask_color(self, text: str) -> str | None:
        """Чьи ошибки разбирать. Если имени игрока в PGN нет, спрашивает: иначе задачи соберутся из ошибок соперника."""
        parsed = self.ctrl.load_pgn(text)
        if parsed is None:
            return None
        white, black = parsed[2].get("White", "?"), parsed[2].get("Black", "?")
        if self.ctrl.settings.player_name in (white, black):
            return None
        box = QMessageBox(QMessageBox.Icon.Question, "PGN", f"{white} — {black}\n\nЗа кого вы играли?", parent=self)
        b_white = box.addButton("Белыми", QMessageBox.ButtonRole.AcceptRole)
        b_black = box.addButton("Чёрными", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(b_white)
        box.exec()
        return "black" if box.clickedButton() is b_black else "white"

    def on_started(self, game_id: int) -> None:
        self.game_id = game_id
        self.progress.setValue(0)
        self.progress.show()
        self.note.setText(f"Идёт анализ партии №{game_id} движком Stockfish…")

    def on_progress(self, i: int, n: int) -> None:
        self.progress.setMaximum(n)
        self.progress.setValue(i)

    def on_failed(self, msg: str) -> None:
        self.progress.hide()
        self.note.setText(msg)

    def on_ready(self, game_id: int, review: GameReview, md: str, note: str) -> None:
        self.progress.hide()
        self.show_review(game_id, review, md, note)

    def show_review(self, game_id: int, review: GameReview, md: str, note: str = "") -> None:
        self.game_id = game_id
        self.review = review
        row = self.ctrl.db.get_game(game_id)
        color = chess.WHITE if (row is None or row.user_color == "white") else chess.BLACK
        self.board.set_flipped(color == chess.BLACK)
        me, opp = review.side(color), review.side(not color)
        self.tiles["acc"].set_value(f"{me.accuracy:.1f}%")
        self.tiles["opp"].set_value(f"{opp.accuracy:.1f}%")
        errs = me.counts.get("mistake", 0) + me.counts.get("miss", 0)
        self.tiles["err"].set_value(f"{errs} / {me.counts.get('blunder', 0)}")
        self.tiles["br"].set_value(str(me.counts.get("brilliant", 0)))
        self.note.setText(note or f"Партия №{game_id} · результат {review.result}")
        self.report.setMarkdown(md)
        self.moves.clear()
        for m in review.moves:
            q = Quality(m.quality)
            item = QListWidgetItem(f"{m.label}{QUALITY_SYMBOL[q]}   {m.eval_after}")
            item.setForeground(QColor(QUALITY_COLOR[q]) if q not in (Quality.EXCELLENT, Quality.GOOD) else QColor(theme.TEXT))
            item.setToolTip(QUALITY_RU[q])
            self.moves.addItem(item)
        if review.moves:
            self.moves.setCurrentRow(0)

    def show_move(self, idx: int) -> None:
        if self.review is None or not 0 <= idx < len(self.review.moves):
            return
        m = self.review.moves[idx]
        b = chess.Board(m.fen_before)
        mv = chess.Move.from_uci(m.uci)
        arrows = []
        if m.best_uci and m.best_uci != m.uci:
            arrows.append(Arrow(chess.Move.from_uci(m.best_uci), theme.ARROW_COLORS[0], 0.15, 200))
        after = b.copy()
        after.push(mv)
        self.board.set_board(after)
        self.board.set_arrows(arrows)
        q = Quality(m.quality)
        txt = (
            f"<b style='color:{QUALITY_COLOR[q]}'>{m.label}{QUALITY_SYMBOL[q]} — {QUALITY_RU[q]}</b> "
            f"({PHASE_RU[m.phase]})<br>Шансы: {m.win_before:.0f}% → {m.win_after:.0f}% · оценка {m.eval_after}"
        )
        if m.best_san and m.best_uci != m.uci:
            txt += f"<br>Лучше: <b>{m.best_san}</b> ({m.best_eval}) — {' '.join(m.best_pv_san[:6])}"
        if m.motifs:
            txt += f"<br><span style='color:{theme.TEXT_DIM}'>{'; '.join(m.motifs)}</span>"
        if m.brilliancy:
            txt += f"<br><span style='color:#26c2a3'>{'; '.join(m.brilliancy)}</span>"
        self.move_info.setText(txt)


# ====================================================================== история
class HistoryPage(QWidget):
    COLS = ["№", "Дата", "Режим", "Белые", "Чёрные", "Результат", "Ходов", "Точность", "Зевки", "Ошибки", "!!"]

    def __init__(self, ctrl: AppController, on_open) -> None:  # noqa: ANN001
        super().__init__()
        self.ctrl = ctrl
        self.on_open = on_open
        title = QLabel("История партий")
        title.setObjectName("Title")
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.doubleClicked.connect(lambda _: self.open_selected())
        b_open = QPushButton("Открыть разбор")
        b_open.setObjectName("Primary")
        b_review = QPushButton("Разобрать заново")
        b_export = QPushButton("Экспорт PGN…")
        b_delete = QPushButton("Удалить")
        b_open.clicked.connect(self.open_selected)
        b_review.clicked.connect(self.review_selected)
        b_export.clicked.connect(self.export_selected)
        b_delete.clicked.connect(self.delete_selected)
        btns = QHBoxLayout()
        for b in (b_open, b_review, b_export, b_delete):
            btns.addWidget(b)
        btns.addStretch(1)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addWidget(title)
        root.addLayout(btns)
        root.addWidget(self.table, 1)
        ctrl.game_saved.connect(lambda _: self.refresh())
        ctrl.review_ready.connect(lambda *_: self.refresh())
        self.refresh()

    def refresh(self) -> None:
        rows = self.ctrl.db.list_games()
        self.table.setRowCount(len(rows))
        mode_ru = {"training": "Тренировка", "rated": "Рейтинговая", "import": "Импорт"}
        for i, g in enumerate(rows):
            vals = [
                str(g.id), g.created_at.replace("T", " "), mode_ru.get(g.mode, g.mode), g.white, g.black, g.result,
                str((g.ply_count + 1) // 2), f"{g.accuracy:.1f}%" if g.accuracy is not None else "—",
                str(g.blunders) if g.blunders is not None else "—", str(g.mistakes) if g.mistakes is not None else "—",
                str(g.brilliants) if g.brilliants is not None else "—",
            ]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.ItemDataRole.UserRole, g.id)
                self.table.setItem(i, j, it)

    def _selected_id(self) -> int | None:
        r = self.table.currentRow()
        if r < 0:
            return None
        it = self.table.item(r, 0)
        return int(it.data(Qt.ItemDataRole.UserRole)) if it else None

    def open_selected(self) -> None:
        gid = self._selected_id()
        if gid is not None:
            self.on_open(gid)

    def review_selected(self) -> None:
        gid = self._selected_id()
        if gid is not None:
            self.ctrl.review_game(gid)
            self.on_open(gid, force_wait=True)

    def export_selected(self) -> None:
        gid = self._selected_id()
        row = self.ctrl.db.get_game(gid) if gid is not None else None
        if row is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт PGN", f"game_{gid}.pgn", "PGN (*.pgn)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(row.pgn)

    def delete_selected(self) -> None:
        gid = self._selected_id()
        if gid is None:
            return
        if QMessageBox.question(self, "Удалить", f"Удалить партию №{gid}? Это действие необратимо.") == QMessageBox.StandardButton.Yes:
            self.ctrl.db.delete_game(gid)
            self.refresh()


# ====================================================================== статистика
class StatsPage(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        title = QLabel("Статистика")
        title.setObjectName("Title")
        self.tiles = {
            k: StatTile(t)
            for k, t in (
                ("games", "Партий"), ("acc", "Средняя точность"), ("acpl", "ACPL"),
                ("score", "Победы / ничьи / поражения"), ("br", "Блестящие ходы"),
            )
        }
        grid = QHBoxLayout()
        for t in self.tiles.values():
            grid.addWidget(t)
        self.trend = TrendChart()
        self.errors = BarChart()
        self.phases = BarChart()
        self.motifs = BarChart()
        g1, l1 = QGroupBox("Точность по партиям"), QVBoxLayout()
        l1.addWidget(self.trend)
        g1.setLayout(l1)
        g2, l2 = QGroupBox("Точность по фазам"), QVBoxLayout()
        l2.addWidget(self.phases)
        g2.setLayout(l2)
        g3, l3 = QGroupBox("Ошибки (всего)"), QVBoxLayout()
        l3.addWidget(self.errors)
        g3.setLayout(l3)
        g4, l4 = QGroupBox("Упущенные тактические мотивы"), QVBoxLayout()
        l4.addWidget(self.motifs)
        g4.setLayout(l4)
        charts = QGridLayout()
        charts.addWidget(g1, 0, 0, 1, 2)
        charts.addWidget(g2, 1, 0)
        charts.addWidget(g3, 1, 1)
        charts.addWidget(g4, 2, 0, 1, 2)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.addLayout(grid)
        il.addLayout(charts)
        il.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addWidget(title)
        root.addWidget(scroll, 1)
        ctrl.review_ready.connect(lambda *_: self.refresh())
        ctrl.game_saved.connect(lambda _: self.refresh())
        self.refresh()

    def refresh(self) -> None:
        s = self.ctrl.db.stats()
        self.tiles["games"].set_value(f"{s['games']} ({s['reviewed']} разобр.)")
        self.tiles["acc"].set_value(f"{s['accuracy']:.1f}%" if s["accuracy"] is not None else "—")
        self.tiles["acpl"].set_value(f"{s['acpl']:.0f}" if s["acpl"] is not None else "—")
        self.tiles["score"].set_value(f"{s['wins']} / {s['draws']} / {s['losses']}")
        self.tiles["br"].set_value(str(s["brilliants"]))
        self.trend.set_points([(f"Партия №{gid} · {dt[:10]}", acc) for gid, dt, acc in s["trend"]])
        self.phases.set_items([(PHASE_RU[k], v) for k, v in s["phase_accuracy"].items()])
        errs = [("Неточности", s["inaccuracies"]), ("Ошибки", s["mistakes"]), ("Зевки", s["blunders"])]
        self.errors.set_items([(k, float(v)) for k, v in errs], max_value=max([v for _, v in errs] + [1]), suffix="")
        mm = list(s["missed_motifs"].items())[:6]
        self.motifs.set_items([(KIND_RU.get(k, k), float(v)) for k, v in mm], max_value=max([v for _, v in mm] + [1]), suffix="")


# ====================================================================== настройки
class SettingsPage(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        s = ctrl.settings
        title = QLabel("Настройки")
        title.setObjectName("Title")

        # движок
        self.engine_path = QLineEdit(s.engine.path)
        browse = QPushButton("…")
        browse.setFixedWidth(36)
        browse.clicked.connect(self._browse)
        path_row = QHBoxLayout()
        path_row.addWidget(self.engine_path, 1)
        path_row.addWidget(browse)
        self.threads = QSpinBox(); self.threads.setRange(1, 256); self.threads.setValue(s.engine.threads)
        self.hash = QSpinBox(); self.hash.setRange(16, 65536); self.hash.setSingleStep(64); self.hash.setValue(s.engine.hash_mb); self.hash.setSuffix(" МБ")
        self.multipv = QSpinBox(); self.multipv.setRange(1, 5); self.multipv.setValue(s.engine.multipv)
        self.prev_depth = QSpinBox(); self.prev_depth.setRange(4, 30); self.prev_depth.setValue(s.engine.preview_depth)
        self.prev_time = QDoubleSpinBox(); self.prev_time.setRange(0.1, 5); self.prev_time.setSingleStep(0.1); self.prev_time.setValue(s.engine.preview_time); self.prev_time.setSuffix(" с")
        self.deep_depth = QSpinBox(); self.deep_depth.setRange(8, 60); self.deep_depth.setValue(s.engine.deep_depth)
        self.deep_time = QDoubleSpinBox(); self.deep_time.setRange(0.5, 120); self.deep_time.setValue(s.engine.deep_time); self.deep_time.setSuffix(" с")
        self.rev_time = QDoubleSpinBox(); self.rev_time.setRange(0.05, 10); self.rev_time.setSingleStep(0.05); self.rev_time.setValue(s.engine.review_time); self.rev_time.setSuffix(" с/ход")
        self.rev_depth = QSpinBox(); self.rev_depth.setRange(6, 40); self.rev_depth.setValue(s.engine.review_depth)
        ge = QGroupBox("Stockfish")
        fe = QFormLayout(ge)
        fe.addRow("Путь к движку:", path_row)
        fe.addRow("Потоки (Threads):", self.threads)
        fe.addRow("Хеш (Hash):", self.hash)
        fe.addRow("Число линий (MultiPV):", self.multipv)
        fe.addRow("Предв. оценка — глубина:", self.prev_depth)
        fe.addRow("Предв. оценка — не позже:", self.prev_time)
        fe.addRow("Углублённый анализ — глубина:", self.deep_depth)
        fe.addRow("Углублённый анализ — время:", self.deep_time)
        fe.addRow("Разбор партии — время:", self.rev_time)
        fe.addRow("Разбор партии — глубина:", self.rev_depth)

        # захват
        self.fps = QDoubleSpinBox(); self.fps.setRange(1, 30); self.fps.setValue(s.capture.fps); self.fps.setSuffix(" к/с")
        self.stable = QSpinBox(); self.stable.setRange(1, 10); self.stable.setValue(s.capture.stable_frames)
        self.region_is_board = QCheckBox("Выбранная область — точно доска (без автопоиска)")
        self.region_is_board.setChecked(s.capture.region_is_board)
        self.arrows = QCheckBox("Показывать стрелки лучших ходов")
        self.arrows.setChecked(s.show_arrows)
        self.auto_review = QCheckBox("Автоматически разбирать партию после завершения")
        self.auto_review.setChecked(s.auto_review)
        self.player = QLineEdit(s.player_name)
        gc = QGroupBox("Захват и интерфейс")
        fc = QFormLayout(gc)
        fc.addRow("Частота кадров:", self.fps)
        fc.addRow("Стабильных кадров до хода:", self.stable)
        fc.addRow(self.region_is_board)
        fc.addRow(self.arrows)
        fc.addRow(self.auto_review)
        fc.addRow("Ваше имя (для PGN):", self.player)
        btn_reset_cal = QPushButton("Сбросить калибровку фигур")
        btn_reset_cal.clicked.connect(self._reset_calibration)
        fc.addRow(btn_reset_cal)

        # LLM
        self.provider = QComboBox()
        for key, name in (("none", "Без LLM (отчёт по фактам Stockfish)"), ("ollama", "Ollama (локально)"),
                          ("openai", "OpenAI-совместимый (LM Studio, облако)"), ("anthropic", "Anthropic Claude (облако)")):
            self.provider.addItem(name, key)
        self.provider.setCurrentIndex(max(0, self.provider.findData(s.llm.provider)))
        self.model = QLineEdit(s.llm.model)
        self.model.setPlaceholderText("по умолчанию: llama3.1 / gpt-4o-mini / claude-opus-5-5")
        self.base_url = QLineEdit(s.llm.base_url)
        self.base_url.setPlaceholderText("http://localhost:11434 или http://localhost:1234/v1")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_delete = QPushButton("Удалить ключ")
        self.key_delete.clicked.connect(self._delete_key)
        key_row = QHBoxLayout()
        key_row.addWidget(self.api_key, 1)
        key_row.addWidget(self.key_delete)
        self.provider.currentIndexChanged.connect(self._show_key_state)
        self._show_key_state()
        gl = QGroupBox("AI-тренер (LLM)")
        fl = QFormLayout(gl)
        fl.addRow("Провайдер:", self.provider)
        fl.addRow("Модель:", self.model)
        fl.addRow("Адрес сервера:", self.base_url)
        fl.addRow("API-ключ:", key_row)
        hint = QLabel("LLM получает только проверенные Stockfish факты; ходы, которых нет в анализе, вырезаются из ответа.")
        hint.setObjectName("Dim")
        hint.setWordWrap(True)
        fl.addRow(hint)

        save = QPushButton("Сохранить и применить")
        save.setObjectName("Primary")
        save.clicked.connect(self.save)
        self.saved = QLabel("")
        self.saved.setObjectName("Dim")
        cols = QHBoxLayout()
        left = QVBoxLayout(); left.addWidget(ge); left.addStretch(1)
        right = QVBoxLayout(); right.addWidget(gc); right.addWidget(gl); right.addStretch(1)
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        bottom = QHBoxLayout()
        bottom.addWidget(self.saved, 1)
        bottom.addWidget(save)
        inner = QWidget()
        il = QVBoxLayout(inner)
        il.addLayout(cols)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addWidget(title)
        root.addWidget(scroll, 1)
        root.addLayout(bottom)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Stockfish", "", "Программы (*.exe);;Все файлы (*)")
        if path:
            self.engine_path.setText(path)

    def _reset_calibration(self) -> None:
        self.ctrl.reset_calibration()
        self.saved.setText("Выученные наборы фигур удалены, встроенные остались")

    def _show_key_state(self) -> None:
        """Сам ключ не показывается: видно только, сохранён ли он для выбранного провайдера."""
        provider = self.provider.currentData()
        needs_key = provider in secret_store.ENV_VARS
        stored = bool(secret_store.api_key(provider))
        self.api_key.clear()
        self.api_key.setEnabled(needs_key)
        self.key_delete.setEnabled(stored)
        if not needs_key:
            text = "не нужен"
        elif stored:
            where = "в Windows" if secret_store.persistent(secret_store.default_store()) else "до выхода из программы"
            text = f"сохранён {where}; введите новый, чтобы заменить"
        else:
            text = f"не задан (можно через {secret_store.ENV_VARS[provider]})"
        self.api_key.setPlaceholderText(text)

    def _delete_key(self) -> None:
        provider = self.provider.currentData()
        try:
            secret_store.default_store().delete(provider)
        except secret_store.SecretStoreError as exc:
            self.saved.setText(f"Ключ не удалён: {exc}")
            return
        s = self.ctrl.settings
        if s.llm.provider == provider:
            s.llm.api_key = ""
            self.ctrl.apply_settings(s)
        self._show_key_state()
        self.saved.setText("Ключ удалён из диспетчера учётных данных Windows")

    def save(self) -> None:
        s: Settings = self.ctrl.settings
        provider, new_key = self.provider.currentData(), self.api_key.text().strip()
        if new_key:
            try:
                secret_store.default_store().set(provider, new_key)
            except secret_store.SecretStoreError as exc:
                self.saved.setText(f"Ключ не сохранён: {exc}")
                return
        e = s.engine
        e.path = self.engine_path.text().strip()
        e.threads, e.hash_mb, e.multipv = self.threads.value(), self.hash.value(), self.multipv.value()
        e.preview_depth, e.preview_time = self.prev_depth.value(), self.prev_time.value()
        e.deep_depth, e.deep_time = self.deep_depth.value(), self.deep_time.value()
        e.review_time, e.review_depth = self.rev_time.value(), self.rev_depth.value()
        c = s.capture
        c.fps, c.stable_frames, c.region_is_board = self.fps.value(), self.stable.value(), self.region_is_board.isChecked()
        s.show_arrows = self.arrows.isChecked()
        s.auto_review = self.auto_review.isChecked()
        s.player_name = self.player.text().strip() or "Я"
        s.llm.provider, s.llm.api_key = provider, secret_store.api_key(provider)
        s.llm.model, s.llm.base_url = self.model.text().strip(), self.base_url.text().strip()
        self._show_key_state()
        if e.path and not find_stockfish(e.path):
            self.saved.setText("Файл движка не найден")
            return
        self.ctrl.apply_settings(s)
        self.engine_path.setText(s.engine.path)
        self.saved.setText("Сохранено. Частота кадров применится при следующем запуске захвата.")
