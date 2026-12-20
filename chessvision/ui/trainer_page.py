"""Страница «Тренажёр»: задачи из своих ошибок, дебюты, слабые стороны, прогресс."""

from __future__ import annotations

import time
from datetime import datetime

import chess
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..controller import AppController
from ..training.openings import OpeningDrill, default_book, move_idea, name_ru
from ..training.profile import MIN_GAMES, Weakness, load_profile
from ..training.puzzles import THEME_RU, Attempt
from ..training.srs import MASTERED_DAYS, Grade, auto_grade
from ..training.store import Stored
from . import theme
from .board_widget import Arrow, BoardWidget
from .widgets import BarChart, StatTile, TrendChart

REPLY_DELAY = 450  # мс: ответ соперника виден как отдельный ход


def colored(text: str, color: str) -> str:
    return f"<b style='color:{color}'>{text}</b>"


def label(text: str = "", dim: bool = False) -> QLabel:
    w = QLabel(text)
    w.setWordWrap(True)
    w.setTextFormat(Qt.TextFormat.RichText)
    if dim:
        w.setObjectName("Dim")
    return w


def scrolled(inner: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(inner)
    s.setFrameShape(QScrollArea.Shape.NoFrame)
    return s


def due_text(due: datetime, now: datetime | None = None) -> str:
    minutes = (due - (now or datetime.now())).total_seconds() / 60
    if minutes < 1:
        return "сейчас"
    if minutes < 90:
        return f"через {minutes:.0f} мин"
    if minutes < 36 * 60:
        return f"через {minutes / 60:.0f} ч"
    return f"через {minutes / 1440:.0f} дн."


# ====================================================================== задачи
class PuzzleTab(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        self.stored: Stored | None = None
        self.attempt: Attempt | None = None
        self._started = 0.0
        self._recorded = False
        self.board = BoardWidget()
        self.board.interactive = False
        self.board.move_made.connect(self.on_move)

        self.theme_box = QComboBox()
        self.theme_box.currentIndexChanged.connect(lambda _: self.next())
        self.counts = label(dim=True)
        self.title = label()
        self.title.setStyleSheet("font-size:13pt;")
        self.source = label(dim=True)
        self.feedback = label()
        self.feedback.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.btn_hint = QPushButton("Подсказка")
        self.btn_show = QPushButton("Показать решение")
        self.btn_next = QPushButton("Следующая")
        self.btn_next.setObjectName("Primary")
        self.btn_delete = QPushButton("Убрать задачу")
        self.btn_scan = QPushButton()
        self.btn_hint.clicked.connect(self.hint)
        self.btn_show.clicked.connect(self.show_solution)
        self.btn_next.clicked.connect(self.next)
        self.btn_delete.clicked.connect(self.delete)
        self.btn_scan.clicked.connect(self.ctrl.build_missing_puzzles)

        buttons = QGridLayout()
        for i, b in enumerate((self.btn_hint, self.btn_show, self.btn_next, self.btn_delete)):
            buttons.addWidget(b, i // 2, i % 2)
        head = QHBoxLayout()
        head.addWidget(QLabel("Тема:"))
        head.addWidget(self.theme_box, 1)
        right = QVBoxLayout()
        right.addLayout(head)
        right.addWidget(self.counts)
        right.addWidget(self.title)
        right.addWidget(self.source)
        right.addWidget(self.feedback, 1)
        right.addLayout(buttons)
        right.addWidget(self.btn_scan)
        side = QWidget()
        side.setLayout(right)
        side.setMinimumWidth(360)
        side.setMaximumWidth(460)
        root = QHBoxLayout(self)
        root.addWidget(self.board, 1)
        root.addWidget(side)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._after_reply)
        ctrl.puzzles_changed.connect(self._on_new_puzzles)
        ctrl.puzzle_progress.connect(lambda text: self.btn_scan.setText(text))
        self.refresh_themes()
        self.next()

    # ------------------------------------------------------------------ выбор
    def refresh_themes(self) -> None:
        current = self.theme_box.currentData()
        self.theme_box.blockSignals(True)
        self.theme_box.clear()
        self.theme_box.addItem("Все темы", "")
        for t, n in self.ctrl.training.themes().items():
            self.theme_box.addItem(f"{THEME_RU.get(t, t).capitalize()} ({n})", t)
        self.theme_box.setCurrentIndex(max(0, self.theme_box.findData(current)))
        self.theme_box.blockSignals(False)
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        p = self.ctrl.training.progress()
        self.counts.setText(f"К повторению: <b>{p['due']}</b> · новых: {p['new']} · выучено: {p['mastered']} из {p['total']}")
        waiting = len(self.ctrl.training.unscanned_games())
        self.btn_scan.setVisible(waiting > 0)
        self.btn_scan.setEnabled(self.ctrl.engine_ready and not self.ctrl.building_puzzles)
        if not self.ctrl.building_puzzles:
            self.btn_scan.setText(f"Собрать задачи из прошлых партий ({waiting})")

    def _on_new_puzzles(self, _added: int) -> None:
        self.refresh_themes()
        if self.stored is None:
            self.next()

    def choose_theme(self, key: str) -> None:
        self.refresh_themes()
        i = self.theme_box.findData(key)
        if i == self.theme_box.currentIndex():
            self.next()
        else:
            self.theme_box.setCurrentIndex(max(0, i))

    def next(self) -> None:
        self._leave()
        last = self.stored.puzzle.id if self.stored else None
        chosen = self.theme_box.currentData() or ""
        self.stored = self.ctrl.training.next_puzzle(theme=chosen, exclude=last)
        self._refresh_counts()
        if self.stored is None:
            self._show_empty(chosen)
            return
        p = self.stored.puzzle
        self.attempt = Attempt(p)
        self._recorded = False
        self._started = time.monotonic()
        self.board.set_flipped(p.color == "black")
        self.board.set_board(self.attempt.board)
        self.board.set_arrows([])
        self.board.marked = set()
        self.board.interactive = True
        self.title.setText(p.title)
        src = f"Из партии №{p.game_id}, ход {p.move_number}" if p.game_id else f"Ход {p.move_number}"
        if p.opening:
            src += f" · {name_ru(p.opening)}"
        if self.stored.repeats > 1:
            src += f" · повторялась в партиях: {self.stored.repeats}"
        self.source.setText(src)
        self.feedback.setText("Здесь вы ошиблись. Найдите ход сильнее.")
        for b in (self.btn_hint, self.btn_show, self.btn_delete):
            b.setEnabled(True)

    def _show_empty(self, chosen: str) -> None:
        self.attempt = None
        self.board.interactive = False
        self.board.set_board(chess.Board())
        self.board.set_arrows([])
        self.source.setText("")
        for b in (self.btn_hint, self.btn_show, self.btn_delete):
            b.setEnabled(False)
        due = self.ctrl.training.next_due()
        if due is None:
            self.title.setText("Задач пока нет")
            self.feedback.setText(
                "Задачи собираются из ваших ошибок. Завершите партию на странице «Анализ» или откройте PGN на странице "
                "«Разбор партии» — после разбора задачи появятся здесь."
            )
        else:
            self.title.setText("На сегодня всё" if not chosen else "По этой теме всё решено")
            self.feedback.setText(f"Следующее повторение — {due_text(due)}." if due > datetime.now() else "По другим темам задачи ещё есть.")

    # ------------------------------------------------------------------ решение
    def on_move(self, move: chess.Move) -> None:
        a = self.attempt
        if a is None or a.solved or self._timer.isActive():
            return
        san = a.board.san(move)
        if not a.is_right(move):
            a.errors += 1
            self.board.marked = {move.from_square, move.to_square}
            self.board.update()
            same = a.step == 0 and move.uci() == a.puzzle.played
            why = "именно так вы сыграли в партии" if same else "есть ход сильнее"
            self.feedback.setText(f"{colored('✗ ' + san, theme.BAD)} — {why}. Попробуйте ещё раз.")
            return
        self.board.marked = set()
        reply = a.play(move)
        if reply is None:
            self.board.set_board(a.board)
            self._finish()
            return
        before = a.board.copy()
        before.pop()
        self.board.set_board(before)
        self.board.interactive = False
        self.feedback.setText(f"{colored('✓ ' + san, theme.GOOD)} — верно. Соперник отвечает {before.san(reply)}…")
        self._timer.start(REPLY_DELAY)

    def _after_reply(self) -> None:
        if self.attempt is None:
            return
        self.board.set_board(self.attempt.board)
        self.board.interactive = True
        self.feedback.setText(self.feedback.text() + "<br>Найдите продолжение.")

    def hint(self) -> None:
        a = self.attempt
        if a is None or a.solved:
            return
        text, sq = a.hint()
        self.board.marked = {sq} if sq is not None else set()
        self.board.update()
        self.feedback.setText(text)

    def show_solution(self) -> None:
        a = self.attempt
        if a is None or a.solved:
            return
        self._timer.stop()
        a.revealed = True
        while not a.solved:
            a.play(chess.Move.from_uci(a.current.best))
        self.board.marked = set()
        self.board.set_board(a.board)
        self._finish()

    def _grade(self) -> Grade:
        a = self.attempt
        assert a is not None
        right = a.solved and not a.errors and not a.revealed
        return auto_grade(right, a.hints > 0, time.monotonic() - self._started, len(a.puzzle.steps))

    def _record(self) -> str:
        assert self.stored and self.stored.puzzle.id is not None
        self._recorded = True
        grade = self._grade()
        card = self.ctrl.training.answer(self.stored.puzzle.id, grade, time.monotonic() - self._started)
        self._refresh_counts()
        return due_text(card.due)

    def _finish(self) -> None:
        a = self.attempt
        assert a is not None
        self.board.interactive = False
        for b in (self.btn_hint, self.btn_show):
            b.setEnabled(False)
        if a.revealed:
            head = colored("Решение", theme.WARN)
        elif a.errors:
            head = colored("Решено не с первого раза", theme.WARN)
        else:
            head = colored("✓ Верно!", theme.GOOD)
        line = " ".join(s.best_san + (f" {s.reply_san}" if s.reply_san else "") for s in a.puzzle.steps)
        body = "".join(f"<p>{t}</p>" for t in a.puzzle.explanation)
        when = self._record()
        self.feedback.setText(
            f"{head}<p>Решение: <b>{line}</b> · тема: {a.puzzle.theme_text}</p>{body}"
            f"<p style='color:{theme.TEXT_DIM}'>Повторение {when}.</p>"
        )
        self.board.set_arrows([Arrow(a.board.peek(), theme.ARROW_COLORS[0])])

    def _leave(self) -> None:
        """Уход с начатой задачи, где уже была ошибка или подсказка, засчитывается как ошибка."""
        self._timer.stop()
        a = self.attempt
        if a is not None and not self._recorded and (a.errors or a.hints):
            self._record()
        self.attempt = None

    def delete(self) -> None:
        if self.stored and self.stored.puzzle.id is not None:
            self._recorded = True
            self.ctrl.training.delete_puzzle(self.stored.puzzle.id)
            self.refresh_themes()
            self.next()


# ====================================================================== дебюты
class OpeningTab(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        self.drill: OpeningDrill | None = None
        self.group = ""
        self._judging: tuple[str, str] | None = None
        self.board = BoardWidget()
        self.board.interactive = False
        self.board.move_made.connect(self.on_move)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Найти дебют: итальянская, Sicilian, гамбит…")
        self.search.textChanged.connect(self._filter)
        self.only_gambits = QCheckBox("Только гамбиты")
        self.only_gambits.toggled.connect(self._filter)
        self.side = QComboBox()
        self.side.addItem("Играть белыми", "white")
        self.side.addItem("Играть чёрными", "black")
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setSpacing(2)
        self.list.itemDoubleClicked.connect(lambda _: self.start())
        self.btn_start = QPushButton("Начать")
        self.btn_start.setObjectName("Primary")
        self.btn_start.clicked.connect(lambda: self.start())
        self.btn_hint = QPushButton("Подсказка")
        self.btn_hint.clicked.connect(self.hint)
        self.name = label()
        self.name.setStyleSheet("font-size:13pt;")
        self.line = label(dim=True)
        self.feedback = label("Выберите дебют. Соперник каждый раз отвечает по-разному, чаще — так, как вы ещё не встречали или где ошибались.")
        self.feedback.setAlignment(Qt.AlignmentFlag.AlignTop)

        row = QHBoxLayout()
        row.addWidget(self.side, 1)
        row.addWidget(self.only_gambits)
        btns = QHBoxLayout()
        btns.addWidget(self.btn_start, 1)
        btns.addWidget(self.btn_hint, 1)
        right = QVBoxLayout()
        right.addWidget(self.search)
        right.addLayout(row)
        right.addWidget(self.list, 2)
        right.addLayout(btns)
        right.addWidget(self.name)
        right.addWidget(self.line)
        right.addWidget(self.feedback, 1)
        side = QWidget()
        side.setLayout(right)
        side.setMinimumWidth(360)
        side.setMaximumWidth(460)
        root = QHBoxLayout(self)
        root.addWidget(self.board, 1)
        root.addWidget(side)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._reply)
        ctrl.move_judged.connect(self._on_judged)
        self._filled = False
        self.btn_hint.setEnabled(False)

    def showEvent(self, e) -> None:  # noqa: ANN001, N802
        super().showEvent(e)
        self.fill()

    def fill(self) -> None:
        if self._filled:
            return
        self._filled = True
        runs: dict[str, int] = {}
        for r in self.ctrl.training.opening_runs():
            runs[r["grp"]] = runs.get(r["grp"], 0) + r["runs"]
        for name, n in default_book().groups:
            done = f" · пройдено {runs[name]}" if name in runs else ""
            item = QListWidgetItem(f"{name_ru(name)} — линий: {n}{done}")
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setToolTip(name)
            self.list.addItem(item)
        self._filter()

    def _filter(self) -> None:
        words = self.search.text().lower().replace("ё", "е").split()
        first = None
        for i in range(self.list.count()):
            it = self.list.item(i)
            name = it.data(Qt.ItemDataRole.UserRole)
            text = f"{it.text()} {name}".lower().replace("ё", "е")
            ok = all(w in text for w in words) and (not self.only_gambits.isChecked() or "gambit" in name.lower())
            it.setHidden(not ok)
            first = first or (it if ok else None)
        cur = self.list.currentItem()
        if first is not None and (cur is None or cur.isHidden()):
            self.list.setCurrentItem(first)

    def choose(self, name: str, color: str | None = None) -> None:
        self.fill()
        self.search.clear()
        self.only_gambits.setChecked(False)
        if color:
            self.side.setCurrentIndex(self.side.findData(color))
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == name:
                self.list.setCurrentRow(i)
                # список мог только что заполниться: прокрутка сработает после его раскладки
                QTimer.singleShot(0, lambda: self.list.scrollToItem(self.list.currentItem(), QListWidget.ScrollHint.PositionAtCenter))
                self.start()
                return

    # ------------------------------------------------------------------ игра
    def start(self) -> None:
        item = self.list.currentItem()
        if item is None or item.isHidden():
            return
        self._timer.stop()
        self._judging = None
        self.group = item.data(Qt.ItemDataRole.UserRole)
        color = self.side.currentData()
        self.drill = OpeningDrill(
            default_book(), self.group, color == "white", stats=self.ctrl.training.opening_stats(color)
        )
        self.board.set_flipped(color == "black")
        self.board.marked = set()
        self.btn_start.setText("Заново")
        self.feedback.setText("Играйте ходы дебюта — соперник ответит.")
        self._show()
        self._continue()

    def _show(self) -> None:
        d = self.drill
        assert d is not None
        self.board.set_board(d.board)
        self.board.set_arrows([])
        op = d.opening
        self.name.setText(f"{op.ru} <span style='color:{theme.TEXT_DIM}'>({op.eco})</span>" if op else name_ru(self.group))
        self.line.setText(chess.Board().variation_san(d.board.move_stack) if d.board.move_stack else "")

    def _continue(self) -> None:
        d = self.drill
        assert d is not None
        if d.finished:
            self._finish()
            return
        self.board.interactive = d.my_turn
        self.btn_hint.setEnabled(d.my_turn)
        if not d.my_turn:
            self._timer.start(REPLY_DELAY)

    def _reply(self) -> None:
        if self.drill is None or self.drill.finished or self.drill.my_turn:
            return
        self.drill.reply()
        self._show()
        self._continue()

    def on_move(self, move: chess.Move) -> None:
        d = self.drill
        if d is None or d.finished or not d.my_turn:
            return
        san = d.board.san(move)
        res = d.check(move)
        self.board.marked = set()
        if res.kind == "group":
            idea = move_idea(d.board, move)
            self.feedback.setText(f"{colored('✓ ' + san, theme.GOOD)}" + (f" — {idea}." if idea else " — ход по теории."))
            d.play(move)
            self._show()
            self._continue()
            return
        self.board.marked = {move.from_square, move.to_square}
        self.board.update()
        if res.kind == "other":
            name = f"это {res.opening.ru}" if res.opening else "это другой дебют"
            self.feedback.setText(f"{colored(san, theme.ACCENT)} — известный ход, но {name}. Сейчас тренируем: {name_ru(self.group)}.")
            return
        d.blame()
        self.feedback.setText(f"{colored('✗ ' + san, theme.BAD)} — такого продолжения в этом дебюте нет. Попробуйте ещё раз.")
        if self.ctrl.engine_ready:
            self._judging = (d.board.fen(), move.uci())
            self.ctrl.judge_move(d.board, move)

    def _on_judged(self, fen: str, uci: str, loss: float, best_san: str) -> None:
        if self._judging != (fen, uci) or self.drill is None or self.drill.board.fen() != fen:
            return
        self._judging = None
        if loss < 4:
            verdict = "По оценке Stockfish ход не хуже теоретических, просто он не из этого дебюта."
        elif loss < 10:
            verdict = f"Stockfish: ход немного слабее ({loss:.0f}% шансов)."
        else:
            verdict = f"Stockfish: это ошибка, теряется {loss:.0f}% шансов."
        self.feedback.setText(f"{self.feedback.text()}<p>{verdict}</p>")

    def hint(self) -> None:
        d = self.drill
        if d is None or not d.my_turn or d.finished:
            return
        d.blame()
        best = sorted(d.options().items(), key=lambda kv: -kv[1])[:3]
        mvs = [chess.Move.from_uci(u) for u, _ in best]
        self.board.set_arrows([Arrow(m, theme.ARROW_COLORS[i]) for i, m in reversed(list(enumerate(mvs)))])
        idea = move_idea(d.board, mvs[0])
        names = ", ".join(d.board.san(m) for m in mvs)
        self.feedback.setText(f"Ходы этого дебюта: <b>{names}</b>" + (f". {d.board.san(mvs[0])} {idea}." if idea else ""))

    def _finish(self) -> None:
        d = self.drill
        assert d is not None
        self.board.interactive = False
        self.btn_hint.setEnabled(False)
        color = "white" if d.color else "black"
        line = " ".join(m.uci() for m in d.board.move_stack)
        self.ctrl.training.save_opening_run(self.group, color, line, d.played, d.errors, d.stats)
        head = colored("Линия пройдена", theme.GOOD if not d.errors else theme.WARN)
        self.feedback.setText(
            f"{self.feedback.text()}<p>{head}: {d.played} ваших ходов, ошибок и подсказок — {d.errors}.</p>"
            "<p>База здесь заканчивается. Нажмите «Заново» — соперник выберет другой вариант.</p>"
        )
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == self.group:
                runs = sum(r["runs"] for r in self.ctrl.training.opening_runs() if r["grp"] == self.group)
                it.setText(f"{it.text().split(' · ')[0]} · пройдено {runs}")


# ====================================================================== слабые стороны
class ProfileTab(QWidget):
    def __init__(self, ctrl: AppController, train_theme, train_opening) -> None:  # noqa: ANN001
        super().__init__()
        self.ctrl = ctrl
        self.train_theme, self.train_opening = train_theme, train_opening
        self._inner = QVBoxLayout()
        box = QWidget()
        box.setLayout(self._inner)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scrolled(box))
        self.weaknesses: list[Weakness] = []

    def refresh(self) -> None:
        while self._inner.count():
            w = self._inner.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        p = load_profile(self.ctrl.db, default_book())
        self.weaknesses = p.weaknesses
        if not p.enough:
            self._inner.addWidget(
                label(f"Разобрано партий: {p.games}. Для выводов нужно хотя бы {MIN_GAMES}: по одной-двум партиям слабые стороны не определить.")
            )
        elif not p.weaknesses:
            self._inner.addWidget(label(f"По {p.games} партиям повторяющихся ошибок не видно."))
        else:
            self._inner.addWidget(
                label(f"По {p.games} разобранным партиям. Число справа — сколько шансов на победу вы в среднем теряете из-за этого за партию.", dim=True)
            )
        themes = self.ctrl.training.themes()
        for w in p.weaknesses[:8]:
            self._inner.addWidget(self._card(w, themes))
        if p.strengths:
            g = QGroupBox("Сильные стороны")
            lay = QVBoxLayout(g)
            for s in p.strengths[:5]:
                lay.addWidget(label(f"{colored('✓', theme.GOOD)} {s}"))
            self._inner.addWidget(g)
        if p.openings:
            g = QGroupBox("Ваши дебюты")
            grid = QGridLayout(g)
            for c, t in enumerate(("Дебют", "Цвет", "Партий", "Очки", "Точность", "")):
                grid.addWidget(label(t, dim=True), 0, c)
            grid.setColumnStretch(0, 1)
            for i, r in enumerate(p.openings[:10], 1):
                score = f"{r.score:g} из {r.finished}" if r.finished else "—"
                cells = (r.ru, "белые" if r.color == "white" else "чёрные", str(r.games), score, f"{sum(r.accuracy) / len(r.accuracy):.0f}%")
                for c, t in enumerate(cells):
                    grid.addWidget(label(t), i, c)
                if self._has_group(r.name):
                    b = QPushButton("Тренировать")
                    b.clicked.connect(lambda _=False, n=r.name, col=r.color: self.train_opening(n, col))
                    grid.addWidget(b, i, 5)
            self._inner.addWidget(g)
        self._inner.addStretch(1)

    @staticmethod
    def _has_group(name: str) -> bool:
        return any(g == name for g, _ in default_book().groups)

    def _card(self, w: Weakness, themes: dict[str, int]) -> QWidget:
        g = QGroupBox(w.group.capitalize())
        lay = QHBoxLayout(g)
        text = label(f"<b style='font-size:12pt'>{w.title}</b><br><span style='color:{theme.TEXT_DIM}'>{w.detail}</span><br>{w.advice}")
        lay.addWidget(text, 1)
        value = label(f"<span style='font-size:16pt; font-weight:600'>−{w.lost:.0f}%</span>")
        value.setWordWrap(False)
        lay.addWidget(value)
        if w.theme in themes:
            b = QPushButton(f"Решать задачи ({themes[w.theme]})")
            b.clicked.connect(lambda _=False, t=w.theme: self.train_theme(t))
            lay.addWidget(b)
        elif w.opening and self._has_group(w.opening):
            b = QPushButton("Тренировать дебют")
            b.clicked.connect(lambda _=False, o=w.opening, c=w.key.rsplit("/", 1)[-1]: self.train_opening(o, c))
            lay.addWidget(b)
        return g


# ====================================================================== прогресс
class ProgressTab(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        self.tiles = {
            k: StatTile(t)
            for k, t in (("due", "К повторению"), ("solved", "Решено верно"), ("mastered", "Выучено задач"), ("streak", "Дней подряд"))
        }
        self.tiles["mastered"].setToolTip(f"Задачи, до следующего повторения которых не меньше {MASTERED_DAYS:.0f} дней")
        tiles = QHBoxLayout()
        for t in self.tiles.values():
            tiles.addWidget(t)
        self.weeks, self.themes, self.openings = TrendChart(), BarChart(), label()
        self.themes.label_width = 210
        self.games = label()
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.addLayout(tiles)
        for title, w in (
            ("Доля верных решений по неделям, %", self.weeks),
            ("Верных решений по темам", self.themes),
            ("Игра: последние партии против предыдущих", self.games),
            ("Тренировки дебютов", self.openings),
        ):
            g = QGroupBox(title)
            box = QVBoxLayout(g)
            box.addWidget(w)
            lay.addWidget(g)
        lay.addStretch(1)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(scrolled(inner))

    def refresh(self) -> None:
        p = self.ctrl.training.progress()
        self.tiles["due"].set_value(str(p["due"]))
        self.tiles["solved"].set_value(f"{p['correct']} из {p['attempts']}")
        self.tiles["mastered"].set_value(f"{p['mastered']} из {p['total']}")
        self.tiles["streak"].set_value(str(p["streak"]))
        self.weeks.set_points([(f"Неделя с {d:%d.%m} · решений: {n}", 100 * ok / n) for d, n, ok in p["weeks"] if n])
        rows = sorted(p["themes"].items(), key=lambda kv: -kv[1][1])[:8]
        self.themes.set_items([(f"{THEME_RU.get(t, t)} ({n})", 100 * ok / n) for t, (ok, n) in rows])
        prof = load_profile(self.ctrl.db)
        if prof.trend:
            lines = [f"{t}: {old:.1f} → <b>{new:.1f}</b>" for t, old, new in prof.trend]
            self.games.setText(f"Сравниваются {prof.trend_games} последних партий и {prof.trend_games} перед ними.<br>" + "<br>".join(lines))
        else:
            self.games.setText(f"Разобрано партий: {prof.games}. Для сравнения нужно хотя бы {2 * MIN_GAMES}.")
        runs = self.ctrl.training.opening_runs()
        self.openings.setText(
            "<br>".join(
                f"{name_ru(r['grp'])} ({'белыми' if r['color'] == 'white' else 'чёрными'}): пройдено {r['runs']}, "
                f"разных линий {r['lines']}, ошибок {r['errors']} на {r['moves']} ходов"
                for r in runs[:10]
            )
            or "Пока не было."
        )


class TrainerPage(QWidget):
    def __init__(self, ctrl: AppController) -> None:
        super().__init__()
        self.ctrl = ctrl
        title = QLabel("Тренажёр")
        title.setObjectName("Title")
        self.puzzles = PuzzleTab(ctrl)
        self.openings = OpeningTab(ctrl)
        self.profile = ProfileTab(ctrl, self.train_theme, self.train_opening)
        self.progress = ProgressTab(ctrl)
        self.stack = QStackedWidget()
        self.tabs = QButtonGroup(self)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addSpacing(20)
        for i, (name, w) in enumerate(
            (("Задачи", self.puzzles), ("Дебюты", self.openings), ("Слабые стороны", self.profile), ("Прогресс", self.progress))
        ):
            self.stack.addWidget(w)
            b = QPushButton(name)
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, idx=i: self.go(idx))
            self.tabs.addButton(b, i)
            top.addWidget(b)
        top.addStretch(1)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.addLayout(top)
        root.addWidget(self.stack, 1)
        self.go(0)

    def go(self, idx: int) -> None:
        self.tabs.button(idx).setChecked(True)
        w = self.stack.widget(idx)
        if w is self.profile or w is self.progress:
            w.refresh()
        elif w is self.puzzles:
            w.refresh_themes()
        self.stack.setCurrentIndex(idx)

    def showEvent(self, e) -> None:  # noqa: ANN001, N802
        super().showEvent(e)
        self.go(self.stack.currentIndex())

    def train_theme(self, key: str) -> None:
        self.go(0)
        self.puzzles.choose_theme(key)

    def train_opening(self, name: str, color: str) -> None:
        self.go(1)
        self.openings.choose(name, color)

