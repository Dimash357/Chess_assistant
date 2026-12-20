"""Задачи из собственных ошибок игрока.

Кандидат — ход, на котором игрок потерял заметную часть шансов. Прежде чем стать задачей,
позиция заново и глубже проверяется Stockfish: ошибка должна подтвердиться, а верных ответов
должно быть не больше двух. Поэтому «задач», где годится почти любой ход, не получается.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import chess
import chess.engine

from ..analysis.classify import PHASE_RU
from ..analysis.review import GameReview, MoveReview
from ..analysis.tactics import KIND_RU, detect_motifs
from ..engine.service import analyse_sync, open_engine
from ..engine.types import EngineLine, PositionAnalysis
from .openings import OpeningBook

log = logging.getLogger(__name__)

MIN_LOSS = 10.0  # потеря шансов (в процентных пунктах), с которой ход годится в задачу
ACCEPT = 8.0  # ход слабее лучшего не больше чем на столько тоже верен: за спорную разницу не наказываем
MAX_ANSWERS = 2
MAX_STEPS = 3  # ходов игрока в одной задаче
MAX_PER_GAME = 8
THEMES = ("mate", "fork", "pin", "skewer", "discovered", "double_check", "wins_material", "mate_threat", "sacrifice", "promotion")
DEFENSE, QUIET = "defense", "quiet"
THEME_RU = {**KIND_RU, DEFENSE: "пропущенный ответ соперника", QUIET: "позиционный ход"}


@dataclass
class Step:
    """Один ход игрока: позиция, верные ответы, ответ соперника на лучший ход."""

    fen: str
    accept: list[str]
    best: str
    best_san: str
    reply: str = ""
    reply_san: str = ""


@dataclass
class Puzzle:
    fen: str
    color: str  # "white" | "black" — за кого решать
    played: str
    played_san: str
    steps: list[Step]
    themes: list[str]
    phase: str
    loss: float  # сколько шансов стоила ошибка
    explanation: list[str]
    move_number: int = 1
    opening: str = ""
    ply: int = 0
    game_id: int | None = None
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Puzzle":
        return cls(**{**d, "steps": [Step(**s) for s in d["steps"]]})

    @property
    def theme_text(self) -> str:
        return ", ".join(THEME_RU.get(t, t) for t in self.themes)

    @property
    def title(self) -> str:
        return f"{'Белые' if self.color == 'white' else 'Чёрные'} начинают · {PHASE_RU.get(self.phase, self.phase)}"


def candidates(review: GameReview, color: chess.Color, limit: int = MAX_PER_GAME) -> list[MoveReview]:
    """Самые дорогие ошибки игрока, по порядку партии."""
    errors = [m for m in review.moves_of(color) if m.win_loss >= MIN_LOSS and m.best_uci and m.best_uci != m.uci]
    errors.sort(key=lambda m: -m.win_loss)
    return sorted(errors[:limit], key=lambda m: m.ply)


Analyse = Callable[[chess.Board, int], PositionAnalysis]


def _good_moves(a: PositionAnalysis, color: chess.Color) -> list[EngineLine]:
    best = a.best
    return [ln for ln in a.lines if ln.pv and best and ln.win_percent(color) >= best.win_percent(color) - ACCEPT]


def _numbered(board: chess.Board, sans: list[str], limit: int = 6) -> str:
    out, number, white = [], board.fullmove_number, board.turn
    for i, s in enumerate(sans[:limit]):
        out.append(f"{number}. {s}" if white else (f"{number}… {s}" if i == 0 else s))
        number += not white
        white = not white
    return " ".join(out)


def build_puzzle(m: MoveReview, analyse: Analyse) -> Puzzle | None:
    """Проверяет ошибку глубже и собирает задачу. None — задача не получилась (причина в журнале)."""
    board = chess.Board(m.fen_before)
    color = board.turn
    played = chess.Move.from_uci(m.uci)
    a = analyse(board, MAX_ANSWERS + 2)
    if a.best is None or not a.best.pv:
        return None
    best_win = a.best.win_percent(color)
    after = board.copy()
    after.push(played)
    reply = analyse(after, 1)
    played_win = reply.white_win_percent() if color == chess.WHITE else 100 - reply.white_win_percent()
    loss = best_win - played_win
    if loss < MIN_LOSS:
        log.info("Ход %s не стал задачей: при глубокой проверке потеря всего %.0f%%", m.label, loss)
        return None
    good = _good_moves(a, color)
    if len(good) > MAX_ANSWERS or played in [ln.pv[0] for ln in good]:
        log.info("Ход %s не стал задачей: хороших ответов слишком много", m.label)
        return None

    steps = [Step(board.fen(), [ln.pv[0].uci() for ln in good], a.best.pv[0].uci(), board.san(a.best.pv[0]))]
    themes = _themes(board, a.best.pv[0])
    b = board.copy()
    b.push(a.best.pv[0])
    while len(steps) < MAX_STEPS and not b.is_game_over():
        # продолжаем, только пока у игрока единственный сильный ход: иначе решение уже показано
        answer = analyse(b, 1)
        if answer.best is None or not answer.best.pv:
            break
        mv = answer.best.pv[0]
        nxt = b.copy()
        nxt.push(mv)
        if nxt.is_game_over():
            break
        mine = analyse(nxt, 2)
        if mine.best is None or len(mine.lines) < 2 or mine.best.win_percent(color) < best_win - 10:
            break
        if mine.best.win_percent(color) - mine.lines[1].win_percent(color) < MIN_LOSS:
            break
        steps[-1].reply, steps[-1].reply_san = mv.uci(), b.san(mv)
        best = mine.best.pv[0]
        steps.append(Step(nxt.fen(), [best.uci()], best.uci(), nxt.san(best)))
        themes += [t for t in _themes(nxt, best) if t not in themes]
        b = nxt
        b.push(best)

    punished: list[Any] = []
    if reply.best and reply.best.pv:
        punished = [x for x in detect_motifs(after, reply.best.pv[0]) if x.kind in THEMES]
    if not themes:
        themes = [DEFENSE if punished else QUIET]

    return Puzzle(
        fen=board.fen(),
        color="white" if color else "black",
        played=m.uci,
        played_san=m.san,
        steps=steps,
        themes=themes[:4],
        phase=m.phase,
        loss=round(loss, 1),
        explanation=explain(board, played, a, reply, best_win, played_win, punished),
        move_number=m.move_number,
        ply=m.ply,
    )


def _themes(board: chess.Board, move: chess.Move) -> list[str]:
    kinds = {x.kind for x in detect_motifs(board, move)}
    return [t for t in THEMES if t in kinds]


def explain(
    board: chess.Board,
    played: chess.Move,
    a: PositionAnalysis,
    reply: PositionAnalysis,
    best_win: float,
    played_win: float,
    punished: list[Any],
) -> list[str]:
    """Объяснение решения. Каждое утверждение — из анализа Stockfish или правил."""
    assert a.best is not None
    best = a.best.pv[0]
    san = board.san(best)
    out = []
    motifs = [x.text for x in detect_motifs(board, best)]
    if motifs:
        out.append(f"{san} — сильнейший ход: {'; '.join(motifs)}.")
    elif punished:
        out.append(f"{san} — сильнейший ход: сам он не бьёт, зато не даёт сопернику провести удар, пропущенный в партии.")
    else:
        out.append(f"{san} — сильнейший ход: он лучше остальных сохраняет шансы, хотя прямого удара в нём нет.")
    out.append(f"Вариант Stockfish: {_numbered(board, a.best.san_pv(board, 6))} (оценка {a.best.white_text()}).")
    after = board.copy()
    after.push(played)
    mine = board.san(played)
    if after.is_stalemate():
        out.append(f"В партии было {mine} — пат, и победа упущена.")
    elif reply.best and reply.best.pv:
        why = f": {'; '.join(x.text for x in punished)}" if punished else ""
        out.append(f"В партии было {mine}. Соперник отвечает {after.san(reply.best.pv[0])}{why}.")
    out.append(f"Цена ошибки: шансы {best_win:.0f}% → {played_win:.0f}%.")
    others = [ln for ln in a.lines[1:] if ln.pv and ln.win_percent(board.turn) >= best_win - ACCEPT]
    if others:
        out.append(f"Почти так же хорош ход {board.san(others[0].pv[0])}.")
    return out


class PuzzleBuilder:
    """Собирает задачи по разобранной партии отдельным процессом движка."""

    def __init__(self, engine_path: str, threads: int = 2, hash_mb: int = 128, time_limit: float = 0.8, depth: int = 20) -> None:
        self.engine_path = engine_path
        self.threads, self.hash_mb = threads, hash_mb
        self.limit = chess.engine.Limit(time=time_limit, depth=depth)
        self.cancelled = threading.Event()

    def build(
        self, review: GameReview, color: chess.Color, game_id: int | None, book: OpeningBook | None = None
    ) -> list[Puzzle] | None:
        """Список задач; None — работа прервана, партию надо будет просмотреть снова."""
        found = candidates(review, color)
        if not found:
            return []
        opening = ""
        if book:
            info = book.classify([m.uci for m in review.moves], review.start_fen)
            opening = info.opening.family if info.opening else ""
        out: list[Puzzle] = []
        engine = open_engine(self.engine_path, self.threads, self.hash_mb)
        try:
            for m in found:
                if self.cancelled.is_set():
                    return None
                p = build_puzzle(m, lambda b, n: analyse_sync(engine, b, self.limit, n))
                if p:
                    p.game_id, p.opening = game_id, opening
                    out.append(p)
        finally:
            engine.quit()
        return out


# ====================================================================== решение
@dataclass
class Attempt:
    """Решение одной задачи: проверяет ходы, считает ошибки и подсказки."""

    puzzle: Puzzle
    step: int = 0
    errors: int = 0
    hints: int = 0
    revealed: bool = False
    solved: bool = False
    board: chess.Board = field(init=False)

    def __post_init__(self) -> None:
        self.board = chess.Board(self.puzzle.fen)

    @property
    def current(self) -> Step:
        return self.puzzle.steps[self.step]

    def is_right(self, move: chess.Move) -> bool:
        if move.uci() in self.current.accept:
            return True
        b = self.board.copy()
        b.push(move)
        return b.is_checkmate()  # любой мат — решение

    def play(self, move: chess.Move) -> chess.Move | None:
        """Верный ход: делает его и ответ соперника (возвращает его). Решено — ``solved``."""
        if self.solved or not self.is_right(move):
            raise ValueError("неверный ход")
        step = self.current
        self.board.push(move)
        if move.uci() != step.best or not step.reply:
            self.solved = True  # другой верный ход: сохранённое продолжение к нему не относится
            return None
        reply = chess.Move.from_uci(step.reply)
        self.board.push(reply)
        self.step += 1
        return reply

    def hint(self) -> tuple[str, chess.Square | None]:
        """Первая подсказка — тема, вторая — какой фигурой ходить."""
        self.hints += 1
        if self.hints == 1:
            return f"Тема: {self.puzzle.theme_text}", None
        sq = chess.Move.from_uci(self.current.best).from_square
        return f"Ходит фигура с поля {chess.square_name(sq)}", sq
