"""Разбор завершённой партии на основе Stockfish.

Каждая позиция партии анализируется движком (MultiPV=2), для каждого хода
вычисляются: оценки до/после, лучший ход и его вариант, потеря шансов, качество,
тактические мотивы сыгранного и лучшего ходов, блестящие ходы, фаза партии.
Результат — набор проверенных фактов, на которых строятся текстовый отчёт и LLM-разбор.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import chess
import chess.engine

from ..engine.service import analyse_sync, open_engine
from ..engine.types import EngineLine, PositionAnalysis
from .brilliant import evaluate_brilliancy
from .classify import ERROR_QUALITIES, Quality, classify_move, game_accuracy, game_phase, move_accuracy
from .tactics import detect_motifs

log = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int], None]


@dataclass
class MoveReview:
    ply: int  # 0-based индекс полухода
    move_number: int
    color: str  # "white" | "black"
    uci: str
    san: str
    fen_before: str
    phase: str
    eval_before: str  # текст оценки (с точки зрения белых)
    eval_after: str
    cp_before: int  # белые POV
    cp_after: int
    win_before: float  # POV ходившего
    win_after: float
    win_loss: float
    accuracy: float
    quality: str
    best_uci: str
    best_san: str
    best_pv_san: list[str]
    best_eval: str
    second_san: str = ""
    motifs: list[str] = field(default_factory=list)
    motif_kinds: list[str] = field(default_factory=list)
    best_motifs: list[str] = field(default_factory=list)
    best_motif_kinds: list[str] = field(default_factory=list)
    brilliancy: list[str] = field(default_factory=list)
    reply_pv_san: list[str] = field(default_factory=list)  # что ответил бы соперник (вариант после хода)

    @property
    def is_white(self) -> bool:
        return self.color == "white"

    @property
    def label(self) -> str:
        return f"{self.move_number}{'.' if self.is_white else '...'} {self.san}"


@dataclass
class SideSummary:
    accuracy: float = 0.0
    acpl: float = 0.0
    counts: dict[str, int] = field(default_factory=dict)
    phase_accuracy: dict[str, float] = field(default_factory=dict)
    phase_errors: dict[str, int] = field(default_factory=dict)


@dataclass
class GameReview:
    start_fen: str
    moves: list[MoveReview]
    white: SideSummary
    black: SideSummary
    result: str = "*"
    depth_info: str = ""

    def side(self, color: chess.Color) -> SideSummary:
        return self.white if color == chess.WHITE else self.black

    def moves_of(self, color: chess.Color) -> list[MoveReview]:
        name = "white" if color == chess.WHITE else "black"
        return [m for m in self.moves if m.color == name]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GameReview":
        return cls(
            start_fen=d["start_fen"],
            moves=[MoveReview(**m) for m in d["moves"]],
            white=SideSummary(**d["white"]),
            black=SideSummary(**d["black"]),
            result=d.get("result", "*"),
            depth_info=d.get("depth_info", ""),
        )


class ReviewCancelled(Exception):
    pass


def _mate_in(line: EngineLine | None, mover: chess.Color) -> int | None:
    """Длина форсированного мата за ``mover`` в линии MultiPV (None — мата нет)."""
    if line is None:
        return None
    mate = line.score.pov(mover).mate()
    return mate if mate is not None and mate > 0 else None


class GameReviewer:
    def __init__(
        self,
        engine_path: str,
        time_per_move: float = 0.35,
        depth: int = 16,
        threads: int = 2,
        hash_mb: int = 128,
    ) -> None:
        self.engine_path = engine_path
        self.limit = chess.engine.Limit(time=time_per_move, depth=depth)
        self.threads = threads
        self.hash_mb = hash_mb
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def analyse_positions(
        self, start_fen: str, moves: Sequence[chess.Move], progress: ProgressCallback | None = None
    ) -> list[PositionAnalysis]:
        board = chess.Board(start_fen)
        boards = [board.copy(stack=False)]
        for mv in moves:
            board.push(mv)
            boards.append(board.copy(stack=False))
        out: list[PositionAnalysis] = []
        engine = open_engine(self.engine_path, self.threads, self.hash_mb)
        try:
            for i, b in enumerate(boards):
                if self.cancel_event.is_set():
                    raise ReviewCancelled()
                out.append(analyse_sync(engine, b, self.limit, multipv=2))
                if progress:
                    progress(i + 1, len(boards))
        finally:
            engine.quit()
        return out

    def review(
        self,
        start_fen: str,
        moves: Sequence[chess.Move],
        progress: ProgressCallback | None = None,
        result: str = "*",
    ) -> GameReview:
        analyses = self.analyse_positions(start_fen, moves, progress)
        return build_review(start_fen, moves, analyses, result=result, depth_info=f"{self.limit.time}s/ход, глубина ≤ {self.limit.depth}")


def build_review(
    start_fen: str,
    moves: Sequence[chess.Move],
    analyses: Sequence[PositionAnalysis],
    result: str = "*",
    depth_info: str = "",
) -> GameReview:
    """Собирает разбор из уже посчитанных анализов позиций (len(analyses) == len(moves) + 1)."""
    if len(analyses) != len(moves) + 1:
        raise ValueError("Нужен анализ каждой позиции, включая финальную")
    board = chess.Board(start_fen)
    reviews: list[MoveReview] = []
    phase: str | None = None
    for i, mv in enumerate(moves):
        before, after = analyses[i], analyses[i + 1]
        mover = board.turn
        phase = game_phase(board, phase)
        san = board.san(mv)
        legal_count = board.legal_moves.count()

        win_before_white = before.white_win_percent()
        win_after_white = after.white_win_percent()
        win_before = win_before_white if mover == chess.WHITE else 100 - win_before_white
        win_after = win_after_white if mover == chess.WHITE else 100 - win_after_white

        best = before.best
        best_move = best.pv[0] if best and best.pv else None
        is_best = best_move == mv
        second = before.lines[1] if len(before.lines) > 1 else None
        best_win = best.win_percent(mover) if best else win_before
        second_win = second.win_percent(mover) if second else None
        if is_best:
            win_after = max(win_after, best_win - 0.5)  # шум между глубинами не считаем ошибкой
        win_loss = max(0.0, best_win - win_after) if best else max(0.0, win_before - win_after)

        quality = classify_move(best_win, win_after, is_best=is_best, legal_count=legal_count, best_win_after=best_win)
        motifs = detect_motifs(board, mv)
        best_motifs = detect_motifs(board, best_move) if best_move and not is_best else []

        brill_reasons: list[str] = []
        if quality in (Quality.BEST, Quality.EXCELLENT):
            pv_after = after.best.pv if after.best else ()
            rep = evaluate_brilliancy(
                board,
                mv,
                win_before=win_before,
                win_after=win_after,
                best_win=best_win,
                second_win=second_win,
                pv_after=pv_after,
                is_best=is_best,
                mate_in=_mate_in(best, mover),
                second_mate_in=_mate_in(second, mover),
            )
            if rep.brilliant:
                quality = Quality.BRILLIANT
            elif rep.great:
                quality = Quality.GREAT
            if rep.brilliant or rep.great:
                brill_reasons = rep.reasons

        reply_pv = after.best.san_pv(chess.Board(after.fen), 6) if after.best else []
        reviews.append(
            MoveReview(
                ply=i,
                move_number=board.fullmove_number,
                color="white" if mover == chess.WHITE else "black",
                uci=mv.uci(),
                san=san,
                fen_before=board.fen(),
                phase=phase,
                eval_before=before.eval_text(),
                eval_after=after.eval_text(),
                cp_before=before.white_cp(),
                cp_after=after.white_cp(),
                win_before=round(win_before, 1),
                win_after=round(win_after, 1),
                win_loss=round(win_loss, 1),
                accuracy=round(move_accuracy(best_win, win_after), 1),
                quality=quality.value,
                best_uci=best_move.uci() if best_move else "",
                best_san=board.san(best_move) if best_move else "",
                best_pv_san=best.san_pv(board, 8) if best else [],
                best_eval=best.white_text() if best else "",
                second_san=board.san(second.pv[0]) if second and second.pv else "",
                motifs=[m.text for m in motifs],
                motif_kinds=[m.kind for m in motifs],
                best_motifs=[m.text for m in best_motifs],
                best_motif_kinds=[m.kind for m in best_motifs],
                brilliancy=brill_reasons,
                reply_pv_san=reply_pv,
            )
        )
        board.push(mv)

    return GameReview(
        start_fen=start_fen,
        moves=reviews,
        white=_summarize(reviews, "white"),
        black=_summarize(reviews, "black"),
        result=result,
        depth_info=depth_info,
    )


def _summarize(moves: list[MoveReview], color: str) -> SideSummary:
    mine = [m for m in moves if m.color == color]
    s = SideSummary()
    if not mine:
        return s
    s.accuracy = game_accuracy([m.accuracy for m in mine])
    sign = 1 if color == "white" else -1
    losses = []
    for m in mine:
        best_cp = sign * _clip(m.cp_before)
        after_cp = sign * _clip(m.cp_after)
        losses.append(max(0, best_cp - after_cp) if m.quality not in ("best", "brilliant", "great", "forced") else 0)
    s.acpl = round(sum(losses) / len(losses), 1)
    for q in Quality:
        s.counts[q.value] = sum(1 for m in mine if m.quality == q.value)
    for ph in ("opening", "middlegame", "endgame"):
        pm = [m for m in mine if m.phase == ph]
        if pm:
            s.phase_accuracy[ph] = game_accuracy([m.accuracy for m in pm])
            s.phase_errors[ph] = sum(1 for m in pm if Quality(m.quality) in ERROR_QUALITIES)
    return s


def _clip(cp: int) -> int:
    return max(-1000, min(1000, cp))
