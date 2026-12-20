"""Типы результатов анализа и математика оценок."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import chess
import chess.engine

MATE_CP = 10_000


def position_key(board: chess.Board) -> str:
    """Ключ кеша: позиция без счётчиков ходов (en passant — только если взятие легально)."""
    return " ".join(board.fen(en_passant="legal").split()[:4])


def score_to_cp(score: chess.engine.Score) -> int:
    """Оценка в сантипешках; мат кодируется большим числом (ближе мат — больше)."""
    return int(score.score(mate_score=MATE_CP))


def win_percent(cp: float) -> float:
    """Вероятность выигрыша 0..100 (формула Lichess)."""
    cp = max(-1000.0, min(1000.0, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def format_score(score: chess.engine.Score) -> str:
    mate = score.mate()
    if mate is not None:
        return f"#{mate}" if mate > 0 else f"#-{abs(mate)}"
    cp = score.score()
    assert cp is not None
    return f"{cp / 100:+.2f}"


@dataclass(frozen=True)
class EngineLine:
    multipv: int
    score: chess.engine.PovScore
    pv: tuple[chess.Move, ...]
    depth: int

    def white_cp(self) -> int:
        return score_to_cp(self.score.white())

    def pov_cp(self, color: chess.Color) -> int:
        return score_to_cp(self.score.pov(color))

    def win_percent(self, color: chess.Color) -> float:
        s = self.score.pov(color)
        if s.mate() is not None:
            return 100.0 if s.mate() > 0 else 0.0  # type: ignore[operator]
        return win_percent(score_to_cp(s))

    def white_text(self) -> str:
        return format_score(self.score.white())

    def san_pv(self, board: chess.Board, max_moves: int = 12) -> list[str]:
        b = board.copy(stack=False)
        out: list[str] = []
        for mv in self.pv[:max_moves]:
            if mv not in b.legal_moves:
                break
            out.append(b.san(mv))
            b.push(mv)
        return out


@dataclass
class PositionAnalysis:
    fen: str
    key: str
    lines: list[EngineLine] = field(default_factory=list)
    depth: int = 0
    nodes: int = 0
    nps: int = 0
    time: float = 0.0
    final: bool = False
    from_cache: bool = False
    terminal: str = ""  # "checkmate" | "stalemate" | "draw" для завершённых позиций

    @property
    def best(self) -> EngineLine | None:
        return self.lines[0] if self.lines else None

    def white_cp(self) -> int:
        if self.terminal == "checkmate":
            board = chess.Board(self.fen)
            return -MATE_CP if board.turn == chess.WHITE else MATE_CP
        if self.terminal:
            return 0
        return self.best.white_cp() if self.best else 0

    def white_win_percent(self) -> float:
        if self.terminal == "checkmate":
            return 0.0 if chess.Board(self.fen).turn == chess.WHITE else 100.0
        if self.terminal:
            return 50.0
        return self.best.win_percent(chess.WHITE) if self.best else 50.0

    def eval_text(self) -> str:
        if self.terminal == "checkmate":
            return "Мат"
        if self.terminal:
            return "½-½"
        return self.best.white_text() if self.best else "—"
