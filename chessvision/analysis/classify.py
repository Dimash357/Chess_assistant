"""Классификация качества ходов, точность, фазы партии."""

from __future__ import annotations

import math
from enum import Enum

import chess

from .see import PIECE_CP


class Quality(str, Enum):
    BRILLIANT = "brilliant"
    GREAT = "great"
    BEST = "best"
    EXCELLENT = "excellent"
    GOOD = "good"
    FORCED = "forced"
    INACCURACY = "inaccuracy"
    MISTAKE = "mistake"
    MISS = "miss"
    BLUNDER = "blunder"


QUALITY_RU = {
    Quality.BRILLIANT: "Блестящий ход",
    Quality.GREAT: "Отличный ход",
    Quality.BEST: "Лучший ход",
    Quality.EXCELLENT: "Превосходно",
    Quality.GOOD: "Хорошо",
    Quality.FORCED: "Единственный ход",
    Quality.INACCURACY: "Неточность",
    Quality.MISTAKE: "Ошибка",
    Quality.MISS: "Упущенная возможность",
    Quality.BLUNDER: "Зевок",
}

QUALITY_SYMBOL = {
    Quality.BRILLIANT: "!!",
    Quality.GREAT: "!",
    Quality.BEST: "★",
    Quality.EXCELLENT: "",
    Quality.GOOD: "",
    Quality.FORCED: "□",
    Quality.INACCURACY: "?!",
    Quality.MISTAKE: "?",
    Quality.MISS: "?",
    Quality.BLUNDER: "??",
}

QUALITY_COLOR = {
    Quality.BRILLIANT: "#26c2a3",
    Quality.GREAT: "#5c8bb0",
    Quality.BEST: "#81b64c",
    Quality.EXCELLENT: "#81b64c",
    Quality.GOOD: "#95b776",
    Quality.FORCED: "#97a1a8",
    Quality.INACCURACY: "#f7c045",
    Quality.MISTAKE: "#e58f2a",
    Quality.MISS: "#e06c4f",
    Quality.BLUNDER: "#ca3431",
}

ERROR_QUALITIES = (Quality.INACCURACY, Quality.MISTAKE, Quality.MISS, Quality.BLUNDER)


def classify_move(
    win_before: float,
    win_after: float,
    *,
    is_best: bool,
    legal_count: int,
    best_win_after: float | None = None,
) -> Quality:
    """Качество хода по потере вероятности выигрыша (все значения — с точки зрения ходившего).

    ``best_win_after`` — шансы после лучшего хода; если игрок упустил решающее
    преимущество (было ≥ 80%, стало < 65%) без грубой потери — это ``MISS``.
    """
    if legal_count == 1:
        return Quality.FORCED
    loss = max(0.0, win_before - win_after)
    if is_best or loss < 0.5:
        return Quality.BEST
    if loss < 2:
        return Quality.EXCELLENT
    if loss < 5:
        return Quality.GOOD
    reference = best_win_after if best_win_after is not None else win_before
    if loss < 20 and reference >= 80 and win_after < 65:
        return Quality.MISS
    if loss < 10:
        return Quality.INACCURACY
    if loss < 20:
        return Quality.MISTAKE
    return Quality.BLUNDER


def move_accuracy(win_before: float, win_after: float) -> float:
    """Точность хода 0..100 (формула Lichess)."""
    diff = max(0.0, win_before - win_after)
    acc = 103.1668 * math.exp(-0.04354 * diff) - 3.1669
    return max(0.0, min(100.0, acc + 1.0 if diff == 0 else acc))


def game_accuracy(accuracies: list[float]) -> float:
    """Итоговая точность: среднее арифметического и гармонического (штрафует грубые ошибки)."""
    if not accuracies:
        return 0.0
    arith = sum(accuracies) / len(accuracies)
    harm = len(accuracies) / sum(1.0 / max(a, 1.0) for a in accuracies)
    return round((arith + harm) / 2.0, 1)


def non_pawn_material(board: chess.Board) -> int:
    """Сумма нефигурного материала обеих сторон в «пешках» (N=B=3, R=5, Q=9; макс. 62)."""
    total = 0
    for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += (PIECE_CP[pt] // 100) * (len(board.pieces(pt, chess.WHITE)) + len(board.pieces(pt, chess.BLACK)))
    return total


def game_phase(board: chess.Board, previous: str | None = None) -> str:
    """opening | middlegame | endgame. Фаза не возвращается назад."""
    npm = non_pawn_material(board)
    if npm <= 26 or (npm <= 34 and not board.pieces(chess.QUEEN, chess.WHITE) and not board.pieces(chess.QUEEN, chess.BLACK)):
        return "endgame"
    if previous in ("middlegame", "endgame"):
        return "middlegame" if previous == "middlegame" else "endgame"
    undeveloped = 0
    for color, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):
        for pt in (chess.KNIGHT, chess.BISHOP):
            undeveloped += sum(1 for sq in board.pieces(pt, color) if chess.square_rank(sq) == rank)
    if board.fullmove_number <= 12 and npm >= 54 and undeveloped >= 2:
        return "opening"
    if board.fullmove_number <= 8 and npm >= 54:
        return "opening"
    return "middlegame"


PHASE_RU = {"opening": "Дебют", "middlegame": "Миттельшпиль", "endgame": "Эндшпиль"}
