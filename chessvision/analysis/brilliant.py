"""Собственный алгоритм определения потенциально блестящих ходов.

Ход считается блестящим (!!), если одновременно:

1. **Он корректен по Stockfish**: потеря вероятности выигрыша ≤ 2% (или это лучший ход),
   а позиция после хода не хуже практического равенства (≥ 45%; исключение —
   спасительная жертва из проигранной позиции, приводящая к ≥ 40%).
2. **Это настоящая жертва**: SEE-анализ показывает, что ход отдаёт ≥ 2 пешек материала
   (фигуру за пешку, качество и т.д.), за вычетом материала, который потерялся бы
   при любом ходе («неизбежные потери» не считаются жертвой).
3. **Комбинация не тривиальна**: оценивается глубина — сколько полуходов главного
   варианта нужно, чтобы материал вернулся или был поставлен мат, — и уникальность —
   разрыв в шансах между лучшим и вторым ходом (MultiPV).
4. **Ход не избыточен**: если позиция была подавляюще выигранной (> 95%) и второй
   ход тоже сохраняет > 95%, жертва не нужна — блестящей не считается.

Итоговый балл:  S = 0.45·min(жертва/500, 1.5) + 0.30·min(глубина/6, 1.5) + 0.25·min(разрыв/15, 1.5).
Блестящий — S ≥ 0.60. «Отличный» (!) — не жертва, но единственный ход (разрыв ≥ 15%)
в критической позиции.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import chess

from .see import material_balance, material_offered, unavoidable_loss

MIN_SACRIFICE_CP = 200
BRILLIANT_THRESHOLD = 0.60
GREAT_GAP = 15.0


@dataclass
class BrilliancyReport:
    move: chess.Move
    sacrifice_cp: int = 0
    depth_plies: int = 0
    gap: float = 0.0
    score: float = 0.0
    brilliant: bool = False
    great: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        if self.brilliant:
            return "!!"
        if self.great:
            return "!"
        return ""


def combination_depth(board: chess.Board, move: chess.Move, pv_after: Sequence[chess.Move]) -> int:
    """Число полуходов, за которое жертвующий восстанавливает материал (или ставит мат).

    Если материал не возвращается в пределах варианта, компенсация позиционная —
    возвращается длина проверенного варианта (глубокая жертва).
    """
    mover = board.turn
    start = material_balance(board, mover)
    b = board.copy(stack=False)
    b.push(move)
    plies = 1
    dipped = material_balance(b, mover) < start
    for mv in pv_after:
        if mv not in b.legal_moves:
            break
        b.push(mv)
        plies += 1
        bal = material_balance(b, mover)
        if bal < start:
            dipped = True
        if b.is_checkmate() or (dipped and bal >= start):
            return plies
    return plies


def evaluate_brilliancy(
    board: chess.Board,
    move: chess.Move,
    *,
    win_before: float,
    win_after: float,
    best_win: float,
    second_win: float | None,
    pv_after: Sequence[chess.Move] = (),
    is_best: bool = False,
    mate_in: int | None = None,
    second_mate_in: int | None = None,
) -> BrilliancyReport:
    """Все вероятности — с точки зрения ходившей стороны (0..100).

    ``best_win`` — шансы после лучшего хода движка, ``second_win`` — после второго
    (если MultiPV ≥ 2 и ход не единственный). ``mate_in`` / ``second_mate_in`` — длина
    форсированного мата после лучшего/второго хода (по Stockfish); жертва, ведущая
    к более быстрому мату, не считается избыточной.
    """
    rep = BrilliancyReport(move=move)
    loss = max(0.0, best_win - win_after)
    sound = is_best or loss <= 2.0
    if not sound:
        rep.reasons.append(f"ход не лучший (−{loss:.1f}% шансов)")
        return rep

    rep.gap = max(0.0, best_win - second_win) if second_win is not None else 0.0

    offered = material_offered(board, move)
    if offered >= MIN_SACRIFICE_CP:
        offered -= unavoidable_loss(board)
    rep.sacrifice_cp = max(0, offered)

    saving_sac = win_before < 30 and win_after >= 40
    if win_after < 45 and not saving_sac:
        rep.reasons.append("позиция после хода не лучше равной")
        return rep

    redundant = (
        win_before > 95
        and second_win is not None
        and second_win > 95
        and not (mate_in is not None and (second_mate_in is None or mate_in < second_mate_in))
    )

    if rep.sacrifice_cp >= MIN_SACRIFICE_CP and not redundant:
        rep.depth_plies = combination_depth(board, move, pv_after)
        rep.score = (
            0.45 * min(rep.sacrifice_cp / 500.0, 1.5)
            + 0.30 * min(rep.depth_plies / 6.0, 1.5)
            + 0.25 * min(rep.gap / 15.0, 1.5)
        )
        rep.brilliant = rep.score >= BRILLIANT_THRESHOLD
        rep.reasons.append(f"жертва ≈{rep.sacrifice_cp / 100:.0f} пеш.")
        rep.reasons.append(f"глубина комбинации {rep.depth_plies} полуход.")
        if rep.gap:
            rep.reasons.append(f"разрыв со вторым ходом {rep.gap:.0f}%")
    elif redundant and rep.sacrifice_cp >= MIN_SACRIFICE_CP:
        rep.reasons.append("жертва не нужна: позиция и так выиграна")

    if not rep.brilliant and rep.gap >= GREAT_GAP and is_best and 10 < win_before < 98:
        rep.great = True
        rep.reasons.append(f"единственный сильный ход (разрыв {rep.gap:.0f}%)")
    return rep
