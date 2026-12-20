"""Позиционные признаки (пешечная структура, безопасность короля, активность).

Используются для формулировки плана игры. Все признаки вычисляются детерминированно
по позиции — LLM получает их как факты и не может «придумать» структуру.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

FILES = "abcdefgh"


@dataclass
class SideFeatures:
    isolated: list[str] = field(default_factory=list)  # вертикали с изолированными пешками
    doubled: list[str] = field(default_factory=list)
    passed: list[str] = field(default_factory=list)  # поля проходных пешек
    king_shield: int = 0  # пешки прикрытия перед королём
    king_attackers: int = 0  # фигуры соперника, атакующие зону короля
    undeveloped: int = 0  # лёгкие фигуры на исходных полях
    castled: bool = False
    mobility: int = 0
    open_files_for_rooks: list[str] = field(default_factory=list)
    bishop_pair: bool = False


def _pawn_files(board: chess.Board, color: chess.Color) -> dict[int, list[chess.Square]]:
    files: dict[int, list[chess.Square]] = {}
    for sq in board.pieces(chess.PAWN, color):
        files.setdefault(chess.square_file(sq), []).append(sq)
    return files


def _is_passed(board: chess.Board, sq: chess.Square, color: chess.Color) -> bool:
    f, r = chess.square_file(sq), chess.square_rank(sq)
    for ef in (f - 1, f, f + 1):
        if not 0 <= ef <= 7:
            continue
        for esq in board.pieces(chess.PAWN, not color):
            if chess.square_file(esq) != ef:
                continue
            er = chess.square_rank(esq)
            if (color == chess.WHITE and er > r) or (color == chess.BLACK and er < r):
                return False
    return True


def side_features(board: chess.Board, color: chess.Color) -> SideFeatures:
    sf = SideFeatures()
    files = _pawn_files(board, color)
    for f, sqs in files.items():
        if len(sqs) > 1:
            sf.doubled.append(FILES[f])
        if (f - 1) not in files and (f + 1) not in files:
            sf.isolated.append(FILES[f])
        for sq in sqs:
            if _is_passed(board, sq, color):
                sf.passed.append(chess.square_name(sq))

    king = board.king(color)
    if king is not None:
        kf, kr = chess.square_file(king), chess.square_rank(king)
        sf.castled = kf in (0, 1, 2, 6, 7) and kr == (0 if color == chess.WHITE else 7)
        direction = 1 if color == chess.WHITE else -1
        for df in (-1, 0, 1):
            for dr in (1, 2):
                f, r = kf + df, kr + direction * dr
                if 0 <= f <= 7 and 0 <= r <= 7:
                    p = board.piece_at(chess.square(f, r))
                    if p and p.piece_type == chess.PAWN and p.color == color:
                        sf.king_shield += 1
        zone = chess.SquareSet(chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king])
        attackers: set[chess.Square] = set()
        for zsq in zone:
            attackers |= set(board.attackers(not color, zsq))
        sf.king_attackers = len([a for a in attackers if board.piece_type_at(a) not in (chess.PAWN, chess.KING)])

    home = 0 if color == chess.WHITE else 7
    for pt in (chess.KNIGHT, chess.BISHOP):
        sf.undeveloped += sum(1 for sq in board.pieces(pt, color) if chess.square_rank(sq) == home)

    tmp = board.copy(stack=False)
    tmp.turn = color
    tmp.ep_square = None
    sf.mobility = tmp.legal_moves.count() if not (board.is_check() and board.turn != color) else 0

    own_pawn_files = set(files)
    for f in range(8):
        if f not in own_pawn_files:
            sf.open_files_for_rooks.append(FILES[f])
    sf.bishop_pair = len(board.pieces(chess.BISHOP, color)) >= 2
    return sf


def plan_hints(board: chess.Board, color: chess.Color) -> list[str]:
    """Стратегические подсказки, выведенные из признаков позиции (без конкретных ходов)."""
    me, them = side_features(board, color), side_features(board, not color)
    hints: list[str] = []
    if me.undeveloped >= 2 and board.fullmove_number <= 15:
        hints.append(f"Завершить развитие: {me.undeveloped} лёгк. фигуры ещё на исходных полях.")
    if not me.castled and board.fullmove_number <= 20 and board.has_castling_rights(color):
        hints.append("Обезопасить короля рокировкой.")
    if me.passed:
        hints.append(f"Продвигать проходные пешки ({', '.join(me.passed)}), поддерживая их фигурами.")
    if them.passed:
        hints.append(f"Блокировать проходные пешки соперника ({', '.join(them.passed)}).")
    if them.isolated:
        hints.append(f"Атаковать изолированные пешки соперника по вертикалям {', '.join(them.isolated)}.")
    if them.doubled:
        hints.append(f"Использовать сдвоенные пешки соперника ({', '.join(them.doubled)}).")
    if them.king_shield <= 1 and board.king(not color) is not None and len(board.pieces(chess.QUEEN, color)) > 0:
        hints.append("Король соперника плохо прикрыт пешками — играть на атаку короля.")
    if me.king_attackers >= 3:
        hints.append("Ваш король под давлением — сначала укрепить защиту.")
    has_rooks = bool(board.pieces(chess.ROOK, color))
    open_files = [f for f in me.open_files_for_rooks if f in them.open_files_for_rooks]
    if has_rooks and open_files:
        hints.append(f"Занять открытые вертикали ладьями ({', '.join(open_files)}).")
    if me.bishop_pair and not them.bishop_pair:
        hints.append("Сохранять двух слонов и открывать позицию.")
    if me.mobility + 8 < them.mobility:
        hints.append("Фигуры пассивны — улучшить позицию худшей фигуры.")
    return hints
