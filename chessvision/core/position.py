"""Работа с расстановками фигур (то, что видит распознавание) и их перевод в FEN.

Расстановка (placement) — словарь ``square -> chess.Piece``. Это НЕ полная позиция:
очередь хода, права рокировки, поле взятия на проходе и счётчики ходов
из изображения не выводятся — их ведёт :class:`chessvision.core.tracker.GameTracker`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import chess

Placement = dict[chess.Square, chess.Piece]

INITIAL_PLACEMENT: Placement = chess.Board().piece_map()


def placement_of(board: chess.Board) -> Placement:
    return board.piece_map()


def placement_to_board_fen(placement: Mapping[chess.Square, chess.Piece]) -> str:
    b = chess.BaseBoard.empty()
    b.set_piece_map(dict(placement))
    return b.board_fen()


def placement_from_board_fen(board_fen: str) -> Placement:
    return chess.BaseBoard(board_fen.split()[0]).piece_map()


def diff_squares(a: Mapping[chess.Square, chess.Piece], b: Mapping[chess.Square, chess.Piece]) -> set[chess.Square]:
    """Поля, на которых расстановки различаются."""
    keys = set(a) | set(b)
    return {sq for sq in keys if a.get(sq) != b.get(sq)}


def is_initial(placement: Mapping[chess.Square, chess.Piece]) -> bool:
    return dict(placement) == INITIAL_PLACEMENT


def is_plausible(placement: Mapping[chess.Square, chess.Piece]) -> tuple[bool, str]:
    """Быстрая проверка правдоподобия расстановки (защита от мусорного распознавания)."""
    kings = {chess.WHITE: 0, chess.BLACK: 0}
    pawns = {chess.WHITE: 0, chess.BLACK: 0}
    total = {chess.WHITE: 0, chess.BLACK: 0}
    for sq, p in placement.items():
        total[p.color] += 1
        if p.piece_type == chess.KING:
            kings[p.color] += 1
        elif p.piece_type == chess.PAWN:
            pawns[p.color] += 1
            if chess.square_rank(sq) in (0, 7):
                return False, "пешка на первой/последней горизонтали"
    if kings[chess.WHITE] != 1 or kings[chess.BLACK] != 1:
        return False, "должно быть ровно по одному королю"
    for color in (chess.WHITE, chess.BLACK):
        if pawns[color] > 8:
            return False, "больше 8 пешек"
        if total[color] > 16:
            return False, "больше 16 фигур одного цвета"
    return True, ""


def infer_castling_fen(
    placement: Mapping[chess.Square, chess.Piece], previous: chess.Board | None = None
) -> str:
    """Консервативно выводит права рокировки.

    Право есть, только если король и ладья стоят на исходных полях И (если известна
    предыдущая позиция) это право не было утрачено раньше.
    """
    rights = ""
    specs = [
        ("K", chess.WHITE, chess.E1, chess.H1),
        ("Q", chess.WHITE, chess.E1, chess.A1),
        ("k", chess.BLACK, chess.E8, chess.H8),
        ("q", chess.BLACK, chess.E8, chess.A8),
    ]
    for symbol, color, king_sq, rook_sq in specs:
        if placement.get(king_sq) != chess.Piece(chess.KING, color):
            continue
        if placement.get(rook_sq) != chess.Piece(chess.ROOK, color):
            continue
        if previous is not None and not previous.castling_rights & chess.BB_SQUARES[rook_sq]:
            continue
        rights += symbol
    return rights or "-"


def mover_color_from_diff(
    before: Mapping[chess.Square, chess.Piece], after: Mapping[chess.Square, chess.Piece]
) -> chess.Color | None:
    """Определяет цвет стороны, сделавшей ход, по разнице двух расстановок.

    Цвет фигур, появившихся на новых полях, — это цвет ходившей стороны.
    """
    votes = {chess.WHITE: 0, chess.BLACK: 0}
    for sq in diff_squares(before, after):
        p = after.get(sq)
        if p is not None:
            votes[p.color] += 1
    if votes[chess.WHITE] == votes[chess.BLACK]:
        return None
    return chess.WHITE if votes[chess.WHITE] > votes[chess.BLACK] else chess.BLACK


def build_board(
    placement: Mapping[chess.Square, chess.Piece],
    turn: chess.Color,
    castling: str = "-",
    ep_square: chess.Square | None = None,
    fullmove: int = 1,
) -> chess.Board:
    ep = chess.square_name(ep_square) if ep_square is not None else "-"
    fen = f"{placement_to_board_fen(placement)} {'w' if turn else 'b'} {castling} {ep} 0 {fullmove}"
    board = chess.Board(fen)
    # python-chess проверяет корректность; некорректные права рокировки отбрасываем
    board.castling_rights = board.clean_castling_rights()
    return board


def infer_ep_square(
    before: Mapping[chess.Square, chess.Piece], after: Mapping[chess.Square, chess.Piece]
) -> chess.Square | None:
    """Если разница расстановок — двойной ход пешки, возвращает поле взятия на проходе."""
    changed = diff_squares(before, after)
    if len(changed) != 2:
        return None
    for color, from_rank, to_rank, ep_rank in ((chess.WHITE, 1, 3, 2), (chess.BLACK, 6, 4, 5)):
        pawn = chess.Piece(chess.PAWN, color)
        for sq in changed:
            if after.get(sq) == pawn and chess.square_rank(sq) == to_rank:
                file = chess.square_file(sq)
                origin = chess.square(file, from_rank)
                if origin in changed and before.get(origin) == pawn and origin not in after:
                    return chess.square(file, ep_rank)
    return None


def squares_iter(placement: Mapping[chess.Square, chess.Piece], color: chess.Color) -> Iterable[chess.Square]:
    return (sq for sq, p in placement.items() if p.color == color)
