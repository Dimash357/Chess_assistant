"""Подключение к партии с середины: что из FEN видно на доске, а что приходится предполагать.

Картинка содержит только расстановку. Остальные поля FEN восстанавливаются так:

* очередь хода — шах (ходить обязан тот, чей король под боем), затем подсветка
  последнего хода; иначе — предположение, которое трекер сам исправит по первому ходу;
* взятие на проходе — если подсвечен двойной ход пешки;
* рокировка — король и ладья на исходных полях (могли ходить и вернуться — не видно);
* номер хода и счётчик 50 ходов по картинке узнать нельзя.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import chess

from .position import build_board, infer_castling_fen


@dataclass
class SyncInfo:
    """Откуда взялись данные FEN после синхронизации."""

    turn_source: str = "предположение"
    turn_certain: bool = False
    last_move: tuple[chess.Square, chess.Square] | None = None
    castling_assumed: bool = False
    ep_source: str = ""
    notes: list[str] = field(default_factory=list)

    def summary(self, board: chess.Board) -> str:
        parts = [f"ход {'белых' if board.turn else 'чёрных'} ({self.turn_source})"]
        rights = board.castling_xfen()
        if rights == "-":
            parts.append("рокировка невозможна")
        else:
            parts.append(f"рокировка {rights}" + (" (предположение: король и ладья на местах)" if self.castling_assumed else ""))
        if board.ep_square is not None:
            parts.append(f"взятие на проходе {chess.square_name(board.ep_square)}" + (f" ({self.ep_source})" if self.ep_source else ""))
        return "; ".join(parts)


def _empty_path(placement: Mapping[chess.Square, chess.Piece], a: chess.Square, b: chess.Square) -> bool:
    return not any(sq in placement for sq in chess.SquareSet(chess.between(a, b)))


def last_move_from_highlight(
    placement: Mapping[chess.Square, chess.Piece], squares: set[chess.Square]
) -> tuple[chess.Square, chess.Square] | None:
    """Пара (откуда, куда) из подсвеченных полей, если она однозначна и возможна по правилам.

    Лишние подсвеченные поля (выбранная фигура, премув) не мешают, пока пара одна.
    """
    found: set[tuple[chess.Square, chess.Square]] = set()
    for color, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):  # рокировка: король e→g/c или e→поле ладьи
        e = chess.square(4, rank)
        for king_file, rook_file, corner in ((6, 5, 7), (2, 3, 0)):
            g, c = chess.square(king_file, rank), chess.square(corner, rank)
            if (
                e in squares
                and squares & {g, c}
                and e not in placement
                and placement.get(g) == chess.Piece(chess.KING, color)
                and placement.get(chess.square(rook_file, rank)) == chess.Piece(chess.ROOK, color)
            ):
                return e, g
    for src in squares:
        if src in placement:
            continue
        for dst in squares:
            piece = placement.get(dst)
            if piece is None or not _could_move(placement, src, dst, piece):
                continue
            found.add((src, dst))
    return found.pop() if len(found) == 1 else None


def _could_move(placement: Mapping[chess.Square, chess.Piece], src: int, dst: int, piece: chess.Piece) -> bool:
    df = chess.square_file(dst) - chess.square_file(src)
    dr = chess.square_rank(dst) - chess.square_rank(src)
    up = 1 if piece.color == chess.WHITE else -1
    promo_from, promo_to = (6, 7) if piece.color == chess.WHITE else (1, 0)

    def pawn() -> bool:
        if df == 0 and dr == 2 * up:
            return chess.square_rank(src) == (1 if piece.color else 6) and _empty_path(placement, src, dst)
        return dr == up and abs(df) <= 1

    kind = piece.piece_type
    if kind == chess.PAWN:
        return pawn()
    if kind != chess.KING and chess.square_rank(src) == promo_from and chess.square_rank(dst) == promo_to and pawn():
        return True  # превращение
    if kind == chess.KNIGHT:
        return sorted((abs(df), abs(dr))) == [1, 2]
    if kind == chess.KING:
        return max(abs(df), abs(dr)) == 1
    diagonal, straight = abs(df) == abs(dr), df == 0 or dr == 0
    allowed = {chess.BISHOP: diagonal, chess.ROOK: straight, chess.QUEEN: diagonal or straight}[kind]
    return allowed and _empty_path(placement, src, dst)


def infer_position(
    placement: Mapping[chess.Square, chess.Piece],
    highlighted: set[chess.Square] | None = None,
    previous: chess.Board | None = None,
    default_turn: chess.Color = chess.WHITE,
    default_source: str = "предположение, уточнится по первому ходу",
) -> tuple[chess.Board, SyncInfo]:
    """Строит полную позицию по расстановке. ValueError — если она невозможна."""
    info = SyncInfo(turn_source=default_source)
    base = chess.Board(None)
    base.set_piece_map(dict(placement))
    turn = default_turn
    move = last_move_from_highlight(placement, highlighted or set())
    if move is not None:
        info.last_move = move
        turn = not placement[move[1]].color
        info.turn_source, info.turn_certain = "по подсветке последнего хода", True
    in_check = [c for c in chess.COLORS if base.attackers_mask(not c, base.king(c))]  # type: ignore[arg-type]
    if len(in_check) == 2:
        raise ValueError("оба короля под шахом")
    if in_check:
        if info.turn_certain and turn != in_check[0]:
            info.last_move = move = None  # подсветка от другой позиции
        turn = in_check[0]
        info.turn_source, info.turn_certain = "король под шахом", True

    castling = infer_castling_fen(placement, previous)
    if move is not None:  # король или ладья только что пришли на исходное поле — права нет
        gone = {chess.E1: "KQ", chess.H1: "K", chess.A1: "Q", chess.E8: "kq", chess.H8: "k", chess.A8: "q"}.get(move[1], "")
        castling = "".join(ch for ch in castling if ch not in gone) or "-"
    info.castling_assumed = previous is None and castling != "-"

    ep = None
    if move is not None:
        src, dst = move
        if placement[dst].piece_type == chess.PAWN and abs(dst - src) == 16:
            ep = (src + dst) // 2
            info.ep_source = "по подсветке"
    board = build_board(placement, turn, castling, ep, previous.fullmove_number if previous is not None else 1)
    if not board.is_valid() and ep is not None:
        board.ep_square = None
    if not board.is_valid():
        raise ValueError("некорректная позиция")
    return board, info
