"""Материал и Static Exchange Evaluation (SEE) — основа детектора жертв."""

from __future__ import annotations

import chess

PIECE_CP: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 300,
    chess.BISHOP: 300,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20_000,
}

PIECE_NAMES_RU: dict[chess.PieceType, str] = {
    chess.PAWN: "пешка",
    chess.KNIGHT: "конь",
    chess.BISHOP: "слон",
    chess.ROOK: "ладья",
    chess.QUEEN: "ферзь",
    chess.KING: "король",
}


def material(board: chess.Board, color: chess.Color) -> int:
    return sum(
        PIECE_CP[pt] * len(board.pieces(pt, color))
        for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Материальный перевес стороны ``color`` в сантипешках."""
    return material(board, color) - material(board, not color)


def _captured_value(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return PIECE_CP[chess.PAWN]
    piece = board.piece_at(move.to_square)
    return PIECE_CP[piece.piece_type] if piece else 0


def _promotion_gain(move: chess.Move) -> int:
    return PIECE_CP[move.promotion] - PIECE_CP[chess.PAWN] if move.promotion else 0


def _recapture_gain(board: chess.Board, square: chess.Square, depth: int = 0) -> int:
    """Максимальный выигрыш стороны на ходу от размена на поле (может отказаться = 0)."""
    if depth > 32:
        return 0
    captures = list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[square]))
    if not captures:
        return 0

    def attacker_value(m: chess.Move) -> tuple[int, int]:
        p = board.piece_at(m.from_square)
        return (PIECE_CP[p.piece_type] if p else 0, 0 if m.promotion in (None, chess.QUEEN) else 1)

    move = min(captures, key=attacker_value)
    target = board.piece_at(square)
    if target is None:
        return 0
    gain = PIECE_CP[target.piece_type] + _promotion_gain(move)
    if target.piece_type == chess.KING:
        return gain
    board.push(move)
    try:
        value = gain - _recapture_gain(board, square, depth + 1)
    finally:
        board.pop()
    return max(0, value)


def see(board: chess.Board, move: chess.Move) -> int:
    """Чистый материальный итог хода ``move`` с учётом серии разменов на целевом поле.

    > 0 — ход выигрывает материал, < 0 — ход отдаёт материал (жертва/зевок).
    """
    gain = _captured_value(board, move) + _promotion_gain(move)
    b = board.copy(stack=False)
    b.push(move)
    return gain - _recapture_gain(b, move.to_square)


def best_capture_threat(board: chess.Board) -> tuple[int, chess.Move | None]:
    """Наибольший материальный выигрыш, доступный стороне на ходу одним взятием (по SEE)."""
    best, best_move = 0, None
    for mv in board.generate_legal_captures():
        if board.piece_at(mv.to_square) is not None and board.piece_at(mv.to_square).piece_type == chess.KING:  # type: ignore[union-attr]
            continue
        v = see(board, mv)
        if v > best:
            best, best_move = v, mv
    return best, best_move


def material_offered(board: chess.Board, move: chess.Move) -> int:
    """Сколько материала ход ``move`` предлагает сопернику (жертва), в сантипешках.

    Учитывает и невыгодное взятие (SEE < 0), и фигуры, оставленные под боем.
    """
    loss_on_square = max(0, -see(board, move))
    b = board.copy(stack=False)
    b.push(move)
    threat, _ = best_capture_threat(b) if not b.is_game_over() else (0, None)
    # «Отдаём» материал за вычетом того, что уже взяли этим ходом
    gained_now = _captured_value(board, move)
    return max(loss_on_square, threat - gained_now if threat > gained_now else 0, 0)


def unavoidable_loss(board: chess.Board, sample_limit: int = 64) -> int:
    """Минимум материала, который придётся отдать при любом ходе (уже висящие фигуры).

    Нужен, чтобы не считать «жертвой» неизбежную потерю.
    """
    best = None
    for i, mv in enumerate(board.legal_moves):
        if i >= sample_limit:
            break
        b = board.copy(stack=False)
        gained = _captured_value(board, mv) + _promotion_gain(mv)
        b.push(mv)
        if b.is_checkmate():
            return 0
        threat, _ = best_capture_threat(b)
        net = threat - gained
        best = net if best is None else min(best, net)
        if best <= 0:
            return 0
    return max(0, best or 0)
