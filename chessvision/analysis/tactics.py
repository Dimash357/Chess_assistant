"""Детектор тактических мотивов хода (вилки, связки, вскрытые атаки, угрозы мата…).

Мотивы определяются строго по позиции и правилам — без догадок, — поэтому их можно
безопасно передавать LLM в качестве фактов.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

from .see import PIECE_CP, PIECE_NAMES_RU, material_offered, see, unavoidable_loss


@dataclass(frozen=True)
class Motif:
    kind: str  # mate, check, double_check, fork, pin, discovered, mate_threat, wins_material, sacrifice, promotion, hanging
    text: str
    squares: tuple[chess.Square, ...] = field(default_factory=tuple)
    value: int = 0


KIND_RU = {
    "mate": "мат",
    "check": "шах",
    "double_check": "двойной шах",
    "fork": "вилка",
    "pin": "связка",
    "discovered": "вскрытое нападение",
    "mate_threat": "угроза мата",
    "wins_material": "выигрыш материала",
    "sacrifice": "жертва",
    "promotion": "превращение",
    "hanging": "незащищённая фигура",
    "skewer": "сквозной удар",
}


def _name(board: chess.Board, sq: chess.Square) -> str:
    p = board.piece_at(sq)
    return PIECE_NAMES_RU[p.piece_type] if p else "?"


def _is_attack_worthy(board: chess.Board, attacker_sq: chess.Square, target_sq: chess.Square) -> bool:
    """Нападение «настоящее»: цель — король, более ценная фигура или незащищённая фигура."""
    attacker = board.piece_at(attacker_sq)
    target = board.piece_at(target_sq)
    if attacker is None or target is None:
        return False
    if target.piece_type == chess.KING:
        return True
    if PIECE_CP[target.piece_type] > PIECE_CP[attacker.piece_type]:
        return True
    return not board.is_attacked_by(target.color, target_sq)


def has_mate_in_one(board: chess.Board) -> chess.Move | None:
    for mv in board.legal_moves:
        board.push(mv)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return mv
    return None


def detect_motifs(board: chess.Board, move: chess.Move, *, with_sacrifice: bool = True) -> list[Motif]:
    """Мотивы хода ``move`` в позиции ``board`` (ход ещё не сделан)."""
    if move not in board.legal_moves:
        return []
    motifs: list[Motif] = []
    mover = board.turn
    them = not mover
    san = board.san(move)
    gain = see(board, move)

    after = board.copy(stack=False)
    after.push(move)

    if after.is_checkmate():
        return [Motif("mate", f"{san} — мат", (move.to_square,))]

    if move.promotion:
        motifs.append(Motif("promotion", f"{san} — превращение пешки", (move.to_square,)))

    checkers = after.checkers()
    if checkers:
        if len(checkers) > 1:
            motifs.append(Motif("double_check", f"{san} — двойной шах", tuple(checkers)))
        elif move.to_square not in checkers:
            sq = next(iter(checkers))
            motifs.append(Motif("discovered", f"{san} — вскрытый шах ({_name(after, sq)})", (sq,)))
        else:
            motifs.append(Motif("check", f"{san} — шах", (move.to_square,)))

    if gain > 0 and board.is_capture(move):
        motifs.append(Motif("wins_material", f"{san} выигрывает материал (+{gain / 100:.0f})", (move.to_square,), gain))

    # Вилка: ходившая фигура нападает на ≥2 «достойные» цели
    targets = [
        sq
        for sq in after.attacks(move.to_square)
        if (p := after.piece_at(sq)) is not None and p.color == them and _is_attack_worthy(after, move.to_square, sq)
    ]
    if len(targets) >= 2 and not (after.is_attacked_by(them, move.to_square) and see(board, move) < 0 and not checkers):
        names = ", ".join(_name(after, sq) for sq in targets)
        motifs.append(Motif("fork", f"{san} — вилка ({names})", tuple(targets)))

    # Вскрытое нападение: другая дальнобойная фигура атакует через освободившееся поле
    if not any(m.kind == "discovered" for m in motifs):
        for sq in after.pieces(chess.BISHOP, mover) | after.pieces(chess.ROOK, mover) | after.pieces(chess.QUEEN, mover):
            if sq == move.to_square:
                continue
            new = after.attacks(sq) & ~board.attacks(sq)
            for t in chess.SquareSet(new):
                tp = after.piece_at(t)
                if tp and tp.color == them and tp.piece_type != chess.PAWN and _is_attack_worthy(after, sq, t):
                    if chess.BB_SQUARES[move.from_square] & chess.between(sq, t):
                        motifs.append(Motif("discovered", f"{san} — вскрытое нападение на {_name(after, t)}", (sq, t)))
                        break

    # Связка: фигура соперника связана с королём после хода (и не была связана до)
    for sq in chess.SquareSet(after.occupied_co[them]):
        p = after.piece_at(sq)
        if p is None or p.piece_type == chess.KING:
            continue
        if after.is_pinned(them, sq) and not board.is_pinned(them, sq):
            motifs.append(Motif("pin", f"{san} — связка ({_name(after, sq)} не может отойти от короля)", (sq,)))
            break

    # Угроза мата: если бы соперник пропустил ход, был бы мат в 1
    if not after.is_check():
        nb = after.copy(stack=False)
        nb.push(chess.Move.null())
        mate_move = has_mate_in_one(nb)
        if mate_move is not None:
            motifs.append(Motif("mate_threat", f"{san} — угроза мата ({nb.san(mate_move)})", (mate_move.to_square,)))

    if with_sacrifice:
        offered = material_offered(board, move)
        if offered >= 200:
            inevitable = unavoidable_loss(board)
            net = offered - inevitable
            if net >= 200:
                motifs.append(Motif("sacrifice", f"{san} — жертва материала (≈{net / 100:.0f})", (move.to_square,), net))
    return motifs


def hanging_pieces(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """Фигуры стороны ``color``, которые соперник может выгодно взять."""
    out: list[chess.Square] = []
    if board.turn == color and board.is_check():
        return out  # позиция «с передачей хода» была бы некорректной
    tmp = board.copy(stack=False)
    tmp.turn = not color
    tmp.ep_square = None
    for mv in tmp.generate_legal_captures():
        target = tmp.piece_at(mv.to_square)
        if target is None or target.piece_type == chess.KING:
            continue
        if see(tmp, mv) > 0 and mv.to_square not in out:
            out.append(mv.to_square)
    return out


def summarize(motifs: list[Motif]) -> str:
    return "; ".join(m.text for m in motifs)
