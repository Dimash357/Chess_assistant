"""Перетаскивание мышью: фигура временно исчезает или висит над чужим полем.

Случаи взяты из журнала реальной партии (18:08:47 и 18:11:04, 19.12.2026), где трекер терял запись.
"""

import chess

from chessvision.core.tracker import GameTracker, TrackEvent


def sq(*names):
    return {chess.parse_square(n) for n in names}


def started(*sans, **kw):
    t = GameTracker(**kw)
    t.reset()
    for s in sans:
        t.push_move(t.board.parse_san(s))
    return t


def without(board, *names):
    p = board.piece_map()
    for n in names:
        del p[chess.parse_square(n)]
    return p


def test_dragged_piece_does_not_reset_the_game():
    t = started("e4", "e5")
    for _ in range(10):  # ферзь «в руке» несколько секунд
        assert t.update(without(t.board, "d1"), sq("e7", "e5")).event == TrackEvent.PENDING
    b = t.board.copy()
    b.push_san("Qh5")
    r = t.update(b.piece_map(), sq("d1", "h5"))
    assert r.san == ["Qh5"] and len(t.segments) == 1 and len(t.moves) == 3


def test_overlay_hiding_a_corner_does_not_reset_the_game():
    t = started("e4", "e5")
    for _ in range(10):
        assert t.update(without(t.board, "a8", "a7"), sq("e7", "e5")).event == TrackEvent.PENDING
    assert t.update(t.board.piece_map(), sq("e7", "e5")).event == TrackEvent.NONE
    assert len(t.segments) == 1


def test_hovering_over_a_legal_square_is_not_a_move_yet():
    """Конь b1 завис над a3; подсвечен ещё ход соперника — это не ход."""
    t = started("e4", "g6", "d4", "Bg7")
    hover = t.board.copy()
    hover.push_san("Na3")
    assert t.update(hover.piece_map(), sq("f8", "g7")).event == TrackEvent.PENDING
    real = t.board.copy()
    real.push_san("Nc3")
    r = t.update(real.piece_map(), sq("b1", "c3"))
    assert r.san == ["Nc3"] and len(t.segments) == 1


def test_wrongly_accepted_hover_is_replaced():
    """Подсветки нет, зависание принято за ход — следующий кадр исправляет запись."""
    t = started("e4", "g6", "d4", "Bg7", "Na3")
    real = chess.Board()
    for s in ("e4", "g6", "d4", "Bg7", "Nc3"):
        real.push_san(s)
    r = t.update(real.piece_map())
    assert r.event == TrackEvent.MOVE and t.board.fen() == real.fen()
    assert len(t.segments) == 1 and len(t.moves) == 5


def test_takeback_is_followed():
    t = started("e4", "e5", "Bc4", "Nc6")
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")
    r = t.update(b.piece_map())
    assert r.changed and t.board.fen() == b.fen() and len(t.segments) == 1 and len(t.moves) == 2


def test_new_game_joined_after_first_move():
    t = started("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", resync_after=1)
    b = chess.Board()
    b.push_san("e4")
    t.update(b.piece_map())
    assert t.board.fen() == b.fen() and t.moves == [chess.Move.from_uci("e2e4")]


def test_highlight_disagreement_is_accepted_eventually():
    t = started()
    b = chess.Board()
    b.push_san("e4")
    events = [t.update(b.piece_map(), sq("a1", "a2")).event for _ in range(3)]
    assert events == [TrackEvent.PENDING, TrackEvent.PENDING, TrackEvent.MOVE]
