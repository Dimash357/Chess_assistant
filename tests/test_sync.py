import chess
import pytest

from chessvision.core.sync import infer_position, last_move_from_highlight
from chessvision.core.tracker import GameTracker, TrackEvent


def squares(*names):
    return {chess.parse_square(n) for n in names}


def test_turn_from_check_beats_everything():
    b = chess.Board("4k3/8/8/8/8/8/4r3/R3K3 w Q - 0 1")
    board, info = infer_position(b.piece_map(), squares("a3", "e2"))
    assert board.turn == chess.WHITE and info.turn_certain


def test_en_passant_from_highlight():
    b = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    board, info = infer_position(b.piece_map(), squares("d7", "d5"))
    assert board.turn == chess.WHITE and board.ep_square == chess.D6
    assert "d6" in info.summary(board)


@pytest.mark.parametrize("hl", [("e1", "g1"), ("e1", "h1")])
def test_castling_highlight(hl):
    b = chess.Board("r3k2r/8/8/8/8/8/8/R4RK1 b kq - 0 1")
    board, _ = infer_position(b.piece_map(), squares(*hl))
    assert board.turn == chess.BLACK and board.castling_xfen() == "kq"


def test_rook_just_returned_loses_right():
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
    board, _ = infer_position(b.piece_map(), squares("h3", "h1"))
    assert board.castling_xfen() == "Qkq"


def test_extra_selected_square_is_ignored():
    b = chess.Board()
    for san in ("e4", "e5", "Nf3"):
        b.push_san(san)
    # подсвечен ход белых g1f3, а чёрные уже выбрали коня b8
    assert last_move_from_highlight(b.piece_map(), squares("g1", "f3", "b8")) == (chess.G1, chess.F3)


def test_assumed_turn_is_fixed_by_first_move():
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3")
    t = GameTracker()
    b.push_san("Nf6")  # очередь белых, но подсветки нет: вначале предположим белых
    b.push_san("Bc4")
    assert t.update(b.piece_map()).event == TrackEvent.SYNC
    assert t.board.turn == chess.WHITE and not t.sync_info.turn_certain
    b.push_san("Bc5")
    r = t.update(b.piece_map())
    assert r.event == TrackEvent.MOVE and r.san == ["Bc5"]
    assert t.board.turn == chess.WHITE and t.sync_info.turn_certain
    assert t.segments[-1].start_fen.split()[1] == "b"


def test_switching_to_another_game_forgets_old_rights():
    t = GameTracker(resync_after=1)
    old = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 60")
    t.set_fen(old.fen())
    new = chess.Board()
    for san in ("d4", "d5", "c4", "e6", "Nc3", "Nf6"):
        new.push_san(san)
    r = t.update(new.piece_map(), squares("g8", "f6"))
    assert r.event == TrackEvent.RESYNC
    assert t.board.turn == chess.WHITE and t.board.castling_xfen() == "KQkq"


def test_correct_position_keeps_recorded_moves():
    t = GameTracker()
    t.reset()
    t.push_move(chess.Move.from_uci("e2e4"))
    fixed = t.board.copy(stack=False)
    fixed.set_castling_fen("Qk")
    t.correct_position(fixed)
    assert len(t.segments) == 2 and len(t.segments[0].moves) == 1
    assert t.board.castling_xfen() == "Qk"


def test_joining_on_second_ply_restores_game_from_start():
    b = chess.Board()
    b.push_san("e4")
    b.push_san("c5")
    t = GameTracker()
    r = t.update(b.piece_map(), squares("c7", "c5"))
    assert r.event == TrackEvent.MOVE and r.san == ["e4", "c5"]
    assert t.board.fen() == b.fen() and t.sync_info is None
