import chess
import pytest

from chessvision.core.position import (
    build_board,
    infer_castling_fen,
    infer_ep_square,
    is_plausible,
    placement_from_board_fen,
)
from chessvision.core.tracker import GameTracker, TrackEvent


def play(tracker: GameTracker, board: chess.Board, *sans: str):
    results = []
    for san in sans:
        board.push_san(san)
        results.append(tracker.update(board.piece_map()))
    return results


def test_new_game_and_simple_moves():
    t = GameTracker()
    b = chess.Board()
    assert t.update(b.piece_map()).event == TrackEvent.NEW_GAME
    res = play(t, b, "e4", "e5", "Nf3", "Nc6")
    assert [r.event for r in res] == [TrackEvent.MOVE] * 4
    assert res[2].san == ["Nf3"]
    assert t.board.fen() == b.fen()


def test_unchanged_position_is_none():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    assert t.update(b.piece_map()).event == TrackEvent.NONE


def test_castling_en_passant_and_rights_are_tracked():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    play(t, b, "e4", "Nf6", "e5", "d5")
    assert t.board.ep_square == chess.D6  # белые могут взять на проходе
    play(t, b, "exd6", "e6", "Nf3", "Be7", "Bd3", "O-O")
    assert t.board.fen() == b.fen()
    play(t, b, "O-O")
    assert t.board.castling_rights == 0
    assert t.board.fen() == b.fen()


def test_promotion_prefers_observed_piece():
    fen = "8/P6k/8/8/8/8/7K/8 w - - 0 1"
    t = GameTracker()
    t.set_fen(fen)
    b = chess.Board(fen)
    b.push(chess.Move.from_uci("a7a8n"))  # недопревращение в коня
    r = t.update(b.piece_map())
    assert r.event == TrackEvent.MOVE and r.san == ["a8=N"]


def test_missed_frame_two_moves():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    b.push_san("e4")
    b.push_san("c5")
    r = t.update(b.piece_map())
    assert r.event == TrackEvent.MOVE
    assert r.san == ["e4", "c5"]


def test_noise_on_one_square_still_accepts_obvious_move():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    b.push_san("Nf3")
    noisy = b.piece_map()
    noisy[chess.A2] = chess.Piece(chess.BISHOP, chess.WHITE)  # ошибка распознавания
    r = t.update(noisy)
    assert r.event == TrackEvent.MOVE and r.san == ["Nf3"]


def test_implausible_is_ignored():
    t = GameTracker()
    t.update(chess.Board().piece_map())
    bad = chess.Board().piece_map()
    del bad[chess.E1]
    assert t.update(bad).event == TrackEvent.IGNORED


def test_resync_infers_turn_from_mover():
    t = GameTracker(resync_after=2)
    b = chess.Board()
    t.update(b.piece_map())
    # Позиция «перескочила» на 7 полуходов вперёд (например, окно было свёрнуто)
    for san in ("d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5"):
        b.push_san(san)
    p = b.piece_map()
    assert t.update(p).event == TrackEvent.PENDING
    r = t.update(p)
    assert r.event == TrackEvent.RESYNC
    assert t.board.turn == chess.BLACK
    assert t.board.board_fen() == b.board_fen()
    assert t.board.castling_rights == b.castling_rights


def test_several_missed_frames_recovered_as_moves():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    for san in ("e4", "e5", "Nf3", "Nc6"):
        b.push_san(san)
    r = t.update(b.piece_map())
    # порядок ходов при транспозиции по кадрам неразличим — важна итоговая позиция
    assert r.event == TrackEvent.MOVE and sorted(r.san) == sorted(["e4", "e5", "Nf3", "Nc6"])
    assert t.board.fen().split()[:4] == b.fen().split()[:4]


def test_midgame_sync_uses_last_move_highlight():
    b = chess.Board()
    for san in ("e4", "e5", "Nf3"):
        b.push_san(san)
    t = GameTracker()
    r = t.update(b.piece_map(), last_move_squares={chess.G1, chess.F3})
    assert r.event == TrackEvent.SYNC
    assert t.board.turn == chess.BLACK
    assert t.board.has_kingside_castling_rights(chess.WHITE)


def test_new_game_detected_after_moves():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    play(t, b, "e4", "e5")
    assert t.update(chess.Board().piece_map()).event == TrackEvent.NEW_GAME
    assert t.moves == []


def test_pgn_export_and_game_over():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    res = play(t, b, "f3", "e5", "g4", "Qh4#")
    assert res[-1].game_over
    pgn = t.pgn({"White": "A", "Black": "B"})
    assert "1. f3 e5 2. g4 Qh4# 0-1" in pgn
    assert '[White "A"]' in pgn
    assert t.result() == "0-1"


def test_undo_and_set_turn():
    t = GameTracker()
    b = chess.Board()
    t.update(b.piece_map())
    play(t, b, "e4")
    assert t.undo()
    assert t.board.fen() == chess.Board().fen()
    t.set_turn(chess.BLACK)
    assert t.board.turn == chess.BLACK


# ---------------------------------------------------------------- position helpers
def test_infer_castling_conservative():
    p = chess.Board().piece_map()
    assert infer_castling_fen(p) == "KQkq"
    prev = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1")
    assert infer_castling_fen(prev.piece_map(), prev) == "Kq"


def test_infer_ep_square():
    before = chess.Board().piece_map()
    b = chess.Board()
    b.push_san("e4")
    assert infer_ep_square(before, b.piece_map()) == chess.E3


@pytest.mark.parametrize(
    "fen,ok",
    [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", True),
        ("rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", False),
        ("Pnbqkbnr/pppppppp/8/8/8/8/1PPPPPPP/RNBQKBNR", False),
    ],
)
def test_plausibility(fen, ok):
    assert is_plausible(placement_from_board_fen(fen))[0] is ok


def test_build_board_cleans_bad_castling():
    p = placement_from_board_fen("4k3/8/8/8/8/8/8/4K3")
    b = build_board(p, chess.WHITE, "KQkq")
    assert b.castling_rights == 0
