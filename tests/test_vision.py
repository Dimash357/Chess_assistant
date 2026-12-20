import random

import chess
import numpy as np
import pytest

from chessvision.core.tracker import GameTracker, TrackEvent
from chessvision.vision.detector import checkerboard_score, detect_board
from chessvision.vision.recognizer import BoardRecognizer, Stabilizer, cell_of, square_of
from chessvision.vision.synthetic import render_board, render_screen


def random_game(seed: int, plies: int = 60) -> list[chess.Board]:
    rng = random.Random(seed)
    b = chess.Board()
    boards = []
    for _ in range(plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        # предпочитаем взятия, чтобы позиции были разнообразнее
        caps = [m for m in moves if b.is_capture(m)]
        b.push(rng.choice(caps if caps and rng.random() < 0.5 else moves))
        boards.append(b.copy())
    return boards


def screen_for(board: chess.Board, theme: str, white_bottom: bool, size: int = 480, offset=(300, 120), style=0):
    hl = []
    if board.move_stack:
        mv = board.peek()
        hl = [mv.from_square, mv.to_square]
    img = render_board(board.piece_map(), size, theme, white_bottom, highlight=hl, style=style)
    return render_screen(img, offset=offset, seed=size)


@pytest.mark.parametrize("theme,size,offset", [("green", 480, (300, 120)), ("brown", 400, (520, 200)), ("blue", 320, (50, 60))])
def test_detect_board_position(theme, size, offset):
    scr = screen_for(chess.Board(), theme, True, size, offset)
    loc = detect_board(scr)
    assert loc is not None
    assert abs(loc.x - offset[0]) <= 3 and abs(loc.y - offset[1]) <= 3
    assert abs(loc.w - size) <= 4 and abs(loc.h - size) <= 4


def test_no_board_on_plain_screen():
    rng = np.random.default_rng(1)
    noise = (rng.random((600, 800, 3)) * 60 + 30).astype(np.uint8)
    assert detect_board(noise) is None


def test_checkerboard_score_separates():
    board = render_board({}, 256, "green", coordinates=False)
    assert checkerboard_score(board) > 2.5
    assert checkerboard_score(np.full((256, 256, 3), 120, np.uint8)) == 0.0


@pytest.mark.parametrize(
    "theme,white_bottom,style",
    [("green", True, 0), ("brown", False, 0), ("blue", True, 1)],
)
def test_full_game_recognition(tmp_path, theme, white_bottom, style):
    rec = BoardRecognizer(sets_dir=tmp_path / "sets", stable_frames=1, use_net=False)
    start = chess.Board()
    res = rec.process(screen_for(start, theme, white_bottom, style=style))
    assert res.found and res.just_calibrated and res.calibrated
    assert res.white_bottom == white_bottom
    assert res.placement == start.piece_map()
    assert len(list((tmp_path / "sets").glob("*.npz"))) == 1

    errors = 0
    boards = [b for sd in range(3) for b in random_game(seed=sum(map(ord, theme)) + sd, plies=60)]
    for b in boards:
        res = rec.process(screen_for(b, theme, white_bottom, style=style))
        if res.placement != b.piece_map():
            errors += 1
        if b.move_stack:
            mv = b.peek()
            assert res.last_move_squares == {mv.from_square, mv.to_square}
    assert errors == 0, f"ошибок распознавания: {errors}/{len(boards)}"


def test_recognition_feeds_tracker_end_to_end(tmp_path):
    rec = BoardRecognizer(sets_dir=tmp_path / "sets", stable_frames=2)
    tracker = GameTracker()
    b = chess.Board()
    sans = ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be2", "e5", "Nb3", "Be7", "O-O", "O-O"]
    frames = [b.copy()]
    for s in sans:
        b.push_san(s)
        frames.append(b.copy())
    events = []
    for fb in frames:
        scr = screen_for(fb, "green", True)
        for _ in range(2):  # стабилизация: позиция держится 2 кадра
            res = rec.process(scr)
            rec._frame_hash = None  # имитируем новый кадр с тем же содержимым
            if res.stable:
                r = tracker.update(res.placement, res.last_move_squares)
                events.append(r.event)
    assert events[0] == TrackEvent.NEW_GAME
    assert tracker.board.fen() == b.fen()
    assert "O-O" in tracker.pgn()


def test_unchanged_frame_is_skipped(tmp_path):
    rec = BoardRecognizer(sets_dir=tmp_path / "sets")
    scr = screen_for(chess.Board(), "green", True)
    rec.process(scr)
    res = rec.process(scr)
    assert res.unchanged
    assert res.time_ms < 5


def test_manual_calibration_with_fen_midgame(tmp_path):
    b = chess.Board()
    for s in ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7"]:
        b.push_san(s)
    rec = BoardRecognizer(sets_dir=tmp_path / "sets", stable_frames=1, use_net=False)
    res = rec.process(screen_for(b, "brown", True))
    assert res.found and not res.calibrated
    assert rec.calibrate_with_placement(b.piece_map(), white_bottom=True)
    b.push_san("Rc1")
    res = rec.process(screen_for(b, "brown", True))
    assert res.placement == b.piece_map()


def test_custom_set_survives_restart(tmp_path):
    """Набор, выученный на начальной позиции, работает после перезапуска и с середины партии."""
    BoardRecognizer(sets_dir=tmp_path / "sets").process(screen_for(chess.Board(), "green", True))
    rec = BoardRecognizer(sets_dir=tmp_path / "sets", stable_frames=1, use_net=False)
    b = random_game(seed=7, plies=24)[-1]
    res = rec.process(screen_for(b, "brown", True))  # другая тема доски, тот же набор фигур
    assert res.calibrated and not res.just_calibrated
    assert res.placement == b.piece_map()
    rec.reset_calibration()
    assert not list((tmp_path / "sets").glob("*.npz"))


def test_calibration_rejects_wrong_fen(tmp_path):
    """FEN, не совпадающий с доской на экране, не должен испортить распознавание."""
    b = random_game(seed=3, plies=30)[-1]
    rec = BoardRecognizer(sets_dir=tmp_path / "sets", stable_frames=1, use_net=False)
    rec.process(screen_for(b, "green", True))
    assert not rec.calibrate_with_placement(chess.Board().piece_map(), True)
    assert not rec.classifier.custom_sets


def test_square_mapping_roundtrip():
    for wb in (True, False):
        for sq in chess.SQUARES:
            r, c = cell_of(sq, wb)
            assert square_of(r, c, wb) == sq
    assert square_of(7, 0, True) == chess.A1
    assert square_of(7, 0, False) == chess.H8


def test_stabilizer():
    s = Stabilizer(2)
    p = chess.Board().piece_map()
    assert not s.push(p)
    assert s.push(p)
    assert not s.push(p)  # уже выдано
