"""Распознавание на снимках настоящих досок Chess.com (не синтетика).

``tests/data/chesscom`` — вырезы из снимков экрана: реальная партия пользователя, страницы
сайта и доски сайта со всеми наборами фигур и разными темами. Правильные ответы — truth.json.
"""

import json
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest

from chessvision.core.tracker import GameTracker, TrackEvent
from chessvision.vision.recognizer import BoardRecognizer

DATA = Path(__file__).parent / "data" / "chesscom"
TRUTH = json.loads((DATA / "truth.json").read_text(encoding="utf-8"))
IDS = [t["file"].rsplit(".", 1)[0] for t in TRUTH]


def load(name: str) -> np.ndarray:
    img = cv2.imread(str(DATA / name))
    assert img is not None
    return img


def entry(name: str) -> dict:
    return next(t for t in TRUTH if t["file"].startswith(name))


@pytest.mark.parametrize("t", TRUTH, ids=IDS)
def test_piece_placement_and_orientation(t):
    res = BoardRecognizer(stable_frames=1).process(load(t["file"]))
    assert res.found and res.calibrated, res.status
    assert res.set_name == t["pieces"]
    assert res.white_bottom == t["white_bottom"]
    assert res.placement == chess.Board(t["fen"]).piece_map()
    assert res.plausible and res.stable


def test_last_move_highlight():
    """Подсветка: почти всегда найдена; на темах с сильной текстурой допустимо «не знаю»."""
    hits = total = 0
    for t in TRUTH:
        if not t["last_move"]:
            continue
        res = BoardRecognizer(stable_frames=1).process(load(t["file"]))
        mv = chess.Move.from_uci(t["last_move"])
        total += 1
        hits += res.last_move_squares == {mv.from_square, mv.to_square}
    assert hits >= 0.85 * total, f"{hits}/{total}"


def test_unknown_piece_set_never_gives_silent_garbage():
    """Если набора фигур нет в библиотеке, ответ либо верен, либо программа признаёт, что не знает."""
    refused = 0
    for t in TRUTH:
        rec = BoardRecognizer(stable_frames=1)
        rec.classifier.sets = [s for s in rec.classifier.sets if s.name != t["pieces"]]
        res = rec.process(load(t["file"]))
        if res.calibrated:
            assert res.placement == chess.Board(t["fen"]).piece_map(), t["file"]
        else:
            refused += 1
            assert not res.stable and "Незнакомый набор" in res.status
    assert refused > 0


def test_auto_calibration_on_real_start_position(tmp_path):
    """Без встроенной библиотеки: набор выучивается с реальной начальной позиции."""
    rec = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1, builtin_sets=False)
    res = rec.process(load("bot_heroes_start.jpg"))
    assert res.just_calibrated and res.placement == chess.Board().piece_map()
    again = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1, builtin_sets=False)
    res = again.process(load("bot_heroes_start.jpg"))
    assert not res.just_calibrated and res.placement == chess.Board().piece_map()


def test_calibration_by_fen_transfers_to_other_board(tmp_path):
    """Калибровка по FEN на одной реальной доске работает на другой доске, теме и ориентации."""
    rec = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1, builtin_sets=False)
    src, dst = entry("page_neo_green_mid"), entry("grid_34_neo_glass")
    assert not rec.process(load(src["file"])).calibrated
    assert rec.calibrate_with_placement(chess.Board(src["fen"]).piece_map(), src["white_bottom"])
    rec.reset_location()
    res = rec.process(load(dst["file"]))
    assert res.calibrated and res.placement == chess.Board(dst["fen"]).piece_map()


def test_wrong_old_calibration_does_not_break_known_sets(tmp_path):
    """Первопричина сбоя: чужой набор, выученный раньше, не должен мешать на доске сайта."""
    from chessvision.vision.synthetic import render_board, render_screen

    rec = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1)
    assert rec.process(render_screen(render_board(chess.Board().piece_map(), 480, "green", True))).just_calibrated
    rec.reset_location()
    t = entry("user_game")
    res = rec.process(load(t["file"]))
    assert res.placement == chess.Board(t["fen"]).piece_map()


def test_user_game_sync_from_the_middle():
    t = entry("user_game")
    res = BoardRecognizer(stable_frames=1).process(load(t["file"]))
    tracker = GameTracker()
    r = tracker.update(res.placement, res.last_move_squares)
    assert r.event == TrackEvent.SYNC
    assert tracker.board.board_fen() == t["fen"].split()[0]
    assert tracker.board.turn == chess.WHITE
    assert tracker.sync_info.turn_certain and "подсветк" in tracker.sync_info.turn_source


@pytest.mark.parametrize("t", [t for t in TRUTH if t["last_move"]], ids=lambda t: t["file"].rsplit(".", 1)[0])
def test_sync_reconstructs_fen_fields(t):
    """Полные данные FEN из середины партии при известной подсветке."""
    want = chess.Board(t["fen"])
    mv = chess.Move.from_uci(t["last_move"])
    tracker = GameTracker()
    r = tracker.update(want.piece_map(), {mv.from_square, mv.to_square})
    assert r.event == TrackEvent.SYNC, r.message
    assert tracker.board.turn == want.turn
    assert tracker.board.castling_rights == want.castling_rights
    assert tracker.board.fen().split()[3] == want.fen().split()[3]


def test_board_is_found_when_clutter_touches_its_border():
    """К доске вплотную примыкает интерфейс: замкнутого контура нет, но доска должна найтись."""
    from chessvision.vision.detector import detect_board

    rng = np.random.default_rng(5)
    t = entry("user_game")
    board = load(t["file"])[4:816, 4:816]
    screen = np.full((1100, 1700, 3), 45, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, 1690)), int(rng.integers(0, 1090))
        w, h = int(rng.integers(4, 260)), int(rng.integers(2, 60))
        cv2.rectangle(screen, (x, y), (x + w, y + h), tuple(int(v) for v in rng.integers(20, 240, 3)), -1 if rng.random() < 0.5 else 1)
    screen[120:932, 400:1212] = board
    loc = detect_board(screen)
    assert loc is not None
    assert abs(loc.x - 400) <= 4 and abs(loc.y - 120) <= 4 and abs(loc.w - 814) <= 8
    res = BoardRecognizer(stable_frames=1).process(screen)
    assert res.placement == chess.Board(t["fen"]).piece_map()
