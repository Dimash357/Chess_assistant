"""Распознавание на снимках настоящих досок Lichess и на всех встроенных открытых наборах."""

import json
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest
from boards import COLORS, ITALIAN, SETS, SICILIAN, played, screen

from chessvision.core.position import placement_to_board_fen
from chessvision.core.tracker import GameTracker, TrackEvent
from chessvision.vision.detector import BoardLocation, verify_location
from chessvision.vision.recognizer import BoardRecognizer

DATA = Path(__file__).parent / "data" / "lichess"
TRUTH = json.loads((DATA / "truth.json").read_text(encoding="utf-8"))
IDS = [t["file"].rsplit(".", 1)[0] for t in TRUTH]
WITH_MOVE = [t for t in TRUTH if t["last_move"]]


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
    assert res.set_name == t["pieces"] and not res.auto_set
    assert res.white_bottom == t["white_bottom"]
    assert res.placement == chess.Board(t["fen"]).piece_map()
    assert res.plausible and res.stable


@pytest.mark.parametrize("t", WITH_MOVE, ids=[t["file"].rsplit(".", 1)[0] for t in WITH_MOVE])
def test_last_move_highlight(t):
    res = BoardRecognizer(stable_frames=1).process(load(t["file"]))
    mv = chess.Move.from_uci(t["last_move"])
    assert res.last_move_squares == {mv.from_square, mv.to_square}


@pytest.mark.parametrize("pieces", SETS)
def test_every_builtin_set_on_every_color(pieces):
    """Каждый встроенный набор — на разных темах, размерах, ориентациях и со сжатием."""
    for i, colors in enumerate(COLORS):
        board = played(ITALIAN if i % 2 else SICILIAN)
        res = BoardRecognizer(stable_frames=1, use_net=False).process(
            screen(board, pieces, colors, cell=(44, 60, 75, 90)[i], white_bottom=i < 2, jpeg=(None, 85)[i % 2])
        )
        assert res.calibrated, f"{colors}: {res.status}"
        assert res.placement == board.piece_map(), colors
        assert res.white_bottom == (i < 2), colors


def test_unknown_piece_set_never_gives_silent_garbage():
    """Если набора нет в библиотеке, ответ либо верен, либо программа признаёт, что не знает."""
    board = played(ITALIAN)
    refused = 0
    for pieces in SETS:
        rec = BoardRecognizer(stable_frames=1)
        rec.classifier.sets = [s for s in rec.classifier.sets if s.name != pieces]
        res = rec.process(screen(board, pieces))
        if res.calibrated:
            assert res.placement == board.piece_map(), pieces
        else:
            refused += 1
            assert not res.stable and "Незнакомый набор" in res.status
    assert refused < len(SETS)


def test_auto_calibration_on_real_start_position(tmp_path):
    """Без встроенной библиотеки: набор выучивается с реальной начальной позиции."""
    for name in ("cburnett_brown_start", "merida_green_start"):
        home = tmp_path / name
        t = entry(name)
        rec = BoardRecognizer(sets_dir=home, stable_frames=1, builtin_sets=False)
        res = rec.process(load(t["file"]))
        assert res.just_calibrated and res.placement == chess.Board().piece_map()
        assert res.white_bottom == t["white_bottom"]
        again = BoardRecognizer(sets_dir=home, stable_frames=1, builtin_sets=False)
        res = again.process(load(t["file"]))
        assert not res.just_calibrated and res.placement == chess.Board().piece_map()


def test_calibration_by_fen_transfers_to_other_board(tmp_path):
    """Калибровка по FEN на одной реальной доске работает на другой доске, теме и ориентации."""
    rec = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1, builtin_sets=False, use_net=False)
    src, dst = entry("cburnett_brown_ital"), entry("cburnett_green_sici")
    assert not rec.process(load(src["file"])).calibrated
    assert rec.calibrate_with_placement(chess.Board(src["fen"]).piece_map(), src["white_bottom"])
    rec.reset_location()
    res = rec.process(load(dst["file"]))
    assert res.calibrated and res.placement == chess.Board(dst["fen"]).piece_map()


def test_wrong_old_calibration_does_not_break_known_sets(tmp_path):
    """Чужой набор, выученный раньше, не должен мешать на доске сайта."""
    from chessvision.vision.synthetic import render_board, render_screen

    rec = BoardRecognizer(sets_dir=tmp_path / "s", stable_frames=1)
    assert rec.process(render_screen(render_board(chess.Board().piece_map(), 480, "green", True))).just_calibrated
    rec.reset_location()
    t = entry("merida_blue_qgd")
    assert rec.process(load(t["file"])).placement == chess.Board(t["fen"]).piece_map()


def test_sync_from_the_middle_of_a_real_game():
    t = entry("cburnett_green_sici")
    res = BoardRecognizer(stable_frames=1).process(load(t["file"]))
    tracker = GameTracker()
    r = tracker.update(res.placement, res.last_move_squares)
    assert r.event == TrackEvent.SYNC
    want = chess.Board(t["fen"])
    assert tracker.board.board_fen() == want.board_fen() and tracker.board.turn == want.turn
    assert tracker.sync_info.turn_certain and "подсветк" in tracker.sync_info.turn_source


@pytest.mark.parametrize("t", WITH_MOVE, ids=[t["file"].rsplit(".", 1)[0] for t in WITH_MOVE])
def test_sync_reconstructs_fen_fields(t):
    """Полные данные FEN из середины партии при известной подсветке."""
    want = chess.Board(t["fen"])
    mv = chess.Move.from_uci(t["last_move"])
    tracker = GameTracker()
    r = tracker.update(want.piece_map(), {mv.from_square, mv.to_square})
    assert r.event == TrackEvent.SYNC, r.message
    assert tracker.board.turn == want.turn
    assert tracker.board.fen().split()[3] == want.fen().split()[3]


def test_board_is_found_when_clutter_touches_its_border():
    """К доске вплотную примыкает интерфейс: замкнутого контура нет, но доска должна найтись."""
    from chessvision.vision.detector import detect_board

    rng = np.random.default_rng(5)
    t = entry("cburnett_brown_ital")
    board = load(t["file"])[36:732, 36:732]
    screen_img = np.full((1100, 1700, 3), 45, np.uint8)
    for _ in range(900):
        x, y = int(rng.integers(0, 1690)), int(rng.integers(0, 1090))
        w, h = int(rng.integers(4, 260)), int(rng.integers(2, 60))
        cv2.rectangle(screen_img, (x, y), (x + w, y + h), tuple(int(v) for v in rng.integers(20, 240, 3)), -1 if rng.random() < 0.5 else 1)
    screen_img[120:816, 400:1096] = board
    loc = detect_board(screen_img)
    assert loc is not None
    assert abs(loc.x - 400) <= 4 and abs(loc.y - 120) <= 4 and abs(loc.w - 696) <= 8
    res = BoardRecognizer(stable_frames=1).process(screen_img)
    assert res.placement == chess.Board(t["fen"]).piece_map()


# ------------------------------------------------------------------ незнакомый набор: нейросеть
def without(name: str, **kw) -> BoardRecognizer:
    rec = BoardRecognizer(stable_frames=1, **kw)
    rec.classifier.sets = [s for s in rec.classifier.sets if s.name != name]
    return rec


def test_net_guess_is_marked_and_not_saved(tmp_path):
    rec = without("cburnett", sets_dir=tmp_path / "s")
    t = entry("cburnett_brown_ital")
    res = rec.process(load(t["file"]))
    assert res.calibrated and res.auto_set and "нейросетью" in res.status
    assert res.placement == chess.Board(t["fen"]).piece_map()
    assert not list((tmp_path / "s").glob("*.npz"))  # догадка не переживает перезапуск


def test_start_position_replaces_net_guess(tmp_path):
    rec = without("cburnett", sets_dir=tmp_path / "s")
    assert rec.process(load(entry("cburnett_brown_ital")["file"])).auto_set
    rec.reset_location()
    res = rec.process(load(entry("cburnett_brown_start")["file"]))
    assert res.just_calibrated and not res.auto_set and res.set_name.startswith("custom")
    assert not any(s.auto for s in rec.classifier.sets)


def test_net_refuses_non_chess_pictures():
    """Случайные значки на клетках не должны превращаться в позицию."""
    from chessvision.vision.synthetic import render_board, render_screen

    rng = np.random.default_rng(3)
    for seed in range(6):
        img = render_board({}, 480, "brown", True)
        for c in rng.choice(64, 20, replace=False):
            y, x = divmod(int(c), 8)
            cv2.putText(img, chr(int(rng.integers(65, 91))), (x * 60 + 14, y * 60 + 46), cv2.FONT_HERSHEY_DUPLEX, 1.4,
                        (250, 250, 250) if rng.random() < 0.5 else (20, 20, 20), 4, cv2.LINE_AA)
        res = BoardRecognizer(stable_frames=1).process(render_screen(img, seed=seed))
        assert not res.calibrated or not res.plausible, res.status


@pytest.mark.parametrize("t", TRUTH, ids=IDS)
def test_grid_is_found_to_the_pixel(t):
    """Сдвиг сетки на пиксель портит сравнение тонких линий, поэтому здесь нужна точность."""
    from chessvision.vision.detector import detect_board

    x, y = (380, 64) if t["file"].endswith("_page.png") else (36, 36)
    loc = detect_board(load(t["file"]))
    assert abs(loc.x - x) <= 1 and abs(loc.y - y) <= 1 and abs(loc.w - 696) <= 1 and abs(loc.h - 696) <= 1


def test_promotion_dialog_does_not_shift_the_board():
    """Окно превращения на Lichess затемняет доску: раньше сетка съезжала на вертикаль, и записывались чужие ходы."""
    frames = [cv2.imread(str(DATA / f"promotion_{n}.png")) for n in ("1_before", "2_dialog", "3_after")]
    rec = BoardRecognizer(stable_frames=1)
    before = rec.process(frames[0])
    assert before.location.rect == (166, 64, 608, 608) and before.set_name == "cburnett"
    for _ in range(3):
        dialog = rec.process(frames[1])
        assert not dialog.plausible and (dialog.location is None or dialog.location.rect == before.location.rect)
        rec._last_detect = 0.0  # не ждать полсекунды до нового поиска
        rec._frame_hash = None
    after = rec.process(frames[2])
    assert after.location.rect == before.location.rect and after.orientation_source == before.orientation_source
    assert placement_to_board_fen(after.placement) == "r1bqkb1Q/ppp1p2p/2n2n2/3p4/8/8/PPPP1PPP/RNBQKBNR"


def test_grid_shifted_by_a_cell_is_not_a_board():
    frame = cv2.imread(str(DATA / "promotion_3_after.png"))
    good = BoardLocation(166, 64, 608, 608, 0.0)
    assert verify_location(frame, good) > 2.5
    for dx, dy in ((-76, 0), (76, 0), (0, 76), (-76, 76)):
        assert verify_location(frame, BoardLocation(166 + dx, 64 + dy, 608, 608, 0.0)) == 0.0
