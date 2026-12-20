import chess
import pytest

from chessvision.analysis.brilliant import evaluate_brilliancy
from chessvision.analysis.classify import Quality, classify_move, game_accuracy, game_phase, move_accuracy
from chessvision.analysis.features import plan_hints, side_features
from chessvision.analysis.see import material_offered, see, unavoidable_loss
from chessvision.analysis.tactics import detect_motifs, hanging_pieces
from chessvision.engine.types import win_percent

SMOTHERED = "4r2k/6pp/7N/3Q4/8/8/6PP/6K1 w - - 0 1"  # Qg8+! Rxg8 Nf7#


def kinds(board: chess.Board, san: str) -> set[str]:
    return {m.kind for m in detect_motifs(board, board.parse_san(san))}


# ------------------------------------------------------------------ SEE
def test_see_basic_cases():
    b = chess.Board("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1")
    assert see(b, b.parse_san("Qxd5")) == 100 - 900
    b = chess.Board("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1")
    assert see(b, b.parse_san("exd5")) == 300
    b = chess.Board("3rk3/8/8/8/8/8/8/3RK3 w - - 0 1")
    assert see(b, b.parse_san("Rxd8+")) == 0  # король отбивает: ладья за ладью
    b = chess.Board("3rk3/8/8/8/8/8/8/3RKR2 w - - 0 1")
    assert see(b, b.parse_san("Rxd8+")) == 0
    b = chess.Board("3r1k2/8/8/8/8/8/8/3RK3 w - - 0 1")
    assert see(b, b.parse_san("Rxd8+")) == 500  # ладью не отбить
    b = chess.Board("3rk3/3r4/8/8/8/8/8/3RK3 w - - 0 1")
    assert see(b, b.parse_san("Rxd7")) == 0  # размен ладей


def test_material_offered_and_unavoidable():
    b = chess.Board(SMOTHERED)
    assert material_offered(b, b.parse_san("Qg8+")) >= 500
    assert unavoidable_loss(b) == 0
    quiet = chess.Board()
    assert material_offered(quiet, quiet.parse_san("e4")) == 0


# ------------------------------------------------------------------ тактика
def test_fork_and_check():
    b = chess.Board("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    assert {"fork", "check"} <= kinds(b, "Nc7+")


def test_mate_and_mate_threat():
    b = chess.Board()
    for san in ("e4", "e5", "Qh5", "Nc6"):
        b.push_san(san)
    assert "mate_threat" in kinds(b, "Bc4")
    b.push_san("Bc4")
    b.push_san("Nf6")
    assert kinds(b, "Qxf7#") == {"mate"}


def test_pin_and_discovered():
    b = chess.Board("4k3/4n3/8/8/8/8/8/R4K2 w - - 0 1")
    assert "pin" in kinds(b, "Re1")
    b = chess.Board("4k3/8/8/8/8/8/4N3/4RK2 w - - 0 1")
    assert "discovered" in kinds(b, "Nc3")


def test_sacrifice_motif():
    b = chess.Board(SMOTHERED)
    assert "sacrifice" in kinds(b, "Qg8+")


def test_hanging_pieces():
    b = chess.Board("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1")
    assert hanging_pieces(b, chess.BLACK) == [chess.D5]


# ------------------------------------------------------------------ классификация
def test_win_percent_symmetry():
    assert win_percent(0) == pytest.approx(50)
    assert win_percent(300) + win_percent(-300) == pytest.approx(100)
    assert win_percent(5000) == win_percent(1000)


@pytest.mark.parametrize(
    "before,after,best,expected",
    [
        (60, 60, True, Quality.BEST),
        (60, 58.5, False, Quality.EXCELLENT),
        (60, 56, False, Quality.GOOD),
        (60, 53, False, Quality.INACCURACY),
        (60, 45, False, Quality.MISTAKE),
        (60, 30, False, Quality.BLUNDER),
        (82, 63, False, Quality.MISS),
    ],
)
def test_classify(before, after, best, expected):
    assert classify_move(before, after, is_best=best, legal_count=20) == expected


def test_forced_and_accuracy():
    assert classify_move(50, 10, is_best=False, legal_count=1) == Quality.FORCED
    assert move_accuracy(50, 50) == 100
    assert move_accuracy(80, 40) < 25
    assert game_accuracy([100, 100, 10]) < game_accuracy([70, 70, 70])


def test_phases():
    assert game_phase(chess.Board()) == "opening"
    assert game_phase(chess.Board("4k3/pp6/8/8/8/8/PP6/4K2R w - - 0 40")) == "endgame"
    assert game_phase(chess.Board(), previous="middlegame") == "middlegame"


# ------------------------------------------------------------------ блестящие ходы
def test_brilliant_queen_sacrifice_for_mate():
    b = chess.Board(SMOTHERED)
    rep = evaluate_brilliancy(
        b,
        b.parse_san("Qg8+"),
        win_before=100,
        win_after=100,
        best_win=100,
        second_win=99,
        pv_after=[chess.Move.from_uci("e8g8"), chess.Move.from_uci("h6f7")],
        is_best=True,
        mate_in=2,
    )
    assert rep.brilliant, rep.reasons
    assert rep.sacrifice_cp >= 500


def test_not_brilliant_when_unsound_or_no_sacrifice():
    b = chess.Board(SMOTHERED)
    rep = evaluate_brilliancy(b, b.parse_san("Qg8+"), win_before=60, win_after=20, best_win=60, second_win=55)
    assert not rep.brilliant
    quiet = chess.Board()
    rep = evaluate_brilliancy(quiet, quiet.parse_san("e4"), win_before=50, win_after=52, best_win=52, second_win=51, is_best=True)
    assert not rep.brilliant and not rep.great


def test_redundant_sacrifice_in_won_position_is_not_brilliant():
    b = chess.Board(SMOTHERED)
    rep = evaluate_brilliancy(
        b, b.parse_san("Qg8+"), win_before=99, win_after=99, best_win=99, second_win=98, is_best=True
    )
    assert not rep.brilliant


def test_great_only_move():
    b = chess.Board()
    rep = evaluate_brilliancy(b, b.parse_san("e4"), win_before=50, win_after=50, best_win=50, second_win=20, is_best=True)
    assert rep.great and not rep.brilliant


# ------------------------------------------------------------------ признаки
def test_features_and_plan():
    b = chess.Board("4k3/p7/8/3P4/8/8/P1P5/4K2R w K - 0 30")
    f = side_features(b, chess.WHITE)
    assert "d5" in f.passed
    assert "a" in side_features(b, chess.BLACK).isolated
    hints = plan_hints(b, chess.WHITE)
    assert any("проходн" in h for h in hints)


def test_discovered_attack():
    # конь уходит с вертикали «a» и открывает ладью a1 на ферзя a8
    assert "discovered" in kinds(chess.Board("q3k3/8/8/8/N7/8/8/R3K3 w - - 0 1"), "Nc5")


def test_motifs_on_every_move_of_a_real_game():
    """Детектор мотивов не должен падать ни на одном ходе настоящей партии."""
    from chessvision.demo import OPERA_GAME

    b = chess.Board()
    for san in OPERA_GAME:
        mv = b.parse_san(san)
        detect_motifs(b, mv)
        b.push(mv)
