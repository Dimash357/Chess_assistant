"""Страница «Тренажёр»: от разбора партии до решения задач и тренировки дебюта."""

import chess
import pytest
from test_training import NOW, fake_move, moves, sample_puzzle

from chessvision.analysis.review import GameReview, SideSummary
from chessvision.config import Settings
from chessvision.training.puzzles import Step

PGN = """[White "Я"]
[Black "Соперник"]
[Result "*"]

1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. d3 g6 5. Qh3 d5 *"""


@pytest.fixture
def make_window(qtbot, tmp_path):
    from chessvision.controller import AppController
    from chessvision.ui.main_window import MainWindow

    made = []

    def make(engine: str = ""):
        s = Settings()
        s.engine.path = engine
        s.engine.threads, s.engine.hash_mb = 2, 64
        s.engine.review_time, s.engine.review_depth = 0.05, 10
        ctrl = AppController(s, data_dir=tmp_path)
        win = MainWindow(ctrl)
        qtbot.addWidget(win)
        win.show()
        made.append(ctrl)
        return ctrl, win

    yield make
    for c in made:
        c.shutdown()


def uci(text: str) -> chess.Move:
    return chess.Move.from_uci(text)


@pytest.mark.engine
def test_from_review_to_solved_puzzle(qtbot, make_window, stockfish_path):
    ctrl, win = make_window(stockfish_path)
    tab = win.trainer.puzzles
    assert "пока нет" in tab.title.text()
    ctrl.review_game(ctrl.import_pgn_game(PGN))
    qtbot.waitUntil(lambda: ctrl.training.progress()["total"] > 0 and not ctrl.building_puzzles, timeout=60000)
    qtbot.waitUntil(lambda: tab.attempt is not None, timeout=5000)
    assert ctrl.training.unscanned_games() == []
    assert "Дебют" in win.review.report.toPlainText()

    win.go(2)
    while "d3" != tab.stored.puzzle.played_san:
        tab.next()
    tab.board.move_made.emit(uci("d2d3"))
    assert "именно так" in tab.feedback.text() and tab.board.marked
    tab.board.move_made.emit(uci("h5f7"))
    text = tab.feedback.text()
    assert "не с первого раза" in text and "мат" in text and "Повторение через 10 мин" in text
    assert ctrl.training.progress()["attempts"] == 1 and ctrl.training.progress()["correct"] == 0


def test_puzzle_steps_hints_and_grades(qtbot, make_window):
    ctrl, win = make_window()
    fen = "6k1/5ppp/8/8/8/8/5PPP/1R4K1 w - - 0 1"
    b = chess.Board(fen)
    b.push_uci("b1b7")
    b.push_uci("g8f8")
    p = sample_puzzle(fen, "b1b7")
    p.steps[0].reply, p.steps[0].reply_san = "g8f8", "Kf8"
    p.steps.append(Step(b.fen(), ["b7b8"], "b7b8", "Rb8+"))
    ctrl.training.add_puzzles(1, [p], NOW)
    ctrl.puzzles_changed.emit(1)
    win.go(2)
    tab = win.trainer.puzzles
    assert tab.attempt is not None and tab.board.interactive
    tab.board.move_made.emit(uci("b1b7"))
    assert not tab.board.interactive  # ответ соперника виден отдельно
    qtbot.waitUntil(lambda: tab.board.interactive, timeout=3000)
    assert tab.board.board.fen() == b.fen()
    tab.board.move_made.emit(uci("b7b8"))
    assert "Верно" in tab.feedback.text() and "Повторение через 4 дн." in tab.feedback.text()
    tab.next()
    assert "всё" in tab.title.text() and not tab.btn_show.isEnabled()

    # подсказка и уход без решения — задача вернётся
    ctrl.training.add_puzzles(2, [sample_puzzle()], NOW)
    tab.next()
    tab.hint()
    tab.hint()
    assert tab.board.marked == {chess.A1}
    tab.next()
    pr = ctrl.training.progress()
    assert (pr["attempts"], pr["correct"]) == (2, 1)

    ctrl.training.add_puzzles(3, [sample_puzzle("7k/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")], NOW)
    tab.next()
    tab.show_solution()
    assert "Решение" in tab.feedback.text() and ctrl.training.progress()["correct"] == 1
    total = ctrl.training.progress()["total"]
    tab.delete()
    assert ctrl.training.progress()["total"] == total - 1


def play_book_move(tab) -> None:
    tab.board.move_made.emit(uci(sorted(tab.drill.options())[0]))


def test_opening_drill(qtbot, make_window):
    ctrl, win = make_window()
    win.go(2)
    win.trainer.train_opening("Italian Game", "white")
    tab = win.trainer.openings
    assert win.trainer.stack.currentWidget() is tab and tab.drill is not None
    tab.board.move_made.emit(uci("d2d4"))  # известный ход, но не итальянская
    assert "Сейчас тренируем" in tab.feedback.text() and tab.drill.errors == 0
    tab.board.move_made.emit(uci("h2h4"))
    assert tab.drill.errors == 1 or "известный ход" in tab.feedback.text()
    tab.hint()
    assert tab.board.arrows and "e4" in tab.feedback.text()
    errors = tab.drill.errors
    while not tab.drill.finished:
        qtbot.waitUntil(lambda: tab.board.interactive or tab.drill.finished, timeout=3000)
        if not tab.drill.finished:
            play_book_move(tab)
    qtbot.waitUntil(lambda: "Линия пройдена" in tab.feedback.text(), timeout=3000)
    run = ctrl.training.opening_runs()[0]
    assert run["grp"] == "Italian Game" and run["errors"] == errors and run["moves"] >= 3
    assert "Итальянская" in tab.name.text() and "пройдено 1" in tab.list.currentItem().text()
    win.trainer.train_opening("Caro-Kann Defense", "black")
    assert tab.board.flipped
    qtbot.waitUntil(lambda: tab.board.interactive, timeout=3000)  # соперник сходил первым
    assert tab.board.board.peek() == uci("e2e4")


def test_opening_search(qtbot, make_window):
    _, win = make_window()
    win.go(2)
    win.trainer.go(1)
    tab = win.trainer.openings

    def shown() -> list[str]:
        items = [tab.list.item(i) for i in range(tab.list.count())]
        return [i.text() for i in items if not i.isHidden()]

    assert len(shown()) > 300
    tab.search.setText("сицил найдорф")
    assert len(shown()) == 1 and "Найдорфа" in shown()[0]
    tab.search.setText("sicilian")
    assert len(shown()) > 10
    tab.search.clear()
    tab.only_gambits.setChecked(True)
    assert 20 < len(shown()) < 300 and any("Волжский" in t for t in shown())


@pytest.mark.engine
def test_move_outside_the_book_is_judged(qtbot, make_window, stockfish_path):
    ctrl, win = make_window(stockfish_path)
    win.go(2)
    win.trainer.train_opening("Ruy Lopez", "white")
    tab = win.trainer.openings
    tab.board.move_made.emit(uci("e2e4"))
    qtbot.waitUntil(lambda: tab.board.interactive, timeout=3000)
    tab.board.move_made.emit(uci("f1a6"))  # слон под бой
    assert "такого продолжения" in tab.feedback.text()
    qtbot.waitUntil(lambda: "это ошибка" in tab.feedback.text(), timeout=15000)


def test_profile_and_progress_tabs(qtbot, make_window):
    ctrl, win = make_window()
    win.go(2)
    win.trainer.go(2)
    assert win.trainer.profile.weaknesses == []
    win.trainer.go(3)
    board, ms = chess.Board(), []
    for i, mv in enumerate(moves("e4 e5 Nf3 Nc6 Bc4 Bc5")):
        ms.append(fake_move(i, 30.0 if i in (2, 4) else 0.0, best_kinds=["fork"], uci=mv.uci(), fen=board.fen(), phase="opening"))
        board.push(mv)
    side = SideSummary(accuracy=80.0)
    review = GameReview(chess.STARTING_FEN, ms, side, side)
    for _ in range(6):
        gid = ctrl.db.add_game(start_fen=chess.STARTING_FEN, moves_uci=["e2e4"], pgn="1. e4 *")
        ctrl.db.save_review(gid, review.to_dict(), "white")
    win.trainer.go(2)
    keys = [w.key for w in win.trainer.profile.weaknesses]
    assert keys[0] == "fork" and "Italian Game/white" in keys
    win.trainer.go(3)
    assert "Точность" in win.trainer.progress.games.text()
    win.trainer.go(0)
    assert win.trainer.puzzles.btn_scan.isVisible() and "(6)" in win.trainer.puzzles.btn_scan.text()


def test_opening_name_on_live_page(qtbot, make_window):
    from chessvision.training.openings import default_book

    default_book()
    ctrl, win = make_window()
    b = chess.Board()
    for s in ("e4", "e5", "f4", "exf4"):
        ctrl.user_move(b.parse_san(s))
        b.push_san(s)
    assert win.live.opening_label.isVisible() and "королевский гамбит" in win.live.opening_label.text().lower()


def test_lichess_pgn_with_clocks_and_evals(make_window):
    ctrl, _ = make_window()
    ctrl.settings.player_name = "Vasya"
    gid = ctrl.import_pgn_game(
        '[Event "casual blitz game"]\n[Site "https://lichess.org/abcdefgh"]\n[White "lichess AI level 1"]\n[Black "Vasya"]\n'
        '[Result "0-1"]\n[Variant "Standard"]\n[ECO "A00"]\n\n'
        "1. f3 { [%eval -0.38] [%clk 0:05:00] } 1... e5 { [%eval -0.3] [%clk 0:05:00] } 2. g4?? { (-0.30 → Mate in 1) Blunder. "
        "Nc3 was best. } { [%eval #-1] [%clk 0:04:58] } (2. Nc3 Nf6) 2... Qh4# { [%clk 0:04:59] } { Black wins by checkmate. } 0-1\n"
    )
    game = ctrl.db.get_game(gid)
    assert game.moves_uci == ["f2f3", "e7e5", "g2g4", "d8h4"] and game.user_color == "black" and game.result == "0-1"


@pytest.mark.engine
@pytest.mark.parametrize("size", [(1100, 700), (1360, 860), (1440, 900)])
def test_live_page_widgets_do_not_overlap(qtbot, make_window, stockfish_path, size):
    ctrl, win = make_window(stockfish_path)
    win.resize(*size)
    for s in ("e2e4", "e7e5", "f2f4"):
        ctrl.user_move(uci(s))
    live = win.live
    live.rec_status.setText("Позиция распознана")
    live.rec_stats.setText("доска 608×608 · фигуры cburnett · уверенность 100% · 3 мс/кадр · 8.0 к/с · белые снизу")
    qtbot.waitUntil(lambda: sum(c.isVisible() for c in live.line_cards) == 3, timeout=15000)
    qtbot.wait(50)
    shown = [live.preview, live.rec_status, live.rec_stats, *live.line_cards[:3], live.opening_label, live.moves_view, live.btn_copy, live.btn_new]
    tops = [w.mapTo(live.side.widget(), w.rect().topLeft()).y() for w in shown]
    for above, below, y0, y1 in zip(shown, shown[1:], tops, tops[1:]):
        assert y0 + above.height() <= y1, (above, below)
