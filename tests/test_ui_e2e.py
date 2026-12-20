"""Сквозной тест приложения: демо-доска → распознавание → трекер → Stockfish → БД → разбор."""

import chess
import pytest

from chessvision.config import Settings
from chessvision.demo import OPERA_GAME

pytestmark = pytest.mark.engine


@pytest.fixture
def app_window(qtbot, tmp_path, stockfish_path):
    from chessvision.controller import AppController
    from chessvision.ui.main_window import MainWindow

    s = Settings()
    s.engine.path = stockfish_path
    s.engine.threads = 2
    s.engine.hash_mb = 64
    s.engine.deep_depth = 14
    s.engine.deep_time = 0.5
    s.engine.review_time = 0.05
    s.engine.review_depth = 10
    s.capture.fps = 12
    s.auto_review = True
    ctrl = AppController(s, data_dir=tmp_path)
    win = MainWindow(ctrl)
    qtbot.addWidget(win)
    win.show()
    yield ctrl, win
    ctrl.shutdown()


def test_demo_game_end_to_end(qtbot, app_window):
    ctrl, win = app_window
    analyses = []
    ctrl.analysis_changed.connect(lambda a, infos: analyses.append((a, infos)))
    reviews = []
    ctrl.review_ready.connect(lambda gid, rv, md, note: reviews.append((gid, rv, md)))

    ctrl.start_capture(demo=True, demo_interval=0.5)
    final = chess.Board()
    for s in OPERA_GAME:
        final.push_san(s)

    # партия должна быть полностью восстановлена из кадров, включая O-O-O и мат
    qtbot.waitUntil(lambda: ctrl.tracker.board is not None and ctrl.tracker.board.fen() == final.fen(), timeout=60000)
    assert analyses, "живой анализ не поступал"
    assert any(infos for _, infos in analyses)

    # мат → партия сохранена и автоматически разобрана
    qtbot.waitUntil(lambda: bool(reviews), timeout=90000)
    gid, review, md = reviews[0]
    row = ctrl.db.get_game(gid)
    assert row.result == "1-0"
    assert len(row.moves_uci) == len(OPERA_GAME)
    assert row.reviewed
    by_san = {m.san: m for m in review.moves}
    assert by_san["Qb8+"].quality in ("brilliant", "great", "best")
    assert "Разбор партии" in md
    # интерфейс отобразил разбор
    assert win.stack.currentIndex() == 1
    assert win.review.moves.count() == len(OPERA_GAME)
    win.history.refresh()
    assert win.history.table.rowCount() == 1
    win.stats.refresh()


def test_rated_mode_hides_hints(qtbot, app_window):
    ctrl, win = app_window
    analyses = []
    ctrl.analysis_changed.connect(lambda a, infos: analyses.append(a))
    ctrl.set_mode("rated")
    b = chess.Board()
    for s in ("e4", "e5", "Nf3"):
        ctrl.user_move(b.parse_san(s))
        b.push_san(s)
    qtbot.wait(1500)
    assert analyses == []  # движок не анализирует партию в рейтинговом режиме
    assert win.live.eval_label.text() == "Скрыто"
    ctrl.set_mode("training")
    qtbot.waitUntil(lambda: bool(analyses), timeout=10000)


def test_manual_moves_and_settings_page(qtbot, app_window):
    ctrl, win = app_window
    ctrl.user_move(chess.Move.from_uci("e2e4"))
    assert ctrl.tracker.board.fen().startswith("rnbqkbnr/pppppppp/8/8/4P3")
    ctrl.undo()
    assert ctrl.tracker.board.fen() == chess.STARTING_FEN
    win.settings_page.multipv.setValue(2)
    win.settings_page.save()
    assert ctrl.settings.engine.multipv == 2


def test_debug_window_and_fen_dialog_on_real_board(qtbot, app_window):
    """Снимок настоящей доски: позиция обновилась, отладка показывает фигуры, данные FEN правятся."""
    from pathlib import Path

    import cv2

    from chessvision.ui.fen_dialog import FenDataDialog

    ctrl, win = app_window
    img = cv2.imread(str(Path(__file__).parent / "data" / "lichess" / "cburnett_green_sici_black.png"))
    win.live.open_debug()
    dbg = win.live.debug_window
    for _ in range(3):
        ctrl._on_recognized(ctrl.recognizer.process(img))
    board = ctrl.tracker.board
    assert board.board_fen() == "r1b1k2r/2qnbppp/p2pp3/1p3PP1/3NP3/2N2Q2/PPP4P/2KR1B1R" and board.turn == chess.BLACK
    assert "последнего хода" in win.live.sync_label.text()
    assert dbg.table.rowCount() >= len(board.piece_map())
    cells = {dbg.table.item(i, 0).text(): dbg.table.item(i, 1).text() for i in range(dbg.table.rowCount())}
    assert cells["d4"] == "белый конь" and cells["e7"] == "чёрный слон"
    assert "cburnett" in dbg.info.text()
    path = dbg.save_snapshot()
    assert path.exists() and path.with_name(path.stem + "_board.png").exists()

    dlg = FenDataDialog(board)
    dlg.turn.setCurrentIndex(0)
    dlg.fullmove.setValue(31)
    assert dlg.result_board is not None
    ctrl.correct_fen_data(dlg.result_board)
    assert ctrl.tracker.board.turn == chess.WHITE and ctrl.tracker.board.fullmove_number == 31
