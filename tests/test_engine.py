import threading
import time

import chess
import chess.engine
import pytest

from chessvision.analysis.report import allowed_moves, build_facts, render_markdown
from chessvision.analysis.review import GameReview, GameReviewer
from chessvision.config import EngineSettings
from chessvision.engine import AnalysisCache, EngineService, analyse_sync, open_engine, position_key

pytestmark = pytest.mark.engine

SMOTHERED = "4r2k/6pp/7N/3Q4/8/8/6PP/6K1 w - - 0 1"


def test_analyse_sync_finds_mate(stockfish_path):
    engine = open_engine(stockfish_path, 1, 32)
    try:
        a = analyse_sync(engine, chess.Board(SMOTHERED), chess.engine.Limit(depth=12), multipv=3)
    finally:
        engine.quit()
    assert a.best.pv[0] == chess.Move.from_uci("d5g8")
    assert a.best.score.white().mate() == 2
    assert len(a.lines) == 3


def test_terminal_positions(stockfish_path):
    engine = open_engine(stockfish_path)
    try:
        b = chess.Board()
        for san in ("f3", "e5", "g4", "Qh4#"):
            b.push_san(san)
        a = analyse_sync(engine, b, chess.engine.Limit(depth=5))
    finally:
        engine.quit()
    assert a.terminal == "checkmate"
    assert a.white_win_percent() == 0.0


def test_live_service_preview_under_one_second_and_cache(stockfish_path):
    results = []
    first_at: list[float] = []
    done = threading.Event()

    def on_result(res):
        if not first_at:
            first_at.append(time.perf_counter())
        results.append(res)
        if res.final:
            done.set()

    settings = EngineSettings(path=stockfish_path, threads=2, hash_mb=64, multipv=3, deep_depth=16, deep_time=2.0)
    svc = EngineService(stockfish_path, settings, on_result)
    svc.start()
    try:
        board = chess.Board()
        board.push_san("e4")
        t0 = time.perf_counter()
        svc.analyze(board)
        assert done.wait(15), "анализ не завершился"
        assert first_at[0] - t0 < 1.5  # включая запуск процесса движка
        final = results[-1]
        assert len(final.lines) == 3 and final.depth >= 10
        assert len(svc.cache) == 1

        # повторная позиция берётся из кеша без нового анализа
        results.clear()
        done.clear()
        t1 = time.perf_counter()
        svc.analyze(board)
        time.sleep(0.3)
        assert results and results[0].from_cache
        assert results[0].key == position_key(board)

        # предварительная оценка новой позиции (движок уже запущен) < 1 с
        results.clear()
        first_at.clear()
        done.clear()
        board.push_san("c5")
        t2 = time.perf_counter()
        svc.analyze(board)
        assert done.wait(15)
        assert first_at[0] - t2 < 1.0
        del t1
    finally:
        svc.stop()


def test_new_request_cancels_old(stockfish_path):
    seen = []
    settings = EngineSettings(path=stockfish_path, threads=1, hash_mb=32, multipv=1, deep_depth=40, deep_time=30.0)
    svc = EngineService(stockfish_path, settings, lambda r: seen.append(r))
    svc.start()
    try:
        b1 = chess.Board()
        svc.analyze(b1)
        time.sleep(0.5)
        b2 = chess.Board(SMOTHERED)
        svc.analyze(b2)
        deadline = time.time() + 10
        while time.time() < deadline and not any(r.key == position_key(b2) for r in seen):
            time.sleep(0.05)
        assert any(r.key == position_key(b2) for r in seen)
    finally:
        svc.stop()


def test_cache_keeps_deeper():
    from chessvision.engine.types import PositionAnalysis

    c = AnalysisCache(capacity=2)
    c.put(PositionAnalysis("f", "k", depth=20))
    c.put(PositionAnalysis("f", "k", depth=10))
    assert c.get("k").depth == 20
    c.put(PositionAnalysis("f", "a", depth=1))
    c.put(PositionAnalysis("f", "b", depth=1))
    assert c.get("k") is None  # вытеснено LRU


def test_review_marks_brilliant_and_blunder(stockfish_path):
    reviewer = GameReviewer(stockfish_path, time_per_move=0.2, depth=14, threads=2, hash_mb=64)
    board = chess.Board(SMOTHERED)
    moves = []
    for san in ("Qg8+", "Rxg8", "Nf7#"):
        mv = board.parse_san(san)
        moves.append(mv)
        board.push(mv)
    review = reviewer.review(SMOTHERED, moves, result="1-0")
    assert review.moves[0].quality == "brilliant", review.moves[0]
    assert review.moves[1].quality == "forced"

    board = chess.Board()
    moves = []
    for san in ("f3", "e5", "g4", "Qh4#"):
        mv = board.parse_san(san)
        moves.append(mv)
        board.push(mv)
    review = reviewer.review(chess.STARTING_FEN, moves, result="0-1")
    g4 = review.moves[2]
    assert g4.quality == "blunder"
    assert review.moves[3].quality in ("best", "great", "brilliant")
    assert review.white.accuracy < review.black.accuracy

    # сериализация и отчёт
    restored = GameReview.from_dict(review.to_dict())
    assert restored.moves[2].san == "g4"
    md = render_markdown(restored, chess.WHITE, {"White": "W", "Black": "B"})
    assert "g4" in md and "Зевок" in md
    facts = build_facts(restored, chess.WHITE)
    assert any(k["move"].startswith("2. g4") for k in facts["key_mistakes"])
    assert "Qh4" in allowed_moves(restored)
