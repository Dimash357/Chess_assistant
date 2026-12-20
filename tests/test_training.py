"""Тренажёр: повторение, дебюты, задачи из ошибок, хранение, слабые стороны."""

import random
from datetime import datetime, timedelta

import chess
import pytest

from chessvision.analysis.review import GameReview, GameReviewer, MoveReview, SideSummary
from chessvision.storage.db import Database
from chessvision.training.openings import OpeningDrill, default_book, in_group, move_idea, name_ru
from chessvision.training.profile import MIN_GAMES, build_profile
from chessvision.training.puzzles import MAX_ANSWERS, Attempt, Puzzle, PuzzleBuilder, Step
from chessvision.training.srs import AGAIN_DELAY, Card, Grade, auto_grade, review
from chessvision.training.store import TrainingStore

NOW = datetime(2026, 3, 4, 12, 0)


def moves(text: str) -> list[chess.Move]:
    b = chess.Board()
    for s in text.split():
        b.push_san(s)
    return list(b.move_stack)


# ------------------------------------------------------------------ интервальное повторение
def test_intervals_grow_and_errors_reset():
    card, days = Card(due=NOW), []
    t = NOW
    for _ in range(6):
        card = review(card, Grade.GOOD, t)
        assert card.due == t + timedelta(days=card.interval)
        days.append(card.interval)
        t = card.due
    assert days[0] == 1 and all(b > a for a, b in zip(days, days[1:]))
    assert card.mastered
    failed = review(card, Grade.AGAIN, t)
    assert failed.due == t + AGAIN_DELAY and failed.lapses == 1 and failed.reps == 0 and not failed.mastered
    assert failed.ease < card.ease
    assert review(failed, Grade.AGAIN, t).lapses == 1  # повторный промах сразу — то же забывание


def test_grades_order_and_bounds():
    for reps in (0, 1, 4):
        card = Card(due=NOW, interval=[0, 1, 30][min(reps, 2)], reps=reps)
        hard, good, easy = (review(card, g, NOW).interval for g in (Grade.HARD, Grade.GOOD, Grade.EASY))
        assert hard <= good < easy
        assert reps == 0 or hard > card.interval
    card = Card(due=NOW)
    for _ in range(60):
        card = review(card, Grade.EASY, NOW)
    assert card.interval == 365
    for _ in range(60):
        card = review(card, Grade.AGAIN, NOW)
    assert card.ease >= 1.3


def test_auto_grade():
    assert auto_grade(False, False, 1) is Grade.AGAIN
    assert auto_grade(True, True, 1) is Grade.HARD
    assert auto_grade(True, False, 3) is Grade.EASY
    assert auto_grade(True, False, 60) is Grade.GOOD


# ------------------------------------------------------------------ дебюты
@pytest.mark.parametrize(
    "text, eco, family, gambit",
    [
        ("e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "B90", "Sicilian Defense", None),
        ("e4 e5 f4 exf4", "C33", "King's Gambit", "King's Gambit Accepted"),
        ("e4 e5 Nf3 Nc6 Bc4 Bc5 b4", "C51", "Italian Game", "Italian Game: Evans Gambit"),
        ("d4 d5 c4 e6", "D30", "Queen's Gambit", "Queen's Gambit Declined"),
        ("e4 e6 d4 d5", "C00", "French Defense", None),
        ("d4 Nf6 c4 c5 d5 b5", "A57", "Benko Gambit", "Benko Gambit"),
    ],
)
def test_openings_are_recognized(text, eco, family, gambit):
    info = default_book().classify(moves(text))
    assert info.opening.eco == eco and info.opening.family == family
    assert (info.gambit.name if info.gambit else None) == gambit
    assert info.left_book is None and info.title


def test_opening_by_transposition_and_after_leaving_book():
    book = default_book()
    straight = book.classify(moves("d4 d5 c4 e6 Nc3 Nf6")).opening
    other = book.classify(moves("c4 Nf6 Nc3 e6 d4 d5")).opening
    assert straight.name == other.name
    info = book.classify(moves("e4 e5 Nf3 Nc6 Bc4 a5 a3 h6 h3"))
    assert info.opening.family == "Italian Game" and info.left_book == 5
    assert book.classify([], "8/8/8/4k3/8/4K3/4P3/8 w - - 0 1").opening is None


def test_book_is_consistent():
    book = default_book()
    assert len(book.lines) > 3000
    for line in book.lines[::25]:
        info = book.classify(line.moves)
        assert info.opening is not None and info.left_book is None, line.name
    assert in_group("King's Gambit Accepted: Bishop's Gambit", "King's Gambit")
    assert not in_group("Italian Gamez", "Italian Game")


def test_russian_names():
    assert name_ru("Sicilian Defense: Najdorf Variation, English Attack") == "Сицилианская защита: вариант Найдорфа, English Attack"
    assert name_ru("Italian Game: Evans Gambit Accepted") == "Итальянская партия: гамбит Эванса (принятый)"
    assert name_ru("Amar Opening") == "Amar Opening"  # устоявшегося названия нет — остаётся как в базе


def test_move_ideas_are_true_for_the_position():
    b = chess.Board()
    assert "центр" in move_idea(b, chess.Move.from_uci("e2e4"))
    assert "коня" in move_idea(b, chess.Move.from_uci("g1f3"))
    assert move_idea(b, chess.Move.from_uci("a2a3")) == ""
    b = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 6 5")
    assert "короля" in move_idea(b, chess.Move.from_uci("e1g1"))


def run_drill(drill: OpeningDrill, rng: random.Random) -> tuple[str, ...]:
    while not drill.finished:
        if drill.my_turn:
            drill.play(chess.Move.from_uci(rng.choice(sorted(drill.options()))))
        else:
            drill.reply()
    return tuple(m.uci() for m in drill.board.move_stack)


def test_drill_stays_in_the_opening_and_varies_replies():
    book = default_book()
    rng = random.Random(1)
    lines, stats = set(), {}
    for _ in range(25):
        drill = OpeningDrill(book, "Italian Game", chess.WHITE, stats=stats, rng=rng)
        line = run_drill(drill, rng)
        assert drill.opening is not None and in_group(drill.opening.name, "Italian Game"), drill.opening
        lines.add(line)
    assert len(lines) >= 12  # соперник и линии меняются
    assert sum(s.seen for s in stats.values()) > 50


def test_drill_prefers_unseen_and_failed_replies():
    book = default_book()
    start = OpeningDrill(book, "Sicilian Defense", chess.WHITE)
    for san in ("e4",):
        start.play(start.board.parse_san(san))
    first = start.reply()
    assert first.uci() == "c7c5"  # других ответов в сицилианской нет
    start.play(start.board.parse_san("Nf3"))
    before = start.board.copy()
    options = start.options()
    assert len(options) >= 4
    counts = {u: 0 for u in options}
    stats: dict = {}
    for i in range(40):
        d = OpeningDrill(book, "Sicilian Defense", chess.WHITE, stats=stats, rng=random.Random(i))
        d.board = before.copy()
        counts[d.reply().uci()] += 1
    assert sum(1 for v in counts.values() if v) >= 4
    # ошибка после определённого ответа: он встречается заметно чаще
    from chessvision.engine.types import position_key

    target = min(options, key=options.get)
    for u in options:
        stats[(position_key(before), u)] = type(next(iter(stats.values())))(seen=10)
    d = OpeningDrill(book, "Sicilian Defense", chess.WHITE, stats=stats)
    d.board = before.copy()
    d.board.push_uci(target)
    for _ in range(40):
        d.blame()
    assert d.errors == 40
    hits = 0
    for i in range(60):
        d = OpeningDrill(book, "Sicilian Defense", chess.WHITE, stats={k: type(v)(v.seen, v.wrong) for k, v in stats.items()}, rng=random.Random(i))
        d.board = before.copy()
        hits += d.reply().uci() == target
    assert hits > 30


def test_drill_tells_other_openings_from_unknown_moves():
    d = OpeningDrill(default_book(), "Ruy Lopez", chess.WHITE)
    d.play(d.board.parse_san("e4"))
    d.reply()
    d.play(d.board.parse_san("Nf3"))
    while not d.finished and d.board.ply() < 4:
        d.reply()
    if d.board.peek().uci() == "b8c6":
        other = d.check(d.board.parse_san("Bc4"))
        assert other.kind == "other" and other.opening.family == "Italian Game"
        assert d.check(d.board.parse_san("Bb5")).kind == "group"
        assert d.check(d.board.parse_san("Rg1")).kind == "unknown"
        with pytest.raises(ValueError):
            d.play(d.board.parse_san("Bc4"))
    with pytest.raises(ValueError):
        OpeningDrill(default_book(), "Нет такого", chess.WHITE)


def test_drill_as_black():
    rng = random.Random(3)
    d = OpeningDrill(default_book(), "Caro-Kann Defense", chess.BLACK, rng=rng)
    assert not d.my_turn
    run_drill(d, rng)
    assert d.played >= 1 and d.opening.family == "Caro-Kann Defense"


# ------------------------------------------------------------------ задачи
def sample_puzzle(fen="6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", best="a1a8", themes=("mate",)) -> Puzzle:
    b = chess.Board(fen)
    return Puzzle(
        fen=fen, color="white", played="g1f1", played_san="Kf1", themes=list(themes), phase="endgame", loss=40.0,
        steps=[Step(fen, [best], best, b.san(chess.Move.from_uci(best)))], explanation=["Ra8# — мат."],
    )  # fmt: skip


def test_attempt_single_and_multi_step():
    a = Attempt(sample_puzzle())
    assert not a.is_right(chess.Move.from_uci("a1a7"))
    with pytest.raises(ValueError):
        a.play(chess.Move.from_uci("a1a7"))
    assert a.play(chess.Move.from_uci("a1a8")) is None and a.solved

    fen = "6k1/5ppp/8/8/8/8/5PPP/1R4K1 w - - 0 1"
    b = chess.Board(fen)
    b.push_uci("b1b7")
    b.push_uci("g8f8")
    p = sample_puzzle(fen, "b1b7")
    p.steps[0].accept.append("b1b5")
    p.steps[0].reply, p.steps[0].reply_san = "g8f8", "Kf8"
    p.steps.append(Step(b.fen(), ["b7b8"], "b7b8", "Rb8+"))
    a = Attempt(p)
    text, sq = a.hint()
    assert "мат" in text and sq is None
    assert a.hint()[1] == chess.B1
    assert a.play(chess.Move.from_uci("b1b7")) == chess.Move.from_uci("g8f8") and not a.solved
    assert a.board.fen() == b.fen()
    a.play(chess.Move.from_uci("b7b8"))
    assert a.solved
    a = Attempt(p)
    a.play(chess.Move.from_uci("b1b5"))  # второй верный ход: задача решена, чужое продолжение не показываем
    assert a.solved
    assert Attempt(p).is_right(chess.Move.from_uci("b1b8"))  # мат всегда верен, даже если его нет в ответах


@pytest.mark.engine
def test_puzzles_from_a_real_blunder(stockfish_path):
    # 4. Qxf7# был возможен, но белые сыграли 4. d3
    game = moves("e4 e5 Qh5 Nc6 Bc4 Nf6 d3 g6 Qh3 d5")
    rv = GameReviewer(stockfish_path, time_per_move=0.1, depth=12).review(chess.STARTING_FEN, game)
    white = PuzzleBuilder(stockfish_path, time_limit=0.2).build(rv, chess.WHITE, 7, default_book())
    mate = next(p for p in white if p.played_san == "d3")
    assert mate.steps[0].best == "h5f7" and mate.themes[0] == "mate" and len(mate.steps) == 1
    assert mate.game_id == 7 and mate.loss > 30
    text = " ".join(mate.explanation)
    assert "Qxf7#" in text and "d3" in text and "мат" in text
    black = PuzzleBuilder(stockfish_path, time_limit=0.2).build(rv, chess.BLACK, 7)
    # 3… Nf6?? пропускает мат, но защит было несколько (g6, Qe7, Qf6): однозначной задачи из этого не выходит
    assert any(m.san == "Nf6" and m.win_loss > 30 for m in rv.moves) and all(p.played_san != "Nf6" for p in black)
    for p in white + black:
        assert 1 <= len(p.steps[0].accept) <= MAX_ANSWERS
        assert p.played not in p.steps[0].accept
        # решение проигрывается по шагам до конца и состоит из легальных ходов
        a = Attempt(Puzzle.from_dict(p.to_dict()))
        while not a.solved:
            assert a.board.fen() == a.current.fen
            a.play(chess.Move.from_uci(a.current.best))


@pytest.mark.engine
def test_good_moves_do_not_become_puzzles(stockfish_path):
    game = moves("e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6")
    rv = GameReviewer(stockfish_path, time_per_move=0.05, depth=10).review(chess.STARTING_FEN, game)
    assert PuzzleBuilder(stockfish_path).build(rv, chess.WHITE, 1) == []
    # ложная ошибка, которую глубокий анализ не подтверждает, отбрасывается
    m = next(x for x in rv.moves if x.san == "Nf3")
    m.win_loss, m.best_uci = 25.0, "d2d4"
    assert PuzzleBuilder(stockfish_path, time_limit=0.2).build(rv, chess.WHITE, 1) == []


def test_cancelled_builder_returns_none(stockfish_path):
    b = PuzzleBuilder(stockfish_path)
    b.cancelled.set()
    rv = GameReview(chess.STARTING_FEN, [fake_move(0, 30.0)], SideSummary(), SideSummary())
    assert b.build(rv, chess.WHITE, 1) is None


# ------------------------------------------------------------------ хранение
@pytest.fixture
def store(tmp_path):
    db = Database(tmp_path / "t.sqlite")
    yield TrainingStore(db)
    db.close()


def test_store_schedules_puzzles(store):
    a, b = sample_puzzle(), sample_puzzle("7k/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", themes=("fork",))
    assert store.add_puzzles(1, [a, b], NOW) == 2
    assert store.add_puzzles(1, [a, b], NOW) == 0  # повторный разбор той же партии не плодит копий
    first = store.next_puzzle(NOW)
    assert first.puzzle.steps[0].best == "a1a8" and first.repeats == 1
    assert store.next_puzzle(NOW, theme="fork").puzzle.themes == ["fork"]
    assert store.next_puzzle(NOW, theme="pin") is None
    assert store.next_puzzle(NOW, exclude=first.puzzle.id).puzzle.id != first.puzzle.id

    card = store.answer(first.puzzle.id, Grade.GOOD, 12, NOW)
    assert card.due == NOW + timedelta(days=1)
    other = store.next_puzzle(NOW)
    assert other.puzzle.id != first.puzzle.id
    store.answer(other.puzzle.id, Grade.AGAIN, 30, NOW)
    assert store.next_puzzle(NOW) is None
    assert store.next_due() == NOW + AGAIN_DELAY
    assert store.next_puzzle(NOW + AGAIN_DELAY).puzzle.id == other.puzzle.id
    assert store.themes() == {"mate": 1, "fork": 1}


def test_repeated_mistake_returns_to_the_queue(store):
    p = sample_puzzle()
    store.add_puzzles(1, [p], NOW)
    pid = store.next_puzzle(NOW).puzzle.id
    for _ in range(3):
        store.answer(pid, Grade.GOOD, 5, NOW)
    assert store.next_puzzle(NOW) is None
    assert store.add_puzzles(2, [p], NOW) == 0
    again = store.next_puzzle(NOW)
    assert again.puzzle.id == pid and again.repeats == 2 and again.card.reps == 0
    store.add_puzzles(2, [p], NOW)
    assert store.get(pid).repeats == 2  # повторный разбор партии 2 не считается новой ошибкой


def test_progress_counts_weeks_and_streak(store):
    store.add_puzzles(1, [sample_puzzle()], NOW)
    pid = store.next_puzzle(NOW).puzzle.id
    for days, grade in ((9, Grade.AGAIN), (2, Grade.GOOD), (1, Grade.GOOD)):
        store.answer(pid, grade, 10, NOW - timedelta(days=days))
    pr = store.progress(NOW)
    assert (pr["total"], pr["attempts"], pr["correct"], pr["new"]) == (1, 3, 2, 0)
    assert pr["streak"] == 2  # сегодня ещё не занимались — серия не прервана
    assert [(n, ok) for _, n, ok in pr["weeks"]][-2:] == [(1, 0), (2, 2)]
    assert pr["themes"] == {"mate": (2, 3)}
    store.save_opening_run("Italian Game", "white", "C50", 5, 1, {}, NOW)
    assert store.progress(NOW)["streak"] == 3


def test_opening_memory_survives_restart(store):
    book, stats = default_book(), store.opening_stats("white")
    d = OpeningDrill(book, "Italian Game", chess.WHITE, stats=stats, rng=random.Random(0))
    run_drill(d, random.Random(0))
    d.blame()
    store.save_opening_run("Italian Game", "white", "линия", d.played, d.errors, d.stats, NOW)
    back = store.opening_stats("white")
    assert back == d.stats and store.opening_stats("black") == {}
    run = store.opening_runs()[0]
    assert (run["grp"], run["runs"], run["errors"]) == ("Italian Game", 1, 1)


def test_unscanned_games(store):
    gid = store.db.add_game(start_fen=chess.STARTING_FEN, moves_uci=["e2e4"], pgn="1. e4 *")
    assert store.unscanned_games() == []  # ещё не разобрана
    rv = GameReview(chess.STARTING_FEN, [], SideSummary(), SideSummary())
    store.db.save_review(gid, rv.to_dict(), "white")
    assert store.unscanned_games() == [gid]
    store.add_puzzles(gid, [], NOW)
    assert store.unscanned_games() == []


def test_old_database_gets_new_tables(tmp_path):
    path = tmp_path / "old.sqlite"
    db = Database(path)
    db.add_game(start_fen=chess.STARTING_FEN, moves_uci=["e2e4"], pgn="1. e4 *")
    db.close()
    db = Database(path)
    assert TrainingStore(db).progress(NOW)["total"] == 0 and len(db.list_games()) == 1
    db.close()


# ------------------------------------------------------------------ слабые стороны
def fake_move(ply: int, loss: float, best_kinds=(), kinds=(), phase="middlegame", uci="e2e4", fen=chess.STARTING_FEN, reply=()) -> MoveReview:
    return MoveReview(
        ply=ply, move_number=ply // 2 + 1, color="white" if ply % 2 == 0 else "black", uci=uci, san="e4", fen_before=fen, phase=phase,
        eval_before="0", eval_after="0", cp_before=0, cp_after=0, win_before=50, win_after=50 - loss, win_loss=loss, accuracy=90,
        quality="blunder" if loss >= 20 else "best", best_uci="d2d4", best_san="d4", best_pv_san=["d4"], best_eval="0",
        motif_kinds=list(kinds), best_motif_kinds=list(best_kinds), reply_pv_san=list(reply),
    )  # fmt: skip


def fake_game(white_moves: list[dict], accuracy=80.0) -> GameReview:
    ms = []
    for i, kw in enumerate(white_moves):
        ms.append(fake_move(2 * i, **kw))
        ms.append(fake_move(2 * i + 1, 0.0))
    blunders = sum(1 for kw in white_moves if kw["loss"] >= 20)
    return GameReview(chess.STARTING_FEN, ms, SideSummary(accuracy=accuracy, counts={"blunder": blunders}), SideSummary(accuracy=70.0))


def test_profile_needs_enough_games():
    g = fake_game([{"loss": 30.0, "best_kinds": ["fork"]}] * 5)
    p = build_profile([(g, chess.WHITE, "0-1")] * (MIN_GAMES - 1))
    assert not p.enough and p.weaknesses == [] and p.strengths == []


def test_profile_ranks_weaknesses_by_lost_chances():
    g = fake_game(
        [{"loss": 30.0, "best_kinds": ["fork"]}, {"loss": 6.0, "best_kinds": ["pin"]}]
        + [{"loss": 0.0, "kinds": ["wins_material"]}] * 3
        + [{"loss": 0.0, "phase": "endgame"}] * 6
    )
    p = build_profile([(g, chess.WHITE, "0-1")] * 4)
    tactics = [w for w in p.weaknesses if w.group == "тактика"]
    assert [w.key for w in tactics] == ["fork", "pin"]
    assert tactics[0].lost == 30 and tactics[0].events == 4 and "4 из 4" in tactics[0].detail and tactics[0].theme == "fork"
    assert all(w.advice for w in p.weaknesses)
    assert any(w.group == "фаза" and w.key == "middlegame" for w in p.weaknesses)
    assert any("Выигрыш материала" in s for s in p.strengths)


def test_profile_sees_missed_replies():
    # 1. f3 e5 2. g4?? Qh4#: лучший ход белых тактикой не был, но ответ соперника — мат
    b = chess.Board()
    for s in ("f3", "e5"):
        b.push_san(s)
    blunder = {"loss": 60.0, "uci": "g2g4", "fen": b.fen(), "reply": ["Qh4#"]}
    p = build_profile([(fake_game([blunder]), chess.WHITE, "0-1")] * 3)
    assert p.weaknesses[0].key == "defense" and p.weaknesses[0].theme == "defense"


def test_profile_trend_and_color():
    weak, strong = fake_game([{"loss": 30.0}] * 2, 60.0), fake_game([{"loss": 0.0}] * 2, 90.0)
    p = build_profile([(weak, chess.WHITE, "0-1")] * 4 + [(strong, chess.WHITE, "1-0")] * 4)
    assert p.trend_games == 4 and p.trend[0] == ("Точность, %", 60.0, 90.0) and p.trend[1][1:] == (2.0, 0.0)
    p = build_profile([(strong, chess.WHITE, "*")] * 3 + [(strong, chess.BLACK, "*")] * 3)
    assert any(w.key == "black" and "90%" in w.detail and "70%" in w.detail for w in p.weaknesses)


def test_profile_by_openings():
    game = moves("e4 e5 Nf3 Nc6 Bc4 Bc5")
    b, ms = chess.Board(), []
    for i, mv in enumerate(game):
        ms.append(fake_move(i, 15.0 if i == 4 else 0.0, uci=mv.uci(), fen=b.fen(), phase="opening"))
        b.push(mv)
    rv = GameReview(chess.STARTING_FEN, ms, SideSummary(accuracy=80.0), SideSummary(accuracy=80.0))
    p = build_profile([(rv, chess.WHITE, r) for r in ("1-0", "0-1", "1/2-1/2", "*")], default_book())
    rec = p.openings[0]
    assert (rec.name, rec.games, rec.finished, rec.score) == ("Italian Game", 4, 3, 1.5)
    weak = next(w for w in p.weaknesses if w.group == "дебют")
    assert weak.opening == "Italian Game" and weak.lost == 15 and "Итальянская" in weak.title
