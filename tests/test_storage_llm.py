import chess
import pytest

from chessvision.analysis.review import build_review
from chessvision.config import LLMSettings, Settings
from chessvision.engine.types import PositionAnalysis
from chessvision.llm.coach import Coach, extract_moves, normalize_san, validate_text
from chessvision.llm.providers import LLMError, make_provider
from chessvision.storage.db import Database


def fake_review():
    """Разбор без движка: анализ без линий (оценка 0) — достаточно для структуры."""
    b = chess.Board()
    moves = []
    for san in ("e4", "e5", "Nf3"):
        mv = b.parse_san(san)
        moves.append(mv)
        b.push(mv)
    boards = [chess.Board()]
    tmp = chess.Board()
    for mv in moves:
        tmp.push(mv)
        boards.append(tmp.copy())
    analyses = [PositionAnalysis(x.fen(), x.fen()) for x in boards]
    return build_review(chess.STARTING_FEN, moves, analyses, result="*")


# ------------------------------------------------------------------ SQLite
def test_database_roundtrip(tmp_path):
    db = Database(tmp_path / "g.sqlite")
    gid = db.add_game(start_fen=chess.STARTING_FEN, moves_uci=["e2e4", "e7e5"], pgn="1. e4 e5 *", white="Я", black="Бот")
    review = fake_review().to_dict()
    db.save_review(gid, review, "white", coach_md="# ok")
    row = db.get_game(gid)
    assert row.moves_uci == ["e2e4", "e7e5"]
    assert row.reviewed and row.coach_md == "# ok"
    assert row.review()["moves"][0]["san"] == "e4"
    db.update_result(gid, "1-0", "1. e4 e5 1-0")
    st = db.stats()
    assert st["games"] == 1 and st["reviewed"] == 1 and st["wins"] == 1
    assert len(db.list_games()) == 1
    db.delete_game(gid)
    assert db.get_game(gid) is None
    db.close()


def test_settings_roundtrip(tmp_path):
    s = Settings()
    s.capture.region = (1, 2, 300, 300)
    s.engine.multipv = 4
    s.save(tmp_path / "s.json")
    s2 = Settings.load(tmp_path / "s.json")
    assert s2.capture.region == (1, 2, 300, 300)
    assert s2.engine.multipv == 4
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert Settings.load(tmp_path / "bad.json").engine.multipv == 3


# ------------------------------------------------------------------ валидация LLM
@pytest.mark.parametrize(
    "token,norm",
    [("Nf3+", "Nf3"), ("Кf3", "Nf3"), ("Крe2", "Ke2"), ("Фxd5#", "Qxd5"), ("e8=Ф", "e8=Q"), ("0-0", "O-O"), ("exd5", "exd5")],
)
def test_normalize(token, norm):
    assert normalize_san(token) == norm


def test_extract_moves_ignores_plain_squares():
    text = "Пешка на e4 сильна. Лучше было 12. d4 и затем Nf3, а не Qh5+."
    assert extract_moves(text) == ["Nf3", "Qh5", "d4"]


def test_validate_removes_invented_variations():
    text = (
        "## Ошибки\n"
        "Ход Nf3 был хорош. Но вместо этого стоило играть Bb5 с идеей Bxc6. Это общий принцип развития.\n"
        "Как говорят, конь на краю доски стоит плохо."
    )
    res = validate_text(text, {"Nf3", "e4"})
    assert "Bb5" not in res.text
    assert "Nf3 был хорош" in res.text
    assert "конь на краю" in res.text  # слово «Как» не принимается за ход
    assert len(res.removed) == 1


class FakeProvider:
    name = "fake"

    def __init__(self, text):
        self.text = text
        self.prompts = []

    def complete(self, system, user):
        self.prompts.append((system, user))
        if isinstance(self.text, Exception):
            raise self.text
        return self.text


def test_coach_uses_llm_and_falls_back():
    review = fake_review()
    good = "## Общая оценка партии\n" + "Вы сыграли 2. Nf3 — естественное развитие. " * 10
    res = Coach(FakeProvider(good)).explain(review, chess.WHITE)
    assert res.used_llm and "Nf3" in res.markdown

    lying = "## Общая оценка\n" + "Нужно было играть Qxf7# с матом. " * 10
    res = Coach(FakeProvider(lying)).explain(review, chess.WHITE)
    assert not res.used_llm and "отклонён" in res.note

    res = Coach(FakeProvider(LLMError("offline"))).explain(review, chess.WHITE)
    assert not res.used_llm and "недоступна" in res.note

    res = Coach(None).explain(review, chess.WHITE)
    assert not res.used_llm and res.markdown.startswith("# Разбор партии")


def test_coach_prompt_contains_only_facts():
    fp = FakeProvider("x")
    Coach(fp).explain(fake_review(), chess.WHITE)
    system, user = fp.prompts[0]
    assert "ТОЛЬКО ходы" in system
    assert user.startswith("Факты анализа партии (JSON)")


def test_make_provider():
    assert make_provider(LLMSettings(provider="none")) is None
    assert make_provider(LLMSettings(provider="ollama")).name == "ollama"
    assert make_provider(LLMSettings(provider="openai", base_url="http://localhost:1234/v1")).name == "openai"
    with pytest.raises(LLMError):
        make_provider(LLMSettings(provider="???"))


def test_ollama_unreachable_raises_llm_error():
    p = make_provider(LLMSettings(provider="ollama", base_url="http://127.0.0.1:9", timeout=1))
    with pytest.raises(LLMError):
        p.complete("s", "u")
