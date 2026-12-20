"""Хранение тренировок в той же базе SQLite, что и партии."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

from ..storage.db import Database
from .openings import MoveStat
from .puzzles import Puzzle
from .srs import MASTERED_DAYS, Card, Grade, review

SCHEMA = """
CREATE TABLE IF NOT EXISTS puzzles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    game_id INTEGER,
    fen_key TEXT NOT NULL UNIQUE,
    data_json TEXT NOT NULL,
    repeats INTEGER NOT NULL DEFAULT 1,
    due TEXT NOT NULL,
    interval REAL NOT NULL DEFAULT 0,
    ease REAL NOT NULL DEFAULT 2.5,
    reps INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_puzzles_due ON puzzles(due);
CREATE TABLE IF NOT EXISTS puzzle_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    puzzle_id INTEGER NOT NULL,
    correct INTEGER NOT NULL,
    grade TEXT NOT NULL,
    seconds REAL NOT NULL,
    themes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS puzzle_scans (game_id INTEGER PRIMARY KEY, at TEXT NOT NULL, found INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS opening_moves (
    color TEXT NOT NULL, pos TEXT NOT NULL, uci TEXT NOT NULL,
    seen INTEGER NOT NULL DEFAULT 0, wrong INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (color, pos, uci)
);
CREATE TABLE IF NOT EXISTS opening_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL, grp TEXT NOT NULL, color TEXT NOT NULL,
    line TEXT NOT NULL, moves INTEGER NOT NULL, errors INTEGER NOT NULL
);
"""


@dataclass
class Stored:
    puzzle: Puzzle
    card: Card
    repeats: int  # сколько раз та же ошибка встретилась в партиях


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


class TrainingStore:
    def __init__(self, db: Database) -> None:
        self.db = db
        with db.transaction() as c:
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    c.execute(statement)

    # ------------------------------------------------------------------ задачи
    def add_puzzles(self, game_id: int, puzzles: list[Puzzle], now: datetime | None = None) -> int:
        """Сохраняет задачи партии. Повторённая ошибка не дублируется, а возвращается в очередь."""
        now = now or datetime.now()
        added = 0
        with self.db.transaction() as c:
            first = c.execute("SELECT 1 FROM puzzle_scans WHERE game_id=?", (game_id,)).fetchone() is None
            for p in puzzles:
                key = " ".join(p.fen.split()[:4])
                old = c.execute("SELECT id, game_id FROM puzzles WHERE fen_key=?", (key,)).fetchone()
                if old is None:
                    c.execute(
                        "INSERT INTO puzzles(created_at, game_id, fen_key, data_json, due) VALUES (?,?,?,?,?)",
                        (_iso(now), game_id, key, json.dumps(p.to_dict(), ensure_ascii=False), _iso(now)),
                    )
                    added += 1
                elif old["game_id"] != game_id and first:
                    c.execute("UPDATE puzzles SET repeats=repeats+1, due=?, interval=0, reps=0 WHERE id=?", (_iso(now), old["id"]))
            c.execute("INSERT OR REPLACE INTO puzzle_scans(game_id, at, found) VALUES (?,?,?)", (game_id, _iso(now), len(puzzles)))
        return added

    def unscanned_games(self) -> list[int]:
        """Разобранные партии, из которых задачи ещё не собраны."""
        with self.db.transaction() as c:
            rows = c.execute(
                "SELECT id FROM games WHERE review_json IS NOT NULL AND id NOT IN (SELECT game_id FROM puzzle_scans) ORDER BY id DESC"
            ).fetchall()
        return [r["id"] for r in rows]

    @staticmethod
    def _stored(r: Any) -> Stored:
        p = Puzzle.from_dict(json.loads(r["data_json"]))
        p.id, p.game_id = r["id"], r["game_id"]
        card = Card(datetime.fromisoformat(r["due"]), r["interval"], r["ease"], r["reps"], r["lapses"])
        return Stored(p, card, r["repeats"])

    def get(self, puzzle_id: int) -> Stored | None:
        with self.db.transaction() as c:
            r = c.execute("SELECT * FROM puzzles WHERE id=?", (puzzle_id,)).fetchone()
        return self._stored(r) if r else None

    def next_puzzle(self, now: datetime | None = None, theme: str = "", exclude: int | None = None) -> Stored | None:
        """Следующая задача, срок которой подошёл: сначала забытые и просроченные, затем новые."""
        now = now or datetime.now()
        with self.db.transaction() as c:
            rows = c.execute(
                "SELECT * FROM puzzles WHERE due<=? ORDER BY (lapses>0) DESC, (reps>0) DESC, repeats DESC, due, id", (_iso(now),)
            ).fetchall()
        items = [s for s in map(self._stored, rows) if not theme or theme in s.puzzle.themes]
        rest = [s for s in items if s.puzzle.id != exclude]
        return (rest or items or [None])[0]

    def next_due(self) -> datetime | None:
        with self.db.transaction() as c:
            r = c.execute("SELECT MIN(due) d FROM puzzles").fetchone()
        return datetime.fromisoformat(r["d"]) if r["d"] else None

    def answer(self, puzzle_id: int, grade: Grade, seconds: float, now: datetime | None = None) -> Card:
        now = now or datetime.now()
        stored = self.get(puzzle_id)
        if stored is None:
            raise KeyError(puzzle_id)
        card = review(stored.card, grade, now)
        with self.db.transaction() as c:
            c.execute(
                "UPDATE puzzles SET due=?, interval=?, ease=?, reps=?, lapses=? WHERE id=?",
                (_iso(card.due), card.interval, card.ease, card.reps, card.lapses, puzzle_id),
            )
            c.execute(
                "INSERT INTO puzzle_attempts(at, puzzle_id, correct, grade, seconds, themes) VALUES (?,?,?,?,?,?)",
                (_iso(now), puzzle_id, int(grade is not Grade.AGAIN), grade.value, round(seconds, 1), ",".join(stored.puzzle.themes)),
            )
        return card

    def delete_puzzle(self, puzzle_id: int) -> None:
        with self.db.transaction() as c:
            c.execute("DELETE FROM puzzles WHERE id=?", (puzzle_id,))

    def themes(self) -> dict[str, int]:
        with self.db.transaction() as c:
            rows = c.execute("SELECT data_json FROM puzzles").fetchall()
        count: dict[str, int] = {}
        for r in rows:
            for t in json.loads(r["data_json"])["themes"]:
                count[t] = count.get(t, 0) + 1
        return dict(sorted(count.items(), key=lambda kv: -kv[1]))

    # ------------------------------------------------------------------ дебюты
    def opening_stats(self, color: str) -> dict[tuple[str, str], MoveStat]:
        with self.db.transaction() as c:
            rows = c.execute("SELECT pos, uci, seen, wrong FROM opening_moves WHERE color=?", (color,)).fetchall()
        return {(r["pos"], r["uci"]): MoveStat(r["seen"], r["wrong"]) for r in rows}

    def save_opening_run(
        self,
        group: str,
        color: str,
        line: str,
        moves: int,
        errors: int,
        stats: dict[tuple[str, str], MoveStat],
        now: datetime | None = None,
    ) -> None:
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO opening_runs(at, grp, color, line, moves, errors) VALUES (?,?,?,?,?,?)",
                (_iso(now or datetime.now()), group, color, line, moves, errors),
            )
            c.executemany(
                "INSERT OR REPLACE INTO opening_moves(color, pos, uci, seen, wrong) VALUES (?,?,?,?,?)",
                [(color, pos, uci, st.seen, st.wrong) for (pos, uci), st in stats.items()],
            )

    def opening_runs(self) -> list[dict[str, Any]]:
        """Итоги по дебютам: сколько раз пройден и сколько было ошибок."""
        with self.db.transaction() as c:
            rows = c.execute(
                "SELECT grp, color, COUNT(*) runs, SUM(moves) moves, SUM(errors) errors, COUNT(DISTINCT line) lines, MAX(at) last"
                " FROM opening_runs GROUP BY grp, color ORDER BY last DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ прогресс
    def progress(self, now: datetime | None = None, weeks: int = 8) -> dict[str, Any]:
        now = now or datetime.now()
        with self.db.transaction() as c:

            def count(sql: str, *args: Any) -> int:
                return c.execute(f"SELECT COUNT(*) FROM puzzles {sql}", args).fetchone()[0]

            total = count("")
            due = count("WHERE due<=?", _iso(now))
            fresh = count("WHERE id NOT IN (SELECT puzzle_id FROM puzzle_attempts)")
            mastered = count("WHERE interval>=?", MASTERED_DAYS)
            attempts = c.execute("SELECT at, correct, themes FROM puzzle_attempts ORDER BY at").fetchall()
            runs = c.execute("SELECT at FROM opening_runs").fetchall()
        start = now.date() - timedelta(days=now.weekday() + 7 * (weeks - 1))
        by_week: list[tuple[date, int, int]] = []
        for w in range(weeks):
            lo, hi = start + timedelta(days=7 * w), start + timedelta(days=7 * (w + 1))
            rows = [r for r in attempts if lo <= date.fromisoformat(r["at"][:10]) < hi]
            by_week.append((lo, len(rows), sum(r["correct"] for r in rows)))
        themes: dict[str, list[int]] = {}
        for r in attempts:
            for t in filter(None, r["themes"].split(",")):
                themes.setdefault(t, []).append(r["correct"])
        days = {date.fromisoformat(r["at"][:10]) for r in [*attempts, *runs]}
        day, streak = now.date(), 0
        if day not in days:  # сегодня ещё не занимались — серия не прервана
            day -= timedelta(days=1)
        while day in days:
            streak, day = streak + 1, day - timedelta(days=1)
        return {
            "total": total,
            "due": due,
            "new": fresh,
            "mastered": mastered,
            "attempts": len(attempts),
            "correct": sum(r["correct"] for r in attempts),
            "weeks": by_week,
            "themes": {t: (sum(v), len(v)) for t, v in themes.items()},
            "streak": streak,
        }
