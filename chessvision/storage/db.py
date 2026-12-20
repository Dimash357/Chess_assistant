"""SQLite-хранилище партий, разборов и статистики."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'training',
    white TEXT, black TEXT,
    user_color TEXT NOT NULL DEFAULT 'white',
    result TEXT NOT NULL DEFAULT '*',
    start_fen TEXT NOT NULL,
    moves_uci TEXT NOT NULL,
    pgn TEXT NOT NULL,
    ply_count INTEGER NOT NULL DEFAULT 0,
    accuracy REAL,
    opponent_accuracy REAL,
    acpl REAL,
    blunders INTEGER, mistakes INTEGER, inaccuracies INTEGER, brilliants INTEGER,
    review_json TEXT,
    coach_md TEXT
);
CREATE INDEX IF NOT EXISTS idx_games_created ON games(created_at);
"""


@dataclass
class GameRow:
    id: int
    created_at: str
    mode: str
    white: str
    black: str
    user_color: str
    result: str
    start_fen: str
    moves_uci: list[str]
    pgn: str
    ply_count: int
    accuracy: float | None
    opponent_accuracy: float | None
    acpl: float | None
    blunders: int | None
    mistakes: int | None
    inaccuracies: int | None
    brilliants: int | None
    review_json: str | None
    coach_md: str | None

    @property
    def reviewed(self) -> bool:
        return self.review_json is not None

    def review(self) -> dict[str, Any] | None:
        return json.loads(self.review_json) if self.review_json else None


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Соединение для других модулей: запись целиком сохраняется или целиком откатывается."""
        with self._lock, self._conn:
            yield self._conn

    def add_game(
        self,
        *,
        start_fen: str,
        moves_uci: list[str],
        pgn: str,
        result: str = "*",
        mode: str = "training",
        white: str = "?",
        black: str = "?",
        user_color: str = "white",
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO games(created_at, mode, white, black, user_color, result, start_fen, moves_uci, pgn, ply_count)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now().isoformat(timespec="seconds"),
                    mode,
                    white,
                    black,
                    user_color,
                    result,
                    start_fen,
                    " ".join(moves_uci),
                    pgn,
                    len(moves_uci),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def save_review(self, game_id: int, review: dict[str, Any], user_color: str, coach_md: str = "") -> None:
        side = review["white"] if user_color == "white" else review["black"]
        opp = review["black"] if user_color == "white" else review["white"]
        counts = side.get("counts", {})
        with self._lock:
            self._conn.execute(
                "UPDATE games SET accuracy=?, opponent_accuracy=?, acpl=?, blunders=?, mistakes=?, inaccuracies=?,"
                " brilliants=?, review_json=?, coach_md=?, result=COALESCE(NULLIF(?, '*'), result) WHERE id=?",
                (
                    side.get("accuracy"),
                    opp.get("accuracy"),
                    side.get("acpl"),
                    counts.get("blunder", 0),
                    counts.get("mistake", 0) + counts.get("miss", 0),
                    counts.get("inaccuracy", 0),
                    counts.get("brilliant", 0),
                    json.dumps(review, ensure_ascii=False),
                    coach_md,
                    review.get("result", "*"),
                    game_id,
                ),
            )
            self._conn.commit()

    def update_result(self, game_id: int, result: str, pgn: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE games SET result=?, pgn=? WHERE id=?", (result, pgn, game_id))
            self._conn.commit()

    def delete_game(self, game_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM games WHERE id=?", (game_id,))
            self._conn.commit()

    def _row(self, r: sqlite3.Row) -> GameRow:
        d = dict(r)
        d["moves_uci"] = d["moves_uci"].split() if d["moves_uci"] else []
        return GameRow(**d)

    def get_game(self, game_id: int) -> GameRow | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM games WHERE id=?", (game_id,)).fetchone()
        return self._row(r) if r else None

    def list_games(self, limit: int = 500) -> list[GameRow]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM games ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        """Агрегированная статистика качества игры пользователя."""
        with self._lock:
            agg = self._conn.execute(
                "SELECT COUNT(*) n, AVG(accuracy) acc, AVG(acpl) acpl, SUM(blunders) bl, SUM(mistakes) mi,"
                " SUM(inaccuracies) ina, SUM(brilliants) br, SUM(ply_count) plies FROM games WHERE review_json IS NOT NULL"
            ).fetchone()
            total = self._conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            results = self._conn.execute("SELECT user_color, result FROM games").fetchall()
            trend = self._conn.execute(
                "SELECT id, created_at, accuracy FROM games WHERE accuracy IS NOT NULL ORDER BY id DESC LIMIT 30"
            ).fetchall()
            reviews = self._conn.execute(
                "SELECT review_json, user_color FROM games WHERE review_json IS NOT NULL ORDER BY id DESC LIMIT 100"
            ).fetchall()
        wins = draws = losses = 0
        for r in results:
            res, color = r["result"], r["user_color"]
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and color == "white") or (res == "0-1" and color == "black"):
                wins += 1
            elif res in ("1-0", "0-1"):
                losses += 1
        phase_acc: dict[str, list[float]] = {}
        motif_misses: dict[str, int] = {}
        for r in reviews:
            data = json.loads(r["review_json"])
            side = data["white"] if r["user_color"] == "white" else data["black"]
            for ph, acc in side.get("phase_accuracy", {}).items():
                phase_acc.setdefault(ph, []).append(acc)
            for m in data.get("moves", []):
                if m["color"] == r["user_color"] and m["win_loss"] >= 5:
                    for k in m.get("best_motif_kinds", []):
                        motif_misses[k] = motif_misses.get(k, 0) + 1
        return {
            "games": total,
            "reviewed": agg["n"] or 0,
            "accuracy": round(agg["acc"], 1) if agg["acc"] is not None else None,
            "acpl": round(agg["acpl"], 1) if agg["acpl"] is not None else None,
            "blunders": agg["bl"] or 0,
            "mistakes": agg["mi"] or 0,
            "inaccuracies": agg["ina"] or 0,
            "brilliants": agg["br"] or 0,
            "moves": (agg["plies"] or 0) // 2,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "trend": [(r["id"], r["created_at"], r["accuracy"]) for r in reversed(trend)],
            "phase_accuracy": {k: round(sum(v) / len(v), 1) for k, v in phase_acc.items()},
            "missed_motifs": dict(sorted(motif_misses.items(), key=lambda kv: -kv[1])),
        }
