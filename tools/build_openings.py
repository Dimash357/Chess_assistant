"""Собирает chessvision/training/data/openings.tsv.gz из базы lichess-org/chess-openings (CC0).

    git clone https://github.com/lichess-org/chess-openings
    python tools/build_openings.py chess-openings
"""

from __future__ import annotations

import gzip
import io
import sys
from pathlib import Path

import chess
import chess.pgn

OUT = Path(__file__).resolve().parent.parent / "chessvision" / "training" / "data" / "openings.tsv.gz"


def main(folder: str) -> None:
    rows: list[tuple[str, str, str]] = []
    for part in "abcde":
        for line in (Path(folder) / f"{part}.tsv").read_text(encoding="utf-8").splitlines()[1:]:
            eco, name, pgn = line.split("\t")
            game = chess.pgn.read_game(io.StringIO(pgn))
            assert game is not None and not game.errors, line
            rows.append((eco, name, " ".join(m.uci() for m in game.mainline_moves())))
    text = "".join("\t".join(r) + "\n" for r in rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(gzip.compress(text.encode("utf-8"), 9, mtime=0))
    print(f"{len(rows)} линий, {OUT.stat().st_size // 1024} КБ")


if __name__ == "__main__":
    main(sys.argv[1])
