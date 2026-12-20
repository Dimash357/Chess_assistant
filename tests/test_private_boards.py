"""Проверка на личных снимках (см. tests/data/README.md). В репозитории их нет, поэтому обычно пропускается."""

import json
import os
from pathlib import Path

import chess
import cv2
import pytest

from chessvision.vision.recognizer import BoardRecognizer

FOLDER = os.environ.get("CHESSVISION_PRIVATE_BOARDS")
pytestmark = pytest.mark.skipif(not FOLDER, reason="не задана папка CHESSVISION_PRIVATE_BOARDS")


def test_private_boards_are_right_or_refused():
    folder = Path(FOLDER)
    right, refused, wrong = 0, [], []
    for t in json.loads((folder / "truth.json").read_text(encoding="utf-8")):
        res = BoardRecognizer(stable_frames=1).process(cv2.imread(str(folder / t["file"])))
        if not res.calibrated or not res.plausible:
            refused.append(t["file"])
        elif res.placement == chess.Board(t["fen"]).piece_map():
            right += 1
        else:
            wrong.append(t["file"])
    print(f"\nверно {right}, отказ {len(refused)}: {refused}, неверно: {wrong}")
    assert not wrong
