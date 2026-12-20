import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CHESSVISION_HOME", tempfile.mkdtemp(prefix="chessvision_test_"))

from chessvision.config import find_stockfish  # noqa: E402

STOCKFISH = find_stockfish()


@pytest.fixture(scope="session")
def stockfish_path() -> str:
    if not STOCKFISH:
        pytest.skip("Stockfish не найден")
    return STOCKFISH
