import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("CHESSVISION_HOME", tempfile.mkdtemp(prefix="chessvision_test_"))

from chessvision import secret_store  # noqa: E402
from chessvision.config import find_stockfish  # noqa: E402

STOCKFISH = find_stockfish()


@pytest.fixture(autouse=True)
def memory_secrets():
    """Тесты не видят и не меняют настоящие ключи пользователя."""
    store = secret_store.MemoryStore()
    secret_store.use_store(store)
    yield store
    secret_store.use_store(None)


@pytest.fixture(scope="session")
def stockfish_path() -> str:
    if not STOCKFISH:
        if os.environ.get("CHESSVISION_REQUIRE_ENGINE"):  # в CI пропуск половины тестов выглядел бы как успех
            pytest.fail("Stockfish не найден, а тесты движка обязательны")
        pytest.skip("Stockfish не найден")
    return STOCKFISH
