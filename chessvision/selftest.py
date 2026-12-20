"""Проверка установки: всё ли попало в сборку и запускается ли на этом компьютере.

    ChessVision.exe --self-test отчёт.json

Код возврата 0 — всё исправно. Настройки, партии и ключи пользователя не изменяются.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import chess


def _recognition() -> str:
    from .vision.recognizer import BoardRecognizer
    from .vision.synthetic import render_board, render_screen

    board = chess.Board()
    rec = BoardRecognizer(stable_frames=1)
    res = rec.process(render_screen(render_board(board.piece_map(), 480, "green", True)))
    assert res.calibrated and res.placement == board.piece_map(), res.status
    return f"начальная позиция прочитана за {res.time_ms:.0f} мс, встроенных наборов: {len(rec.classifier.sets) - 1}"


def _net() -> str:
    import numpy as np

    from .vision.piece_net import INPUT, PieceNet

    p = PieceNet().probabilities(np.zeros((64, 6, INPUT, INPUT), np.float32))
    assert p.shape == (64, 13) and np.allclose(p.sum(1), 1, atol=1e-3)
    return "модель загружена"


def _openings() -> str:
    from .training.openings import default_book

    info = default_book().classify(["e2e4", "e7e5", "f2f4"])
    assert info.opening and info.opening.family == "King's Gambit"
    return f"линий в базе: {len(default_book().lines)}"


def _engine() -> str:
    import chess.engine

    from .config import find_stockfish
    from .engine.service import analyse_sync, open_engine

    path = find_stockfish()
    assert path, "Stockfish не найден"
    engine = open_engine(path)
    try:
        a = analyse_sync(engine, chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), chess.engine.Limit(depth=8))
        assert a.best and a.best.pv[0].uci() == "a1a8"
        return f"{engine.id.get('name', '?')} — {path}"
    finally:
        engine.quit()


def _credentials() -> str:
    from .secret_store import SERVICE, WindowsCredentialStore

    store = WindowsCredentialStore(f"{SERVICE}-selftest")
    try:
        store.set("openai", "проверка")
        assert store.get("openai") == "проверка"
    finally:
        store.delete("openai")
    return "запись, чтение и удаление работают"


def _llm() -> str:
    from .config import LLMSettings
    from .llm.providers import make_provider

    provider = make_provider(LLMSettings(provider="anthropic", api_key="self-test"))  # запросов не делает
    assert provider is not None
    return "клиент Anthropic доступен"


def _window() -> str:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from .config import Settings
    from .controller import AppController
    from .ui.main_window import MainWindow
    from .ui.theme import ICON, QSS

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyleSheet(QSS)
    settings = Settings()
    settings.save = lambda path=None: None  # type: ignore[method-assign]  # настройки пользователя не трогаем
    with tempfile.TemporaryDirectory() as folder:
        ctrl = AppController(settings, data_dir=Path(folder))
        win = MainWindow(ctrl)
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        win.show()
        for i in range(win.stack.count()):
            win.go(i)
            app.processEvents()
        shot = win.grab()
        win.close()
        assert shot.width() > 1000 and ICON.exists()
    return f"страниц: {win.stack.count()}"


CHECKS: dict[str, Callable[[], str]] = {
    "распознавание": _recognition,
    "нейросеть": _net,
    "дебюты": _openings,
    "Stockfish": _engine,
    "хранение ключей": _credentials,
    "AI-тренер": _llm,
    "окно": _window,
}


def run(report: str) -> int:
    from . import __version__

    out: dict[str, object] = {"version": __version__, "frozen": bool(getattr(sys, "frozen", False)), "executable": sys.executable}
    checks: dict[str, dict[str, object]] = {}
    for name, fn in CHECKS.items():
        t0 = time.perf_counter()
        try:
            checks[name] = {"ok": True, "info": fn()}
        except Exception as exc:  # noqa: BLE001 — отчёт нужен и при сбое
            checks[name] = {"ok": False, "info": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}
        checks[name]["seconds"] = round(time.perf_counter() - t0, 2)
    ok = all(c["ok"] for c in checks.values())
    out.update(ok=ok, checks=checks)
    Path(report).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if ok else 1
