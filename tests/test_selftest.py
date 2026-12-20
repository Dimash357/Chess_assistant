"""Самопроверка установки: ею сборка проверяет, что в неё попали все файлы."""

import json

import pytest

from chessvision import selftest


@pytest.mark.engine
def test_everything_is_in_place(qapp, tmp_path, stockfish_path, monkeypatch):
    pytest.importorskip("ctypes.wintypes")
    monkeypatch.delitem(selftest.CHECKS, "AI-тренер")  # пакет anthropic необязателен
    sheet = qapp.styleSheet()
    report = tmp_path / "отчёт.json"
    code = selftest.run(str(report))
    qapp.setStyleSheet(sheet)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert code == 0 and data["ok"], data


def test_failure_is_reported(tmp_path, monkeypatch):
    def broken() -> str:
        raise FileNotFoundError("нет файла")

    monkeypatch.setattr(selftest, "CHECKS", {"часть": broken})
    report = tmp_path / "r.json"
    assert selftest.run(str(report)) == 1
    assert "нет файла" in json.loads(report.read_text(encoding="utf-8"))["checks"]["часть"]["info"]
