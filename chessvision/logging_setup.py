"""Настройка логирования: консоль + ротируемый файл."""

from __future__ import annotations

import logging
import logging.handlers
import sys

from .config import app_data_dir


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if getattr(root, "_chessvision_configured", False):
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s")
    if sys.stderr is not None:  # у установленной версии нет консоли
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
    try:
        log_dir = app_data_dir() / "logs"
        log_dir.mkdir(exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_dir / "chessvision.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        root.warning("Файловый лог недоступен")
    root._chessvision_configured = True  # type: ignore[attr-defined]
