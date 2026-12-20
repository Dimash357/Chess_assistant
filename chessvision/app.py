"""Точка входа приложения."""

from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chessvision", description="ChessVision AI — шахматный помощник")
    parser.add_argument("--demo", action="store_true", help="сразу запустить демо-режим (синтетическая доска)")
    parser.add_argument("--debug", action="store_true", help="подробное логирование")
    parser.add_argument("--self-test", metavar="ФАЙЛ", help="проверить установку, записать отчёт в JSON и выйти")
    args = parser.parse_args(argv)

    from .logging_setup import setup_logging

    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    log = logging.getLogger("chessvision")
    if args.self_test:
        from .selftest import run

        return run(args.self_test)

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import APP_NAME
    from .config import Settings
    from .controller import AppController
    from .ui.main_window import MainWindow
    from .ui.theme import ICON, QSS

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(QSS)
    app.setWindowIcon(QIcon(str(ICON)))

    def excepthook(exc_type, exc, tb):  # noqa: ANN001
        log.error("Необработанное исключение", exc_info=(exc_type, exc, tb))
        QMessageBox.critical(None, APP_NAME, f"Непредвиденная ошибка: {exc}\nПодробности в журнале.")

    sys.excepthook = excepthook

    settings = Settings.load()
    ctrl = AppController(settings)
    win = MainWindow(ctrl)
    app.aboutToQuit.connect(ctrl.shutdown)  # потоки движка и захвата останавливаются при любом выходе
    win.show()
    if not ctrl.engine_ready:
        win.statusBar().showMessage("Stockfish не найден — укажите путь в Настройках (анализ недоступен)")
    if args.demo:
        ctrl.start_capture(demo=True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
