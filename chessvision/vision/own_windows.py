"""Закрашивание окон самого ChessVision на захваченном кадре.

Приложение показывает собственную доску. Если его окно попадает в область захвата,
детектор принимал эту доску за доску сайта и калибровался по чужим фигурам.
То же относится к окнам второй запущенной копии приложения. Свёрнутое или закрытое
окно ещё долю секунды дорисовывается анимацией Windows, поэтому маска снимается с задержкой.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

STEP = 24  # шаг проверки видимости, пикселей
REFRESH = 0.4  # как часто пересчитывать маску, секунд
FILL = 96
LINGER = 0.8  # анимация сворачивания/закрытия окна, секунд
TITLE = "ChessVision AI"  # начало заголовка главного окна


class OwnWindowMask:
    def __init__(self) -> None:
        self._key: tuple[int, int, int, int] | None = None
        self._time = 0.0
        self._cells: list[tuple[int, int, int, int]] = []
        self._covered = 0.0
        self._shown: dict[int, float] = {}  # окно → когда последний раз было на экране
        self._rects: dict[int, tuple[int, int, int, int]] = {}

    def prime(self) -> None:
        """Запоминает окна до первого кадра: окно могут свернуть сразу после запуска захвата."""
        if sys.platform == "win32":
            self._visible_cells(0, 0, 1, 1)

    def apply(self, frame: np.ndarray, left: int, top: int) -> float:
        """Закрашивает видимые части окон процесса; возвращает закрытую долю кадра."""
        if sys.platform != "win32":
            return 0.0
        h, w = frame.shape[:2]
        key, now = (left, top, w, h), time.monotonic()
        if key != self._key or now - self._time > REFRESH:
            self._key, self._time = key, now
            self._cells = self._visible_cells(left, top, w, h)
            self._covered = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in self._cells) / max(1, w * h)
        for x0, y0, x1, y1 in self._cells:
            frame[y0:y1, x0:x1] = FILL
        return self._covered

    def _visible_cells(self, left: int, top: int, w: int, h: int) -> list[tuple[int, int, int, int]]:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.WindowFromPoint.restype = wintypes.HWND
        pids = {os.getpid()}
        now = time.monotonic()

        def owner(hwnd: int) -> int:
            out = wintypes.DWORD()
            user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(out))
            return out.value

        windows: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _l):  # noqa: ANN001, ANN202
            if hwnd:
                windows.append(hwnd)
                title, cls = ctypes.create_unicode_buffer(64), ctypes.create_unicode_buffer(64)
                user32.GetWindowTextW(wintypes.HWND(hwnd), title, 64)
                if title.value.startswith(TITLE):
                    user32.GetClassNameW(wintypes.HWND(hwnd), cls, 64)
                    if cls.value.startswith("Qt"):  # не вкладка браузера с похожим заголовком
                        pids.add(owner(hwnd))
            return True

        user32.EnumWindows(visit, 0)

        def clip(r: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
            x0, y0, x1, y1 = max(0, r[0] - left), max(0, r[1] - top), min(w, r[2] - left), min(h, r[3] - top)
            return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

        rects: list[tuple[int, int, int, int]] = []
        visible: set[int] = set()
        for hwnd in windows:
            handle = wintypes.HWND(hwnd)
            if owner(hwnd) not in pids or not user32.IsWindowVisible(handle) or user32.IsIconic(handle):
                continue
            rc = wintypes.RECT()
            if user32.GetWindowRect(handle, ctypes.byref(rc)):
                visible.add(hwnd)
                self._shown[hwnd], self._rects[hwnd] = now, (rc.left, rc.top, rc.right, rc.bottom)
                r = clip(self._rects[hwnd])
                if r is not None:
                    rects.append(r)
        fading: list[tuple[int, int, int, int]] = []
        for hwnd, seen in list(self._shown.items()):
            if hwnd in visible:
                continue
            if now - seen > LINGER + REFRESH:
                del self._shown[hwnd], self._rects[hwnd]
            elif (r := clip(self._rects[hwnd])) is not None:
                fading.append(r)
        cells: list[tuple[int, int, int, int]] = []
        for rx0, ry0, rx1, ry1 in rects:
            for y0 in range(ry0, ry1, STEP):
                y1 = min(ry1, y0 + STEP)
                run: int | None = None
                for x0 in range(rx0, rx1, STEP):
                    pt = wintypes.POINT(left + (x0 + min(rx1, x0 + STEP)) // 2, top + (y0 + y1) // 2)
                    hwnd = user32.WindowFromPoint(pt)
                    if hwnd and owner(hwnd) in pids:  # окно действительно сверху, а не под браузером
                        run = x0 if run is None else run
                    elif run is not None:
                        cells.append((run, y0, x0, y1))
                        run = None
                if run is not None:
                    cells.append((run, y0, rx1, y1))
        return cells + fading
