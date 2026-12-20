"""Захват области экрана через MSS."""

from __future__ import annotations

import logging
import threading

import numpy as np

from .own_windows import OwnWindowMask

log = logging.getLogger(__name__)


class ScreenCapture:
    """Захват прямоугольной области экрана в BGR (numpy).

    Экземпляр MSS создаётся лениво в потоке, который вызывает :meth:`grab`
    (MSS на Windows привязан к потоку, где был создан).
    """

    def __init__(self, region: tuple[int, int, int, int] | None = None, monitor: int = 1) -> None:
        self.region = region
        self.monitor = monitor
        self._local = threading.local()
        self._own = OwnWindowMask()
        self._own.prime()
        self.covered = 0.0  # доля области, закрытая окнами самого приложения

    def _sct(self):  # noqa: ANN202 — тип mss зависит от платформы
        sct = getattr(self._local, "sct", None)
        if sct is None:
            import mss

            sct = getattr(mss, "MSS", mss.mss)()
            self._local.sct = sct
        return sct

    def monitor_rect(self) -> tuple[int, int, int, int]:
        mons = self._sct().monitors
        m = mons[self.monitor] if 0 <= self.monitor < len(mons) else mons[0]
        return m["left"], m["top"], m["width"], m["height"]

    def grab(self) -> np.ndarray:
        if self.region is not None:
            left, top, width, height = self.region
        else:
            left, top, width, height = self.monitor_rect()
        shot = self._sct().grab({"left": left, "top": top, "width": width, "height": height})
        arr = np.asarray(shot, dtype=np.uint8)  # BGRA
        frame = np.ascontiguousarray(arr[:, :, :3])
        # собственная доска приложения не должна попасть в распознавание
        self.covered = self._own.apply(frame, left, top)
        return frame

    def close(self) -> None:
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:  # noqa: BLE001
                pass
            self._local.sct = None
