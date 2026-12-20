"""Автоматический поиск шахматной доски на изображении экрана.

Алгоритм:
1. Кандидаты — почти квадратные контуры (Canny + морфология), всё изображение целиком и
   места наибольшего сходства с шахматным узором 8×8 на разных масштабах (этот способ не
   зависит от того, что примыкает к доске снаружи).
2. Каждый кандидат уточняется подбором регулярной сетки 9×9 линий по профилям
   градиента (точные границы клеток, даже если вокруг доски рамка/координаты).
3. Кандидаты ранжируются по «шахматной» метрике: углы клеток (почти всегда фон)
   должны образовывать два чётко разделённых класса цветов в шахматном порядке.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

MIN_BOARD_PX = 96


@dataclass(frozen=True)
class BoardLocation:
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


def cell_corner_colors(board: np.ndarray, inset: float = 0.08, patch: float = 0.12) -> np.ndarray:
    """Медианный цвет углов каждой клетки (8×8×4×3) — оценка цвета фона клеток."""
    h, w = board.shape[:2]
    ch, cw = h / 8.0, w / 8.0
    out = np.zeros((8, 8, 4, 3), dtype=np.float32)
    pi, pp = max(1, int(cw * inset)), max(2, int(cw * patch))
    for r in range(8):
        for c in range(8):
            y0, x0 = int(r * ch), int(c * cw)
            y1, x1 = int((r + 1) * ch), int((c + 1) * cw)
            patches = (
                board[y0 + pi : y0 + pi + pp, x0 + pi : x0 + pi + pp],
                board[y0 + pi : y0 + pi + pp, x1 - pi - pp : x1 - pi],
                board[y1 - pi - pp : y1 - pi, x0 + pi : x0 + pi + pp],
                board[y1 - pi - pp : y1 - pi, x1 - pi - pp : x1 - pi],
            )
            for k, p in enumerate(patches):
                if p.size:
                    out[r, c, k] = np.median(p.reshape(-1, 3), axis=0)
    return out


def _edges_alternate(cell: np.ndarray, odd: np.ndarray, ma: np.ndarray, mb: np.ndarray) -> bool:
    """Чередуются ли цвета в крайних рядах и вертикалях.

    Сетка, съехавшая на целую клетку, захватывает полосу одноцветной страницы, а остальные
    7 вертикалей из 8 у неё по-прежнему шахматные — общая оценка такую ошибку не замечает.
    """
    axis = mb - ma
    t = (cell - ma) @ axis / float(axis @ axis)  # 0 — цвет чётных клеток, 1 — нечётных
    lines = ((t[0], odd[0]), (t[7], odd[7]), (t[:, 0], odd[:, 0]), (t[:, 7], odd[:, 7]))
    return all(np.median(v[o]) - np.median(v[~o]) > 0.3 for v, o in lines)


def checkerboard_score(board: np.ndarray) -> float:
    """0..∞: насколько изображение похоже на шахматную доску (≥ 2.5 — уверенно)."""
    if board.shape[0] < 32 or board.shape[1] < 32:
        return 0.0
    corners = cell_corner_colors(board)
    cell = np.median(corners, axis=2)  # 8×8×3
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    a, b = cell[~parity], cell[parity]
    ma, mb = np.median(a, axis=0), np.median(b, axis=0)
    sep = float(np.linalg.norm(ma - mb))
    if sep < 12:
        return 0.0
    if not _edges_alternate(cell, parity, ma, mb):
        return 0.0
    da = np.linalg.norm(a - ma, axis=1)
    db = np.linalg.norm(b - mb, axis=1)
    # доля клеток, цвет которых ближе к «своему» классу
    consistent = (np.sum(da < sep / 2) + np.sum(db < sep / 2)) / 64.0
    spread = float(np.median(np.concatenate([da, db]))) + 4.0
    # дополнительно: внутри одной клетки углы должны быть одного цвета
    intra = float(np.median(np.linalg.norm(corners - cell[:, :, None, :], axis=3))) + 4.0
    return consistent**3 * sep / (spread + intra) * 2.0


def _edge_profile(gray: np.ndarray, axis: int) -> np.ndarray:
    if axis == 0:  # вертикальные линии → профиль по x
        g = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        return g.sum(axis=0)
    g = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    return g.sum(axis=1)


def _fit_grid_1d(profile: np.ndarray, approx_start: float, approx_size: float) -> tuple[float, float]:
    """Подбирает начало и шаг сетки из 9 линий, максимизируя сумму профиля на линиях."""
    n = len(profile)
    prof = np.convolve(profile, np.ones(3) / 3.0, mode="same")
    best = (-1.0, approx_start, approx_size / 8.0)
    step0 = approx_size / 8.0
    inner = np.arange(1, 8, dtype=np.float32)  # 7 внутренних линий сетки
    for step in np.linspace(step0 * 0.92, step0 * 1.08, 33):
        lo = int(max(0, approx_start - step * 0.45))
        hi = int(min(n - step * 8 - 1, approx_start + step * 0.45))
        if hi < lo:
            continue
        starts = np.arange(lo, hi + 1, dtype=np.float32)
        idx = (starts[:, None] + inner[None, :] * step).astype(np.int32)
        vals = prof[np.clip(idx, 0, n - 1)].sum(axis=1)
        k = int(np.argmax(vals))
        if vals[k] > best[0]:
            best = (float(vals[k]), float(starts[k]), float(step))
    return best[1], best[2] * 8


def refine_rect(gray: np.ndarray, x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    H, W = gray.shape
    pad = int(max(w, h) * 0.12)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    roi = gray[y0:y1, x0:x1]
    sx, sw = _fit_grid_1d(_edge_profile(roi, 0), x - x0, w)
    sy, sh = _fit_grid_1d(_edge_profile(roi, 1), y - y0, h)
    return int(round(x0 + sx)), int(round(y0 + sy)), int(round(sw)), int(round(sh))


def refine_square(img: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Точная подгонка сетки: общая для обеих осей сторона клетки, доли пикселя.

    Ошибка в 2–3 пикселя на всей доске уже заметно сдвигает фигуры в крайних
    клетках относительно шаблонов, поэтому после грубого поиска сетка уточняется.
    """
    x, y, w, h = rect
    H, W = img.shape[:2]
    side = (w + h) / 2.0
    pad = int(side * 0.03) + 4
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    roi = img[y0:y1, x0:x1].astype(np.float32)
    profiles = []
    for axis in (1, 0):
        d = np.abs(np.diff(roi, axis=axis)).max(axis=2)  # граница между пикселями i и i+1
        d = np.minimum(d, 40.0)  # резкие контуры фигур не должны перевешивать линии сетки
        profiles.append(d.mean(axis=0 if axis == 1 else 1))
    lines = np.arange(9, dtype=np.float32)
    weights = np.array([0.5, 1, 1, 1, 1, 1, 1, 1, 0.5], dtype=np.float32)
    span = np.arange(-pad + 0.0, pad + 0.01, 0.25, dtype=np.float32)
    best: tuple[float, float, float, float] | None = None
    # грубый поиск ошибается в размере до 2 %; сдвиг сетки даже на пиксель портит сравнение тонких линий
    for cell in np.arange(side / 8 * 0.972, side / 8 * 1.028, 0.02):
        total, starts = 0.0, []
        for prof, origin in zip(profiles, (x - x0, y - y0)):
            pos = (origin + span)[:, None] + lines[None, :] * cell - 1.0  # граница i|i+1 имеет координату i+1
            vals = np.interp(pos.ravel(), np.arange(len(prof)), prof, left=0.0, right=0.0).reshape(pos.shape) @ weights
            k = int(np.argmax(vals))
            total += float(vals[k])
            starts.append(float(origin + span[k]))
        if best is None or total > best[0]:
            best = (total, starts[0], starts[1], float(cell * 8))
    assert best is not None
    _, sx, sy, size = best
    left, top = int(round(x0 + sx)), int(round(y0 + sy))
    right, bottom = int(round(x0 + sx + size)), int(round(y0 + sy + size))
    left, top = max(0, left), max(0, top)
    return left, top, min(W, right) - left, min(H, bottom) - top


def _candidates(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    rects: list[tuple[int, int, int, int]] = [(0, 0, W, H)]
    for lo, hi in ((20, 60), (40, 120)):
        edges = cv2.Canny(gray, lo, hi)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < MIN_BOARD_PX or h < MIN_BOARD_PX:
                continue
            if not 0.85 <= w / h <= 1.18:
                continue
            if cv2.contourArea(cnt) < 0.5 * w * h and len(cnt) < 4:
                continue
            rects.append((x, y, w, h))
    # убираем почти дубликаты
    uniq: list[tuple[int, int, int, int]] = []
    for r in sorted(rects, key=lambda r: -r[2] * r[3]):
        if all(max(abs(r[i] - u[i]) for i in range(4)) > 6 for u in uniq):
            uniq.append(r)
    return uniq[:16]


def _pattern_candidates(gray: np.ndarray, count: int = 4) -> list[tuple[int, int, int, int]]:
    """Корреляция с шахматным узором. Клетка приводится к 4 пикселям, поэтому поиск дешёвый."""
    H, W = gray.shape
    px = 4
    kernel = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(np.float32).repeat(px, 0).repeat(px, 1)
    src = gray
    found: list[tuple[float, tuple[int, int, int, int]]] = []
    cell = max(MIN_BOARD_PX / 8, min(H, W) / 8 / 14)
    while cell <= min(H, W) / 8:
        scale = px / cell
        small = cv2.resize(src, (max(1, round(W * scale)), max(1, round(H * scale))), interpolation=cv2.INTER_AREA)
        if min(small.shape) >= 8 * px:
            resp = np.abs(cv2.matchTemplate(small.astype(np.float32), kernel, cv2.TM_CCOEFF_NORMED))
            _, value, _, (x, y) = cv2.minMaxLoc(np.nan_to_num(resp, posinf=0.0, neginf=0.0))
            side = int(round(cell * 8))
            found.append((float(value), (min(int(x / scale), W - side), min(int(y / scale), H - side), side, side)))
        cell *= 1.035
    out: list[tuple[int, int, int, int]] = []
    for value, rect in sorted(found, reverse=True):
        if value < 0.3 or len(out) >= count:
            break
        if all(max(abs(a - b) for a, b in zip(rect, u)) > 0.03 * rect[2] for u in out):
            out.append(rect)
    return out


def detect_board(img: np.ndarray, min_score: float = 1.2) -> BoardLocation | None:
    """Ищет доску на изображении BGR. Возвращает None, если доска не найдена."""
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    best: BoardLocation | None = None
    for x, y, w, h in _candidates(img) + _pattern_candidates(gray):
        side = int((w + h) / 2)
        for rx, ry, rw, rh in {(x, y, side, side), refine_rect(gray, x, y, side, side)}:
            if rw < MIN_BOARD_PX or rh < MIN_BOARD_PX or rx < 0 or ry < 0 or rx + rw > W or ry + rh > H:
                continue
            crop = img[ry : ry + rh, rx : rx + rw]
            score = checkerboard_score(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
            # при равенстве предпочитаем больший размер (вся доска, а не её часть)
            score *= 1.0 + 0.02 * (rw / max(W, H))
            if best is None or score > best.score:
                best = BoardLocation(rx, ry, rw, rh, score)
    if best is None or best.score < min_score:
        return None
    rx, ry, rw, rh = refine_square(img, best.rect)
    score = checkerboard_score(cv2.resize(img[ry : ry + rh, rx : rx + rw], (256, 256), interpolation=cv2.INTER_AREA))
    if score >= 0.8 * best.score:  # уточнение не должно испортить найденную доску
        return BoardLocation(rx, ry, rw, rh, score)
    return best


def verify_location(img: np.ndarray, loc: BoardLocation, min_score: float = 1.2) -> float:
    """Быстрая проверка, что доска всё ещё на прежнем месте (без полного поиска)."""
    H, W = img.shape[:2]
    if loc.x + loc.w > W or loc.y + loc.h > H:
        return 0.0
    crop = img[loc.y : loc.y + loc.h, loc.x : loc.x + loc.w]
    return checkerboard_score(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
