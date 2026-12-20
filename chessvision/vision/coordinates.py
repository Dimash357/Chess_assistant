"""Ориентация доски по подписям горизонталей (цифры 1–8 внутри крайних клеток).

Сравнивается вся колонка из восьми цифр сразу, поэтому отдельные цифры могут быть
закрыты фигурой или почти сливаться с полем.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CELL = 64
PATCH = 26  # область подписи в углу клетки (при клетке CELL)
GLYPH = (12, 18)  # ширина, высота нормализованной цифры
DIGITS_PATH = Path(__file__).resolve().parent / "data" / "digits.npz"
MIN_MARGIN = 1.0  # суммарный перевес корреляции по колонке

_digits: np.ndarray | None = None


def _templates() -> np.ndarray:
    global _digits
    if _digits is None:
        with np.load(DIGITS_PATH) as d:
            _digits = d["digits"].astype(np.float32)  # 8×H×W, уже центрированы и нормированы
    return _digits


def normalise(glyph: np.ndarray) -> np.ndarray:
    g = glyph.astype(np.float32)
    g = g - g.mean()
    return g / max(float(np.linalg.norm(g)), 1e-6)


def extract_glyph(patch: np.ndarray) -> np.ndarray | None:
    """Вырезает цифру из угла клетки, приводит к размеру GLYPH с сохранением пропорций."""
    p = patch.astype(np.float32)
    bg = np.median(np.concatenate([p[:3].reshape(-1, 3), p[:, :3].reshape(-1, 3)]), axis=0)
    diff = np.linalg.norm(p - bg, axis=2)
    inner = diff.copy()
    inner[:2], inner[:, :2] = 0, 0  # граница клетки
    peak = float(np.percentile(inner, 97))
    if peak < 14:
        return None
    ink = (inner > 0.5 * peak).astype(np.uint8)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    best = None
    for j in range(1, num):
        x, y, w, h, area = stats[j]
        touches = x + w >= patch.shape[1] or y + h >= patch.shape[0]  # это уже фигура, а не подпись
        if touches or not (9 <= h <= 22 and 2 <= w <= 16 and w <= 1.1 * h) or area < 12:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    crop = np.where(lab[y : y + h, x : x + w] > 0, np.minimum(diff[y : y + h, x : x + w] / peak, 1.0), 0).astype(np.float32)
    gw, gh = GLYPH
    nw = int(np.clip(round(w * gh / h), 1, gw))
    crop = cv2.resize(crop, (nw, gh), interpolation=cv2.INTER_AREA)
    out = np.zeros((gh, gw), dtype=np.float32)
    x0 = (gw - nw) // 2
    out[:, x0 : x0 + nw] = crop
    return out


def rank_glyphs(board_img: np.ndarray, right: bool = False) -> list[np.ndarray | None]:
    img = cv2.resize(board_img, (CELL * 8, CELL * 8), interpolation=cv2.INTER_AREA if board_img.shape[0] > CELL * 8 else cv2.INTER_CUBIC)
    out = []
    for r in range(8):
        cell = img[r * CELL : r * CELL + PATCH, CELL * 7 : CELL * 8] if right else img[r * CELL : r * CELL + PATCH, :CELL]
        patch = cell[:, -PATCH:][:, ::-1] if right else cell[:, :PATCH]
        g = extract_glyph(patch)
        out.append(g[:, ::-1] if g is not None and right else g)
    return out


def orientation_from_ranks(board_img: np.ndarray) -> bool | None:
    """True — белые снизу, False — чёрные снизу, None — подписей нет или они не читаются."""
    digits = _templates()
    best: tuple[float, bool] | None = None
    for right in (False, True):
        white, black, n = 0.0, 0.0, 0
        for r, g in enumerate(rank_glyphs(board_img, right)):
            if g is None:
                continue
            v = normalise(g)
            white += float((v * digits[7 - r]).sum())
            black += float((v * digits[r]).sum())
            n += 1
        # верный порядок на реальных досках даёт 0.38–0.95 на цифру, обратный — не больше 0.30
        if n < 3 or max(white, black) < 0.38 * n or max(white, black) < 1.5 * min(white, black):
            continue
        margin = abs(white - black)
        if margin >= MIN_MARGIN and (best is None or margin > best[0]):
            best = (margin, white > black)
    return best[1] if best else None
