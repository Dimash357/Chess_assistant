"""Наборы фигур: полупрозрачные шаблоны (цвет + альфа) и их библиотека.

Шаблон хранит не «картинку клетки», а саму фигуру с прозрачностью, поэтому его
можно наложить на любой фон — один и тот же набор распознаётся на любой теме доски,
на подсвеченной клетке и на тексурированных полях.

Источники наборов:
* встроенная библиотека ``data/open_sets.npz`` — наборы с открытыми лицензиями (third_party/README.md);
* пользовательские наборы, выученные с экрана по начальной позиции или по FEN.
  Каждый хранится отдельным файлом: калибровка на новой доске не портит прежние.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

SIZE = 32  # сторона клетки при сопоставлении
PIECE_LABELS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
BUILTIN_PATH = Path(__file__).resolve().parent / "data" / "open_sets.npz"
MAX_CUSTOM_SETS = 12


@dataclass
class PieceSet:
    """Набор фигур: V вариантов шаблонов, у каждого — метка класса (индекс в PIECE_LABELS)."""

    name: str
    color: np.ndarray  # V×S×S×3 float32, цвет, умноженный на альфу (BGR, 0..255)
    alpha: np.ndarray  # V×S×S float32, 0..1
    label_idx: np.ndarray  # V int
    custom: bool = False
    auto: bool = False  # собран по ответам нейросети: живёт до выхода и уступает калибровке

    @property
    def complete(self) -> bool:
        return len(set(self.label_idx.tolist())) == len(PIECE_LABELS)

    def small(self) -> "PieceSet":
        """Уменьшенная вдвое копия — для быстрого перебора наборов."""
        h = SIZE // 2
        col = np.stack([cv2.resize(c, (h, h), interpolation=cv2.INTER_AREA) for c in self.color])
        alp = np.stack([cv2.resize(a, (h, h), interpolation=cv2.INTER_AREA) for a in self.alpha])
        return PieceSet(self.name, col, alp, self.label_idx, self.custom, self.auto)


def load_builtin(path: Path = BUILTIN_PATH) -> list[PieceSet]:
    if not path.exists():
        log.warning("Нет встроенной библиотеки фигур: %s", path)
        return []
    out = []
    with np.load(path) as data:
        for name, t in zip(data["names"], data["templates"].astype(np.float32)):
            out.append(PieceSet(str(name), t[..., :3], t[..., 3] / 255.0, np.arange(len(PIECE_LABELS))))
    return out


def save_custom(ps: PieceSet, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{ps.name}.npz"
    tmp = folder / f"{ps.name}.tmp.npz"
    np.savez_compressed(
        tmp,
        color=np.clip(ps.color, 0, 255).astype(np.uint8),
        alpha=np.clip(ps.alpha * 255, 0, 255).astype(np.uint8),
        label_idx=ps.label_idx.astype(np.int32),
    )
    tmp.replace(path)
    files = sorted((p for p in folder.glob("*.npz") if not p.name.endswith(".tmp.npz")), key=lambda p: p.stat().st_mtime)
    for old in files[: max(0, len(files) - MAX_CUSTOM_SETS)]:
        old.unlink(missing_ok=True)
    return path


def load_custom(folder: Path) -> list[PieceSet]:
    out = []
    if not folder.is_dir():
        return out
    for p in sorted(folder.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        try:
            with np.load(p) as d:
                out.append(
                    PieceSet(p.stem, d["color"].astype(np.float32), d["alpha"].astype(np.float32) / 255.0, d["label_idx"], True)
                )
        except (OSError, ValueError, KeyError) as exc:
            log.warning("Набор фигур %s повреждён и пропущен: %s", p, exc)
    return out


def silhouette(cell: np.ndarray, background: np.ndarray, noise: float) -> np.ndarray:
    """Маска фигуры (S×S uint8): области, отличные от фона и заходящие в центр клетки.

    Внутренние пустоты залиты: у белых фигур на светлых полях от фона отличается
    только контур, но сама фигура — всё, что внутри него.
    """
    thr = max(12.0, 3.0 * noise)
    mask = (np.abs(cell - background).max(axis=2) > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    lo, hi = int(SIZE * 0.3), int(SIZE * 0.7)
    keep = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= 12 and x < hi and x + w > lo and y < hi and y + h > lo:
            keep.append(c)
    filled = np.zeros_like(mask)
    if keep:
        cv2.drawContours(filled, keep, -1, 1, thickness=cv2.FILLED)
    return filled


def _matte(cell: np.ndarray, background: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Цвет и прозрачность фигуры: на кромке из пикселя вычитается цвет старого поля.

    Без этого выученная фигура носит с собой ореол прежней темы и хуже узнаётся на другой.
    """
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    alpha = inner.astype(np.float32)
    color = cell * alpha[..., None]
    weight = cv2.blur(alpha, (5, 5))
    near = cv2.blur(color, (5, 5)) / np.maximum(weight, 1e-3)[..., None]  # цвет фигуры рядом с кромкой
    edge = (mask > 0) & (inner == 0) & (weight > 0)
    d = near - background
    a = np.clip(((cell - background) * d).sum(axis=2) / np.maximum((d * d).sum(axis=2), 1e-3), 0, 1)
    alpha[edge] = a[edge]
    color[edge] = (near * a[..., None])[edge]
    return color, alpha


def learn_set(name: str, cells: np.ndarray, background: np.ndarray, labels: list[str], noise: float) -> PieceSet | None:
    """Строит набор по клеткам с известными фигурами (cells, background — 64×S×S×3 float32)."""
    colors, alphas, idx = [], [], []
    for cell, bg, label in zip(cells, background, labels):
        if label == "empty":
            continue
        mask = silhouette(cell, bg, noise)
        if mask.mean() < 0.06:
            return None  # на поле, где должна стоять фигура, её не видно — позиция не та
        color, alpha = _matte(cell, bg, mask)
        colors.append(color)
        alphas.append(alpha)
        idx.append(PIECE_LABELS.index(label))
    return PieceSet(name, np.stack(colors), np.stack(alphas), np.array(idx), True) if colors else None
