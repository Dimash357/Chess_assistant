"""Незнакомый набор фигур: нейросеть + согласование по всей доске.

Сеть (``data/pieces.onnx``) обучена только на наборах с открытыми лицензиями
(``tools/train_piece_net.py``), искажённых так, чтобы она запомнила форму фигур, а не
рисунок. Отдельную клетку чужого набора она иногда путает, причём одинаково на всех
таких же фигурах. Поэтому ответы по клеткам не берутся напрямую:

1. занятые клетки объединяются в группы одинаковых фигур (сравнением самих картинок);
2. каждой группе назначается своё название — так, чтобы сумма голосов сети по всей доске
   была наибольшей, а названия не повторялись;
3. если ответ неуверенный или позиция невозможна, результата нет: приложение честно
   просит калибровку, а не показывает случайную расстановку.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import chess
import cv2
import numpy as np

from ..core.position import is_plausible
from .piece_sets import PIECE_LABELS, SIZE, learn_set

log = logging.getLogger(__name__)

NET_PATH = Path(__file__).resolve().parent / "data" / "pieces.onnx"
INPUT = 48  # сторона клетки на входе сети
SAME_PIECE = 0.60  # различие, при котором «та же фигура» и «другая» равновероятны
LINK = 0.5  # вес согласия двух клеток относительно голоса сети
MIN_VOTE = 0.50  # средняя вероятность выбранных названий по клеткам
MIN_KIND_VOTE = 0.60  # то же для самого сомнительного вида фигур: одна перепутанная пара коней портит всю позицию
MIN_MARGIN = 0.55  # насколько (в среднем на клетку группы, в натуральных логарифмах) лучший вариант лучше второго


@dataclass
class NetGuess:
    labels: list[str] | None  # 64 метки или None, если ответу нельзя верить
    reason: str = ""
    vote: float = 0.0
    margin: float = 0.0
    draft: list[str] | None = None  # лучшая догадка, даже если ей нельзя верить (для отладки)


def net_features(board_img: np.ndarray, background: np.ndarray) -> np.ndarray:
    """64×6×48×48: цвет клетки (BGR) и её отличие от фона. Тот же код используется при обучении."""
    n = INPUT
    img = cv2.resize(board_img, (n * 8, n * 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    cells = img.reshape(8, n, 8, n, 3).transpose(0, 2, 1, 3, 4).reshape(64, n, n, 3)
    bg = np.stack([cv2.resize(b, (n, n), interpolation=cv2.INTER_LINEAR) for b in background])
    return (np.concatenate([cells, cells - bg], axis=-1) / 255.0).transpose(0, 3, 1, 2).astype(np.float32)


def _mate_color(cell: np.ndarray, bg: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray] | None:
    ps = learn_set("probe", cell[None], bg[None], ["P"], noise)
    return None if ps is None else (ps.color[0], ps.alpha[0])


def pair_distance(cells: np.ndarray, background: np.ndarray, null_error: np.ndarray, noise: float) -> np.ndarray | None:
    """Насколько плохо фигура одной клетки объясняет другую клетку (0 — совпадает, 1 — ничем не лучше пустой)."""
    from .classifier import SHIFTS, _pixel_error, _shift

    mates = [_mate_color(c, b, noise) for c, b in zip(cells, background)]
    if any(m is None for m in mates):
        return None
    n = len(cells)
    null = np.maximum(null_error, 1e-3)
    dist = np.zeros((n, n), dtype=np.float32)
    for j, (color, alpha) in enumerate(mates):
        best = np.full(n, np.inf, dtype=np.float32)
        for dy, dx in [(0, 0), *SHIFTS]:
            c, a = _shift(color[None], dy, dx)[0], _shift(alpha[None], dy, dx)[0]
            best = np.minimum(best, _pixel_error(cells, c + (1.0 - a)[..., None] * background))
        dist[:, j] = best / null
    return np.minimum(dist, dist.T)  # силуэт на контрастном поле выделяется лучше — берём удачную сторону


def _best_labels(logp: np.ndarray, link: np.ndarray) -> tuple[np.ndarray, float]:
    """Разметка с наибольшей суммой «голоса сети + согласие похожих клеток».

    Ходы поиска: сменить метку одной клетки; переименовать все клетки одной метки
    целиком; обменять две метки местами. Последние два исправляют ошибку сети,
    одинаковую на всех фигурах одного вида.
    """
    n, k = logp.shape
    rows = np.arange(n)

    def total(lab: np.ndarray) -> float:
        same = lab[:, None] == lab[None, :]
        return float(logp[rows, lab].sum() + (link * same).sum() / 2)

    lab = logp.argmax(axis=1)
    value = total(lab)
    for _ in range(60):
        best, best_value = None, value + 1e-6
        onehot = np.eye(k, dtype=np.float32)[lab]
        gain = logp + link @ onehot  # link на диагонали — нули
        delta = gain - gain[rows, lab][:, None]
        i, new = divmod(int(delta.argmax()), k)
        if value + delta[i, new] > best_value:
            best, best_value = lab.copy(), value + float(delta[i, new])
            best[i] = new
        for x in range(k):
            for y in range(k):
                if x == y or not (lab == x).any():
                    continue
                for cand in (np.where(lab == x, y, lab), np.where(lab == x, y, np.where(lab == y, x, lab))):
                    v = total(cand)
                    if v > best_value:
                        best, best_value = cand, v
        if best is None:
            break
        lab, value = best, total(best)
    return lab, value


class PieceNet:
    def __init__(self, path: Path = NET_PATH) -> None:
        # байты, а не путь: OpenCV на Windows не открывает файлы из папок с кириллицей
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), np.uint8))

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        self.net.setInput(features)
        logits = self.net.forward()
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def guess(self, board_img: np.ndarray, bc) -> NetGuess:  # noqa: ANN001 — BoardCells
        p = self.probabilities(net_features(board_img, bc.background))
        edge = np.r_[0:8, 56:64]  # пешек на крайних горизонталях не бывает
        p[np.ix_(edge, [1, 7])] = 1e-6
        p /= p.sum(axis=1, keepdims=True)
        # рисунок доски бывает похож на фигуру: если сеть уверена, что клетка пуста, верим ей
        occupied = (bc.occupied_hint & (p[:, 0] < 0.95)) | (p[:, 0] < 0.5)
        return combine(p, bc.cells, bc.background, bc.null_error, occupied, bc.noise)


def combine(p: np.ndarray, cells: np.ndarray, background: np.ndarray, null_error: np.ndarray, occupied: np.ndarray, noise: float) -> NetGuess:
    idx = np.where(occupied)[0]
    if not 3 <= len(idx) <= 32:
        return NetGuess(None, f"занято клеток: {len(idx)}")
    dist = pair_distance(cells[idx], background[idx], null_error[idx], noise)
    if dist is None:
        return NetGuess(None, "не выделяется силуэт фигуры")
    link = LINK * np.clip((SAME_PIECE - dist) / 0.15, -1.0, 1.0)
    np.fill_diagonal(link, 0.0)
    q = p[idx, 1:] / np.maximum(p[idx, 1:].sum(axis=1, keepdims=True), 1e-6)
    logq = np.log(np.maximum(q, 1e-3))
    lab, value = _best_labels(logq, link)
    # запас: насколько хуже лучшая разметка, в которой все клетки какого-то вида названы иначе
    margin = np.inf
    for x in set(lab.tolist()):
        alt = logq.copy()
        members = lab == x
        alt[members, x] = -50.0
        margin = min(margin, (value - _best_labels(alt, link)[1]) / float(members.sum()) ** 0.5)
    out = ["empty"] * 64
    for c, x in zip(idx, lab):
        out[c] = PIECE_LABELS[x]
    vote = float(np.mean(q[np.arange(len(idx)), lab]))
    placement = {chess.square(i % 8, 7 - i // 8): chess.Piece.from_symbol(s) for i, s in enumerate(out) if s != "empty"}
    ok, reason = is_plausible(placement)
    if not ok:
        return NetGuess(None, f"невозможная позиция: {reason}", vote, margin, out)
    kind_vote = min(float(q[lab == x, x].mean()) for x in set(lab.tolist()))
    if vote < MIN_VOTE or kind_vote < MIN_KIND_VOTE or margin < MIN_MARGIN:
        return NetGuess(None, "сеть не уверена", vote, margin, out)
    return NetGuess(out, "", vote, margin, out)


__all__ = ["INPUT", "NET_PATH", "NetGuess", "PieceNet", "combine", "net_features", "SIZE"]
