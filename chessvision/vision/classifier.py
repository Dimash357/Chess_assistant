"""Классификация содержимого клеток доски.

``BoardClassifier`` — основной метод, «анализ через синтез». По самой доске
оценивается фон каждой клетки (с текстурой и подсветкой), а затем для клетки
проверяются 13 гипотез: «пусто» и «фон + фигура X». Побеждает та, что лучше всего
воспроизводит наблюдаемые пиксели. Все фигуры на доске из одного набора, поэтому
набор выбирается один раз по всей доске, а не по клетке.

Метод не зависит от темы доски и не использует порогов «светлая/тёмная фигура»,
из-за которых тёмные фигуры на тёмных полях раньше сливались с фоном.

``OnnxClassifier`` — опциональная нейросеть (models/pieces.onnx): вход
N×3×64×64 RGB float32 [0..1], выход N×13 в порядке ``CLASSES``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import cv2
import numpy as np

from .piece_sets import PIECE_LABELS, SIZE, PieceSet, learn_set, load_builtin, load_custom, save_custom

log = logging.getLogger(__name__)

CLASSES = ["empty", *PIECE_LABELS]
ERR_CLIP = 70.0  # насыщение ошибки пикселя: значки и стрелки поверх фигуры не решают исход
# Пороги измерены на снимках настоящих досок Chess.com и Lichess
MIN_QUALITY = 0.38  # ниже — набор фигур незнаком, распознаванию верить нельзя
MAX_UNEXPLAINED = 0  # сколько явно занятых клеток набор может не объяснить
KEEP_RATIO = 0.85  # текущий набор не пересматриваем, пока качество не упало заметно
NULL_BIAS = 0.82  # фигура должна объяснять клетку хотя бы на 18 % лучше, чем «пусто»
PARITY = np.add.outer(np.arange(8), np.arange(8)).ravel() % 2


@dataclass
class Prediction:
    label: str  # один из CLASSES
    confidence: float
    alternative: str = ""  # вторая по близости гипотеза
    alt_confidence: float = 0.0

    @property
    def piece(self) -> chess.Piece | None:
        return None if self.label == "empty" else chess.Piece.from_symbol(self.label)


@dataclass
class BoardCells:
    """Клетки доски и оценка фона под фигурами."""

    cells: np.ndarray  # 64×S×S×3 float32
    background: np.ndarray  # 64×S×S×3 float32
    corner: np.ndarray  # 64×3 — цвет фона клетки
    noise: float  # типичное отклонение пустой клетки от модели фона
    null_error: np.ndarray  # 64 — ошибка гипотезы «пусто»

    @property
    def occupied_hint(self) -> np.ndarray:
        """Клетки, где точно стоит фигура (без знания набора): смотрим на центр клетки,

        куда не попадают подписи координат, значки и рамки.
        """
        n = self.cells.shape[1]
        ys, xs = slice(round(n * 0.28), round(n * 0.85)), slice(n // 4, n - n // 4)
        diff = np.abs(self.cells[:, ys, xs] - self.background[:, ys, xs]).mean(axis=3)
        return np.minimum(diff, ERR_CLIP).mean(axis=(1, 2)) > max(12.5, 4.0 + 2.2 * self.noise)


@dataclass
class BoardReading:
    predictions: list[Prediction] = field(default_factory=list)
    set_name: str = ""
    quality: float = 0.0  # доля «непустоты», объяснённая набором (1 — идеально)
    known_set: bool = False
    moving: bool = False  # набор верный, но часть клеток не читается: фигура в движении


def split_cells(board_img: np.ndarray, cell: int = SIZE) -> list[np.ndarray]:
    """Нормализует изображение доски до 8·cell и режет на 64 клетки (строка за строкой сверху)."""
    img = cv2.resize(board_img, (cell * 8, cell * 8), interpolation=cv2.INTER_AREA)
    return [img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] for r in range(8) for c in range(8)]


def edge_colors(cells: np.ndarray) -> np.ndarray:
    """Цвет фона клеток: медиана по кольцу у края (подпись, значок и основание фигуры — меньшинство)."""
    n = cells.shape[1]
    i, p = max(1, round(n * 0.06)), max(2, round(n * 0.10))
    ring = np.zeros((n, n), dtype=bool)
    ring[i : n - i, i : n - i] = True
    ring[i + p : n - i - p, i + p : n - i - p] = False
    return np.median(cells[:, ring], axis=1).astype(np.float32)


def analyse_cells(board_img: np.ndarray) -> BoardCells:
    cells = np.stack(split_cells(board_img)).astype(np.float32)
    corner = edge_colors(cells)
    rel = cells - corner[:, None, None, :]
    m = SIZE // 5
    core = rel[:, m : SIZE - m, m : SIZE - m]
    activity = np.abs(core).mean(axis=(1, 2, 3))
    activity += np.abs(np.diff(core, axis=1)).mean(axis=(1, 2, 3)) + np.abs(np.diff(core, axis=2)).mean(axis=(1, 2, 3))
    background = np.empty_like(cells)
    residuals = []
    for par in (0, 1):
        idx = np.where(PARITY == par)[0]
        # самые «спокойные» клетки своего цвета пусты: даже в начальной позиции их 16 из 32
        calm = idx[np.argsort(activity[idx])[:11]]
        texture = np.median(rel[calm], axis=0)
        background[idx] = np.clip(corner[idx][:, None, None, :] + texture, 0, 255)
        residuals.append(np.abs(cells[calm] - background[calm]).mean(axis=3).mean(axis=(1, 2)))
    noise = float(np.median(np.concatenate(residuals)))
    null_error = _pixel_error(cells, background)
    return BoardCells(cells, background, corner, noise, null_error)


def _pixel_error(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b).mean(axis=-1)
    return np.minimum(d, ERR_CLIP).mean(axis=(-1, -2))


def _shift(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if not dy and not dx:
        return arr
    out = np.zeros_like(arr)
    s = arr.shape[1]
    ys, yd = slice(max(0, -dy), s - max(0, dy)), slice(max(0, dy), s - max(0, -dy))
    xs, xd = slice(max(0, -dx), s - max(0, dx)), slice(max(0, dx), s - max(0, -dx))
    out[:, yd, xd] = arr[:, ys, xs]
    return out


def _variant_errors(cells: np.ndarray, bg: np.ndarray, ps: PieceSet, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """N×V: ошибка гипотезы «фон + вариант фигуры»."""
    color, alpha = _shift(ps.color, *shift), _shift(ps.alpha, *shift)
    out = np.empty((len(cells), len(color)), dtype=np.float32)
    for v in range(len(color)):
        out[:, v] = _pixel_error(cells, color[v] + (1.0 - alpha[v])[..., None] * bg)
    return out


def _per_class(err: np.ndarray, label_idx: np.ndarray) -> np.ndarray:
    out = np.full((err.shape[0], len(PIECE_LABELS)), np.inf, dtype=np.float32)
    for k in range(len(PIECE_LABELS)):
        cols = label_idx == k
        if cols.any():
            out[:, k] = err[:, cols].min(axis=1)
    return out


SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


class BoardClassifier:
    """Распознаёт все 64 клетки сразу, сам выбирая подходящий набор фигур."""

    def __init__(self, custom_dir: Path | None = None, builtin: bool = True) -> None:
        self.custom_dir = custom_dir
        self.sets: list[PieceSet] = load_builtin() if builtin else []
        if custom_dir is not None:
            self.sets += load_custom(custom_dir)
        self._small: dict[int, PieceSet] = {}
        self.current: PieceSet | None = None
        self._ref_quality = 1.0  # качество текущего набора в момент выбора
        self._memo: tuple[PieceSet, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------ наборы
    @property
    def custom_sets(self) -> list[PieceSet]:
        return [s for s in self.sets if s.custom]

    def clear_custom(self) -> None:
        for s in self.custom_sets:
            if self.custom_dir is not None:
                (self.custom_dir / f"{s.name}.npz").unlink(missing_ok=True)
        self.sets = [s for s in self.sets if not s.custom]
        self._small.clear()
        self.current = None

    def learn(self, bc: BoardCells, labels: list[str]) -> PieceSet | None:
        """Запоминает новый набор фигур по клеткам с известной расстановкой."""
        ps = learn_set(f"custom-{int(time.time() * 1000)}", bc.cells, bc.background, labels, bc.noise)
        if ps is None:
            return None
        self.sets.append(ps)
        self.drop_auto()  # проверенная калибровка важнее догадки сети
        self.current = ps
        if self.custom_dir is not None:
            try:
                save_custom(ps, self.custom_dir)
            except OSError as exc:
                log.warning("Не удалось сохранить набор фигур: %s", exc)
        return ps

    def adopt_guess(self, bc: BoardCells, labels: list[str]) -> bool:
        """Набор по ответам нейросети: берётся, только если шаблоны подтверждают ту же расстановку."""
        ps = learn_set(f"auto-{int(time.time() * 1000)}", bc.cells, bc.background, labels, bc.noise)
        if ps is None:
            return False
        ps.custom, ps.auto = False, True
        before = (self.sets, self.current, self._ref_quality, self._memo)
        self.sets = [ps]
        self.current, self._memo = None, None
        self._small.clear()
        reading = self.read(bc)
        agree = reading.known_set and [p.label for p in reading.predictions] == labels
        if agree:
            self.sets = [s for s in before[0] if not s.auto] + [ps]
        else:
            self.sets, self.current, self._ref_quality, self._memo = before
        self._small.clear()
        return agree

    def drop_auto(self) -> None:
        self.sets = [s for s in self.sets if not s.auto]
        if self.current is not None and self.current.auto:
            self.current = None
        self._small.clear()

    def _quality(self, bc: BoardCells, ps: PieceSet, occ: np.ndarray, small: bool) -> float:
        cells, bg = bc.cells[occ], bc.background[occ]
        if small:
            ps = self._small.setdefault(id(ps), ps.small())
            h = SIZE // 2
            cells = cells.reshape(len(cells), h, 2, h, 2, 3).mean(axis=(2, 4))
            bg = bg.reshape(len(bg), h, 2, h, 2, 3).mean(axis=(2, 4))
        null = np.maximum(_pixel_error(cells, bg), 1e-3)
        best = _variant_errors(cells, bg, ps).min(axis=1)
        return float(np.mean(1.0 - np.minimum(best / null, 1.0)))

    def select_set(self, bc: BoardCells) -> tuple[PieceSet | None, float]:
        """Выбирает набор, который лучше всего объясняет все занятые клетки."""
        occ = np.where(bc.occupied_hint)[0]
        if len(occ) < 2 or not self.sets:
            return self.current, 0.0
        if self.current is not None:
            q = self._quality(bc, self.current, occ, small=False)
            if q >= max(MIN_QUALITY, KEEP_RATIO * self._ref_quality):
                return self.current, q
        # грубый отбор по части клеток в половинном размере, затем точная проверка лучших
        probe = occ[np.linspace(0, len(occ) - 1, min(len(occ), 12)).round().astype(int)]
        ranked = sorted(self.sets, key=lambda s: -self._quality(bc, s, probe, small=True))[:5]
        if self.current is not None and not any(s is self.current for s in ranked):
            ranked.append(self.current)
        scored = [(self._quality(bc, s, occ, small=False), i) for i, s in enumerate(ranked)]
        q, i = max(scored)
        self._ref_quality = q
        return ranked[i], q

    # ------------------------------------------------------------------ распознавание
    def read(self, bc: BoardCells) -> BoardReading:
        ps, _ = self.select_set(bc)
        if ps is None:
            return BoardReading([Prediction("empty", 0.0)] * 64)
        # полная проверка нужна только там, где клетка отличается от пустой
        active = np.where(bc.null_error > max(2.0, 1.3 * bc.noise))[0]
        costs = np.full((64, 13), np.inf, dtype=np.float32)
        costs[:, 0] = bc.null_error
        # ход меняет 2–4 клетки: для остальных берём ошибки, посчитанные на прошлом кадре
        if self._memo is not None and self._memo[0] is ps:
            _, old_cells, old_bg, done, old_costs = self._memo
            delta = np.abs(bc.cells - old_cells).mean(axis=(1, 2, 3)) + np.abs(bc.background - old_bg).mean(axis=(1, 2, 3))
            same = done & (delta < 0.75)
            costs[same, 1:] = old_costs[same, 1:]
            active = active[~same[active]]
        else:
            same = np.zeros(64, dtype=bool)
        if len(active):
            cells, bg = bc.cells[active], bc.background[active]
            err = _variant_errors(cells, bg, ps)
            # подгонка сдвига ±1 пиксель (сетка доски найдена не идеально) — для лучших кандидатов
            top = np.argsort(err, axis=1)[:, :5]
            rows = np.arange(len(active))[:, None]
            for sh in SHIFTS:
                color, alpha = _shift(ps.color, *sh), _shift(ps.alpha, *sh)
                pred = color[top] + (1.0 - alpha[top])[..., None] * bg[:, None]
                e = np.minimum(np.abs(cells[:, None] - pred).mean(axis=-1), ERR_CLIP).mean(axis=(-1, -2))
                err[rows, top] = np.minimum(err[rows, top], e)
            costs[active, 1:] = _per_class(err, ps.label_idx)
        done = same.copy()
        done[active] = True
        # для повторно использованных клеток храним исходные пиксели, чтобы малые изменения не накапливались
        keep = same[:, None, None, None]
        self._memo = (
            ps,
            np.where(keep, self._memo[1], bc.cells) if same.any() and self._memo else bc.cells,
            np.where(keep, self._memo[2], bc.background) if same.any() and self._memo else bc.background,
            done,
            costs.copy(),
        )
        # пешек не бывает на крайних горизонталях (при любой ориентации доски)
        edge = np.r_[0:8, 56:64]
        costs[np.ix_(edge, [1, 7])] = np.inf
        biased = costs.copy()
        biased[:, 0] *= NULL_BIAS
        choice = biased.argmin(axis=1)
        self._fix_kings(costs, choice)
        occ = choice > 0
        null = np.maximum(costs[:, 0], 1e-3)
        fit = 1.0 - np.minimum(costs[np.arange(64), choice] / null, 1.0)
        quality = float(fit[occ].mean()) if occ.any() else 0.0
        # клетка явно занята, но ни одна фигура набора на неё не похожа — набор чужой.
        # (пятно текстуры поля отсеивается: любая фигура там заметно хуже, чем «пусто»)
        unexplained = bc.occupied_hint & ~occ & (costs[:, 1:].min(axis=1) < 1.15 * costs[:, 0])
        # почти все поля одного цвета «заняты» — это узор темы (полосы, штриховка), а не фигуры
        count = sum(n for n in (int(unexplained[PARITY == p].sum()) for p in (0, 1)) if n < 9)
        known = quality >= MIN_QUALITY and int(occ.sum()) >= 2 and count <= MAX_UNEXPLAINED
        if known:
            if ps is not self.current:
                log.info("Набор фигур: %s (соответствие %.0f%%)", ps.name, quality * 100)
            self.current = ps
        moving = not known and ps is self.current and quality >= max(MIN_QUALITY, KEEP_RATIO * self._ref_quality)
        return BoardReading(self._predictions(costs, choice, fit), ps.name, quality, known, moving)

    @staticmethod
    def _fix_kings(costs: np.ndarray, choice: np.ndarray) -> None:
        """На доске ровно по одному королю: мелкую ошибку исправляем, крупную не маскируем."""
        for k in (CLASSES.index("K"), CLASSES.index("k")):
            have = np.where(choice == k)[0]
            if len(have) > 1:  # оставляем самого уверенного
                alt = costs[have].copy()
                alt[:, k] = np.inf
                second = alt.argmin(axis=1)
                gain = alt.min(axis=1) - costs[have, k]
                keep = int(gain.argmax())
                for j, cell in enumerate(have):
                    if j != keep and gain[j] < 0.25 * costs[cell, 0]:
                        choice[cell] = second[j]
            elif len(have) == 0:
                occ = np.where(choice > 0)[0]
                if len(occ):
                    loss = (costs[occ, k] - costs[occ, choice[occ]]) / np.maximum(costs[occ, 0], 1e-3)
                    j = int(loss.argmin())
                    if loss[j] < 0.08:
                        choice[occ[j]] = k

    @staticmethod
    def _predictions(costs: np.ndarray, choice: np.ndarray, fit: np.ndarray) -> list[Prediction]:
        # вероятности: softmax по ошибкам; «температура» растёт с контрастом клетки
        temp = np.maximum(0.05 * costs[:, :1], 0.6)
        z = np.exp(-(costs - costs.min(axis=1, keepdims=True)) / temp)
        p = z / z.sum(axis=1, keepdims=True)
        out = []
        for i in range(64):
            c = int(choice[i])
            rest = p[i].copy()
            rest[c] = -1
            alt = int(rest.argmax())
            conf = float(p[i, c])
            if c > 0:  # фигура, плохо похожая на шаблон, не может быть «уверенной»
                conf *= float(np.clip(fit[i] / 0.5, 0.0, 1.0))
            out.append(Prediction(CLASSES[c], conf, CLASSES[alt], float(max(0.0, rest[alt]))))
        return out


class OnnxClassifier:
    """Опциональный нейросетевой классификатор клеток (ONNX Runtime)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort  # опциональная зависимость

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_cells(self, cells: list[np.ndarray]) -> list[Prediction]:
        batch = np.stack(
            [cv2.cvtColor(cv2.resize(c, (64, 64)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 for c in cells]
        ).transpose(0, 3, 1, 2)
        logits = self.session.run(None, {self.input_name: batch})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        return [Prediction(CLASSES[int(i)], float(p[int(i)])) for p, i in zip(probs, probs.argmax(axis=1))]
