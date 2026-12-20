"""Конвейер распознавания: кадр → доска → клетки → расстановка (+ ориентация, подсветка).

Выдаёт только расстановку фигур; очередь хода, рокировки и en passant
восстанавливает :class:`chessvision.core.tracker.GameTracker`.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import chess
import cv2
import numpy as np

from ..core.position import INITIAL_PLACEMENT, Placement, is_plausible
from .classifier import CLASSES, PARITY, BoardCells, BoardClassifier, OnnxClassifier, Prediction, analyse_cells, split_cells
from .coordinates import orientation_from_ranks
from .detector import BoardLocation, detect_board, verify_location
from .piece_net import NET_PATH, PieceNet
from .piece_sets import silhouette

log = logging.getLogger(__name__)

START_OCCUPIED_ROWS = {0, 1, 6, 7}
GUESS_PERIOD = 1.0  # незнакомый набор: нейросеть спрашиваем не чаще раза в секунду


@dataclass
class RecognitionResult:
    found: bool = False
    status: str = ""
    location: BoardLocation | None = None
    placement: Placement = field(default_factory=dict)
    confidence: float = 0.0
    white_bottom: bool = True
    calibrated: bool = False
    just_calibrated: bool = False
    last_move_squares: set[chess.Square] = field(default_factory=set)
    board_image: np.ndarray | None = None
    unchanged: bool = False
    stable: bool = False
    plausible: bool = False
    time_ms: float = 0.0
    low_confidence_squares: list[chess.Square] = field(default_factory=list)
    predictions: dict[chess.Square, Prediction] = field(default_factory=dict)  # для отладочного режима
    set_name: str = ""
    auto_set: bool = False  # набор определён нейросетью, расстановку стоит проверить
    quality: float = 0.0
    orientation_source: str = ""


def square_of(r: int, c: int, white_bottom: bool) -> chess.Square:
    """Клетка изображения (строка r сверху, столбец c слева) → поле доски."""
    return chess.square(c, 7 - r) if white_bottom else chess.square(7 - c, r)


def cell_of(sq: chess.Square, white_bottom: bool) -> tuple[int, int]:
    f, rank = chess.square_file(sq), chess.square_rank(sq)
    return (7 - rank, f) if white_bottom else (rank, 7 - f)


class Stabilizer:
    """Пропускает расстановку дальше, только если она повторилась N кадров подряд."""

    def __init__(self, frames: int = 2) -> None:
        self.frames = max(1, frames)
        self._last: Placement | None = None
        self._count = 0
        self.emitted: Placement | None = None

    def push(self, placement: Placement) -> bool:
        if placement == self._last:
            self._count += 1
        else:
            self._last = dict(placement)
            self._count = 1
        if self._count >= self.frames and placement != self.emitted:
            self.emitted = dict(placement)
            return True
        return False

    def reset(self) -> None:
        self._last, self._count, self.emitted = None, 0, None


class BoardRecognizer:
    """Состояние распознавания между кадрами: место доски, ориентация, набор фигур."""

    def __init__(
        self,
        sets_dir: Path | None = None,
        onnx_path: Path | None = None,
        stable_frames: int = 2,
        builtin_sets: bool = True,
        use_net: bool = True,
    ) -> None:
        self.classifier = BoardClassifier(sets_dir, builtin=builtin_sets)
        self.onnx: OnnxClassifier | None = None
        if onnx_path is not None and onnx_path.exists():
            try:
                self.onnx = OnnxClassifier(onnx_path)
                log.info("Загружена ONNX-модель распознавания: %s", onnx_path)
            except Exception as exc:  # noqa: BLE001 — модель опциональна
                log.warning("ONNX-модель недоступна: %s", exc)
        self.net: PieceNet | None = None
        if use_net and NET_PATH.exists():
            try:
                self.net = PieceNet()
            except (cv2.error, OSError) as exc:
                log.warning("Нейросеть для незнакомых наборов недоступна: %s", exc)
        self._last_guess = float("-inf")
        self._guess_note = ""
        self.location: BoardLocation | None = None
        self.white_bottom = True
        self.orientation_source = ""
        self.orientation_override: bool | None = None
        self.stabilizer = Stabilizer(stable_frames)
        self._frame_hash: bytes | None = None
        self._last_result: RecognitionResult | None = None
        self._last_cells: BoardCells | None = None
        self._last_board: np.ndarray | None = None
        self._last_detect = 0.0
        self._moving_since: float | None = None

    # ------------------------------------------------------------------ публичный API
    def reset_location(self) -> None:
        self.location = None
        self.orientation_source = ""
        self._frame_hash = None

    def reset_calibration(self) -> None:
        self.classifier.clear_custom()
        self.classifier.drop_auto()
        self._last_guess = float("-inf")
        self.stabilizer.reset()
        self._frame_hash = None

    def process(self, frame: np.ndarray, region_is_board: bool = False) -> RecognitionResult:
        t0 = time.perf_counter()
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        h = hashlib.blake2b(small.tobytes(), digest_size=16).digest()
        if h == self._frame_hash and self._last_result is not None:
            # кадр не изменился: распознавание не повторяем, но повтор подтверждает стабильность
            last = self._last_result
            stable = bool(last.plausible and self.stabilizer.push(last.placement))
            return replace(
                last, unchanged=True, just_calibrated=False, stable=stable, time_ms=(time.perf_counter() - t0) * 1000
            )
        self._frame_hash = h
        res = self._recognize(frame, region_is_board)
        res.time_ms = (time.perf_counter() - t0) * 1000
        self._last_result = res
        return res

    def _recognize(self, frame: np.ndarray, region_is_board: bool, retry: bool = False) -> RecognitionResult:
        res = RecognitionResult()
        loc = self._locate(frame, region_is_board)
        if loc is None:
            res.status = "Доска не найдена"
            self._last_cells = self._last_board = None
            return res
        res.found = True
        res.location = loc
        board_img = frame[loc.y : loc.y + loc.h, loc.x : loc.x + loc.w]
        res.board_image = board_img
        bc = analyse_cells(board_img)
        self._last_cells, self._last_board = bc, board_img

        if self.onnx is not None:
            preds, known, moving = self.onnx.predict_cells(split_cells(board_img, 64)), True, False
            res.set_name, res.quality = "onnx", 1.0
        else:
            reading = self.classifier.read(bc)
            guessed = self.classifier.current is not None and self.classifier.current.auto
            if (not reading.known_set or guessed) and self._looks_like_start(bc):
                res.just_calibrated = self._calibrate_on_start(bc, board_img)
                if res.just_calibrated:
                    reading = self.classifier.read(bc)
            elif not reading.known_set and not reading.moving and self._guess_set(bc, board_img):
                reading = self.classifier.read(bc)
            preds, known, moving = reading.predictions, reading.known_set, reading.moving
            res.set_name, res.quality = reading.set_name, reading.quality
            res.auto_set = known and self.classifier.current is not None and self.classifier.current.auto
        res.calibrated = known
        if not known and not moving and not region_is_board and not retry and time.monotonic() - self._last_detect > 0.5:
            # страница могла чуть сдвинуться: ищем доску заново, прежде чем жаловаться на набор фигур
            self._last_detect = time.monotonic()
            again = detect_board(frame)
            if again is not None and again.rect != loc.rect:
                self.location = again
                return self._recognize(frame, region_is_board, retry=True)

        self._update_orientation(board_img, preds if known else None)
        res.white_bottom = self.white_bottom
        res.orientation_source = self.orientation_source
        res.last_move_squares = {square_of(r, c, self.white_bottom) for r, c in self._highlighted(bc)}

        occupied: list[float] = []
        for idx, pred in enumerate(preds):
            sq = square_of(*divmod(idx, 8), self.white_bottom)
            res.predictions[sq] = pred
            if pred.label != "empty":
                res.placement[sq] = chess.Piece.from_symbol(pred.label)
                occupied.append(pred.confidence)
            if pred.confidence < 0.55:
                res.low_confidence_squares.append(sq)
        # уверенность считаем по фигурам: пустые клетки её только завышают
        res.confidence = float(np.mean(occupied)) if occupied else 0.0

        if moving:
            self._moving_since = self._moving_since or time.monotonic()
            if time.monotonic() - self._moving_since < 2.0:
                res.calibrated = True
                res.status = "Фигура движется — жду завершения хода"
                return res
        else:
            self._moving_since = None
        if not known:
            res.status = (
                f"Незнакомый набор фигур (лучшее совпадение — {res.set_name or 'нет'}, {res.quality * 100:.0f}%). "
                "Откройте начальную позицию или задайте FEN с калибровкой"
                + (f". Нейросеть: {self._guess_note}" if self._guess_note else "")
            )
            return res
        res.plausible, reason = is_plausible(res.placement)
        if res.plausible:
            res.stable = self.stabilizer.push(res.placement)
            res.status = "Позиция распознана" if not res.low_confidence_squares else (
                "Позиция распознана, сомнительные поля: " + ", ".join(map(chess.square_name, sorted(res.low_confidence_squares)))
            )
            if res.auto_set:
                res.status += ". Набор фигур определён нейросетью — сверьте расстановку"
        else:
            doubt = sorted(res.placement, key=lambda q: res.predictions[q].confidence)[:3]
            res.status = f"Неправдоподобная позиция: {reason}. Проверьте поля: " + ", ".join(map(chess.square_name, doubt))
        return res

    def calibrate_with_placement(self, placement: Placement, white_bottom: bool | None = None) -> bool:
        """Ручная калибровка: пользователь задал позицию (FEN), видимую сейчас на экране."""
        bc = self._last_cells
        if bc is None:
            return False
        wb = self.white_bottom if white_bottom is None else white_bottom
        labels = []
        for idx in range(64):
            p = placement.get(square_of(*divmod(idx, 8), wb))
            labels.append(p.symbol() if p else "empty")
        # заданная позиция должна совпадать с занятыми клетками, иначе выучим чужие фигуры
        if sum((lab != "empty") != bool(occ) for lab, occ in zip(labels, bc.occupied_hint)) > 2:
            log.warning("Калибровка отклонена: FEN не совпадает с занятыми клетками на экране")
            return False
        if self.classifier.learn(bc, labels) is None:
            return False
        self.white_bottom = wb
        self.orientation_source = "калибровка по FEN"
        self.stabilizer.reset()
        self._frame_hash = None
        return True

    def export_dataset(self, placement: Placement, out_dir: Path) -> int:
        """Сохраняет размеченные клетки (для обучения ONNX-модели)."""
        if self._last_board is None:
            return 0
        stamp = int(time.time() * 1000)
        cells = split_cells(self._last_board, 64)
        for idx, cell in enumerate(cells):
            p = placement.get(square_of(*divmod(idx, 8), self.white_bottom))
            label = p.symbol() if p else "empty"
            folder = out_dir / (label if label == "empty" else ("w" if label.isupper() else "b") + label.lower())
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{stamp}_{idx}.png"), cell)
        return len(cells)

    # ------------------------------------------------------------------ место доски
    def _locate(self, frame: np.ndarray, region_is_board: bool) -> BoardLocation | None:
        H, W = frame.shape[:2]
        if region_is_board:
            if self.location is None or self.location.x + self.location.w > W or self.location.y + self.location.h > H:
                # рамку руками точно не провести: уточняем сетку внутри выбранной области
                side = min(W, H)
                loc = detect_board(frame)
                if loc is None or min(loc.w, loc.h) < 0.75 * side:
                    loc = BoardLocation(0, 0, side, side, 99.0)
                self.location = loc
            return self.location
        now = time.monotonic()
        if self.location is not None:
            if verify_location(frame, self.location) >= 1.0:
                return self.location
            if now - self._last_detect < 0.5:
                return None
        self._last_detect = now
        loc = detect_board(frame)
        if loc is None:
            # доску на миг закрыло окно (например, выбор фигуры при превращении): место помним,
            # чтобы продолжить с того же кадра, когда окно исчезнет
            return None
        if self.location is None or loc.rect != self.location.rect:
            log.info("Доска найдена: x=%d y=%d %dx%d (score %.2f)", loc.x, loc.y, loc.w, loc.h, loc.score)
            self.stabilizer.reset()
            self.orientation_source = ""
        self.location = loc
        return loc

    # ------------------------------------------------------------------ незнакомый набор
    def _guess_set(self, bc: BoardCells, board_img: np.ndarray) -> bool:
        """Пробует определить незнакомый набор нейросетью. False — нужна калибровка."""
        now = time.monotonic()
        if self.net is None or now - self._last_guess < GUESS_PERIOD:
            return False
        self._last_guess = now
        guess = self.net.guess(board_img, bc)
        self._guess_note = guess.reason
        if guess.labels is None:
            log.info("Нейросеть не определила набор: %s (голос %.2f, запас %.2f)", guess.reason, guess.vote, guess.margin)
            return False
        if not self.classifier.adopt_guess(bc, guess.labels):
            self._guess_note = "расстановка не подтвердилась сравнением фигур"
            log.info("Нейросеть: %s", self._guess_note)
            return False
        log.info("Набор фигур определён нейросетью (голос %.2f, запас %.2f)", guess.vote, guess.margin)
        self._guess_note = ""
        return True

    # ------------------------------------------------------------------ начальная позиция
    @staticmethod
    def _side_brightness(bc: BoardCells) -> tuple[float, float]:
        """Средняя яркость фигур (весь силуэт, а не только контур) двух верхних и двух нижних рядов."""
        out = []
        for rows in (range(0, 16), range(48, 64)):
            values = []
            for i in rows:
                mask = silhouette(bc.cells[i], bc.background[i], bc.noise)
                if mask.any():
                    values.append(float(bc.cells[i].mean(axis=2)[mask > 0].mean()))
            out.append(float(np.mean(values)) if values else 0.0)
        return out[0], out[1]

    @classmethod
    def _looks_like_start(cls, bc: BoardCells) -> bool:
        grid = bc.occupied_hint.reshape(8, 8)
        if not all(grid[r].all() for r in START_OCCUPIED_ROWS) or grid[2:6].any():
            return False
        top, bottom = cls._side_brightness(bc)
        if abs(top - bottom) < 15:
            return False
        # ладьи, кони и слоны стоят попарно одинаково: отсеивает чужие расстановки (например, Chess960)
        mask = (np.abs(bc.cells - bc.background).max(axis=3) > max(12.0, 3 * bc.noise)).reshape(8, 8, -1).astype(np.float32)

        def iou(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.minimum(a, b).sum() / max(1.0, np.maximum(a, b).sum()))

        pairs = [iou(mask[r, c], mask[r, 7 - c]) for r in (0, 7) for c in range(3)]
        return float(np.mean(pairs)) > 0.55

    def _calibrate_on_start(self, bc: BoardCells, board_img: np.ndarray) -> bool:
        wb = orientation_from_ranks(board_img)
        if wb is None:
            top, bottom = self._side_brightness(bc)
            wb = bottom > top
        labels = []
        for idx in range(64):
            p = INITIAL_PLACEMENT.get(square_of(*divmod(idx, 8), wb))
            labels.append(p.symbol() if p else "empty")
        if self.classifier.learn(bc, labels) is None:
            return False
        self.stabilizer.reset()
        log.info("Автокалибровка по начальной позиции: выучен новый набор фигур (белые %s)", "снизу" if wb else "сверху")
        return True

    # ------------------------------------------------------------------ ориентация
    def _update_orientation(self, board_img: np.ndarray, preds: list[Prediction] | None) -> None:
        if preds is not None:
            labels = "".join("." if p.label == "empty" else p.label for p in preds)
            for wb, rows in ((True, ("rnbqkbnrpppppppp", "PPPPPPPPRNBQKBNR")), (False, ("RNBKQBNRPPPPPPPP", "pppppppprnbkqbnr"))):
                if labels == rows[0] + "." * 32 + rows[1]:
                    self.white_bottom, self.orientation_source = wb, "начальная позиция"
                    self.orientation_override = None  # ручной разворот относился к прошлой партии
                    return
        if self.orientation_override is not None:
            self.white_bottom, self.orientation_source = self.orientation_override, "задана вручную"
            return
        by_label = self._orientation_from_coordinates(board_img)
        if by_label is not None:
            self.white_bottom, self.orientation_source = by_label, "координаты на доске"
            return
        if preds is not None and not self.orientation_source:
            guess = self._orientation_from_pieces(preds)
            if guess is not None:
                self.white_bottom, self.orientation_source = guess, "расположение фигур (проверьте)"

    def _orientation_from_coordinates(self, board_img: np.ndarray) -> bool | None:
        """По цифрам горизонталей у левого или правого края: сверху вниз 8…1 или 1…8."""
        return orientation_from_ranks(board_img)

    @staticmethod
    def _orientation_from_pieces(preds: list[Prediction]) -> bool | None:
        rows: dict[bool, list[int]] = {True: [], False: []}
        for idx, p in enumerate(preds):
            if p.label != "empty":
                rows[p.label.isupper()] += [idx // 8] * (3 if p.label in "Kk" else 1)
        if not rows[True] or not rows[False]:
            return None
        return bool(np.mean(rows[True]) > np.mean(rows[False]))

    # ------------------------------------------------------------------ подсветка хода
    @staticmethod
    def _highlighted(bc: BoardCells) -> set[tuple[int, int]]:
        """Клетки с подсветкой последнего хода (цвет фона отличается от своего цвета поля)."""
        dist = np.zeros(64, dtype=np.float32)
        yy, xx = np.divmod(np.arange(64), 8)
        basis = np.stack([np.ones(64), xx - 3.5, yy - 3.5], axis=1).astype(np.float32)
        for par in (0, 1):
            idx = np.where(PARITY == par)[0]
            # обычный цвет полей — плавный градиент (есть темы с «освещением»), выбросы отбрасываем
            color, use = bc.corner[idx], np.ones(len(idx), dtype=bool)
            fit = np.tile(np.median(color, axis=0), (len(idx), 1))
            for _ in range(3):
                d = np.linalg.norm(color - fit, axis=1)
                use = d <= np.quantile(d, 0.8) + 1e-3
                coef, *_ = np.linalg.lstsq(basis[idx][use], color[use], rcond=None)
                fit = basis[idx] @ coef
            dist[idx] = np.linalg.norm(color - fit, axis=1)
        order = np.argsort(-dist)
        ranked = dist[order]
        # подсвеченные поля отделены от остальных явным разрывом; нет разрыва — нет ответа
        best_k, best_ratio = 0, 0.72
        for k in range(1, 5):
            ratio = float(ranked[k] / max(ranked[k - 1], 1e-3))
            if ranked[k - 1] > 26 and ratio < best_ratio:
                best_k, best_ratio = k, ratio
        return {divmod(int(i), 8) for i in order[:best_k]}


__all__ = [
    "BoardRecognizer",
    "CLASSES",
    "Prediction",
    "RecognitionResult",
    "Stabilizer",
    "cell_of",
    "square_of",
]
